"""PP-OCRv6（PaddleOCR）の検出モデル＋認識モデルを ONNX Runtime で動かす OCR。
ot.ocr と同じ形（Line / Word）で返す。英語と日本語を 1 つのモデルで読む。

- 検出: 文字のある場所の確率マップ → しきい値 → 輪郭 → 少し広げた枠（DB の後処理）
- 認識: 枠を高さ 48 に縮めて読む（CTC）。文字ごとの位置も出るので、空白で区切って単語の枠を作る
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import time
import unicodedata
from dataclasses import replace

import cv2
import numpy as np
import onnxruntime as ort
import yaml
from PIL import Image

from .ocr import Line, Word
from .server import RES, ROOT, child_cmd

MODEL_DIR = ROOT / "runtime" / "ocr"
# 使うモデル。認識は medium（空白の抜け・読み違いが small より大幅に少ない。2026-12-13 に 12 枚で比較:
# RULEROF → RULER OF、HADPENS → HAPPENS など。CPU で約 2.4 倍遅い）。検出は small（medium は見落としとゴミが増え、遅い）
DET, REC = "det_small", "rec_medium"
ROT_MIN = 8.0          # これ以上傾いた行は、傾きを戻して読み直す（度）


class PPOCR:
    def __init__(self, det: str = DET, rec: str = REC, threads: int = 4, det_limit: int = 2560,
                 gpu: int | None = None):
        """gpu: DirectML の装置番号（None なら CPU）。"""
        self.names, self.threads, self.gpu = (det, rec), threads, gpu
        self._open(gpu)
        cfg = yaml.safe_load((MODEL_DIR / rec / "inference.yml").read_text(encoding="utf-8"))
        self.chars = ["<blank>"] + list(cfg["PostProcess"]["character_dict"]) + [" "]
        self.det_limit = det_limit
        # 一度に読む枠の数。GPU はまとめるほど速い（2026-12-12、GTX 1650・126 枠: 8 件 0.69 秒 → 32 件 0.46 秒）。CPU は 8 が速い
        self.rec_batch, self.w_round = (32 if gpu is not None else 8), 1
        self.timings: dict[str, float] = {}
        self.cache: dict[bytes, tuple] = {}
        self.lines: dict[bytes, tuple] = {}                  # 画素の鍵 → (作った行, インクの左上 x, y)
        self.last_new = 0
        self.rot: dict = {}                                  # 傾いた行の枠 → (中心, (幅, 高さ), 傾き)
        self.tilt: dict = {}                                 # 傾いた塊の枠 → 傾き（短い語も含む）

    def _open(self, gpu: int | None):
        so = ort.SessionOptions()
        so.intra_op_num_threads = self.threads
        so.inter_op_num_threads = 1
        prov: list = ["CPUExecutionProvider"]
        if gpu is not None:
            so.enable_mem_pattern = False                     # DirectML の決まり
            prov = [("DmlExecutionProvider", {"device_id": gpu}), "CPUExecutionProvider"]
        self.det = ort.InferenceSession(str(MODEL_DIR / self.names[0] / "inference.onnx"), so, providers=prov)
        # 文字選びまでモデルの中で済ませる版があれば使う（tools/make_argmax_model.py で作る。結果は同じで速い）
        fast = MODEL_DIR / self.names[1] / "inference_argmax.onnx"
        self.rec_argmax = fast.exists()
        rec = fast if self.rec_argmax else MODEL_DIR / self.names[1] / "inference.onnx"
        self.rec = ort.InferenceSession(str(rec), so, providers=prov)
        self.gpu = gpu

    def to_cpu(self):
        if self.gpu is not None:
            print("OCR: GPU でエラーが出たので CPU に切り替えます", file=sys.stderr)
            self._open(None)
            self.rec_batch = 8

    # ---- 検出 ----
    def detect(self, bgr: np.ndarray, scale: float = 1.0) -> list[tuple[int, int, int, int]]:
        h, w = bgr.shape[:2]
        s = min(scale, self.det_limit / max(h, w))
        img = cv2.resize(bgr, (round(w * s), round(h * s))) if s != 1 else bgr
        # 32 の倍数に「縮める」と同じ行でも画面の位置で読みが揺れるので、縮めずに端を埋める
        ih, iw = img.shape[:2]
        nh, nw = -(-ih // 32) * 32, -(-iw // 32) * 32
        img = cv2.copyMakeBorder(img, 0, nh - ih, 0, nw - iw, cv2.BORDER_REPLICATE)
        x = (img.astype(np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
            [0.229, 0.224, 0.225], np.float32)
        prob = self.det.run(None, {"x": x.transpose(2, 0, 1)[None]})[0][0, 0]
        mask = (prob > 0.2).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        boxes = []
        self.rot = {}
        self.tilt = {}
        sx, sy = w / iw, h / ih
        for i in range(1, n):
            x0, y0, bw, bh, area = stats[i]
            if min(bw, bh) < 3:
                continue
            score = prob[y0:y0 + bh, x0:x0 + bw][lab[y0:y0 + bh, x0:x0 + bw] == i].mean()
            if score < 0.45:
                continue
            # 傾いた行（ポスターの斜めの文字・縦に置いた英字）: 塊を囲む一番小さい傾いた四角が、はっきり傾いていて
            # 細長ければ、傾きに合わせて切り出して読む（_read_rotated）。水平な四角で切ると、読めない
            rot, tilt = None, 0.0
            if area >= 30:
                pts = np.column_stack(np.nonzero(lab[y0:y0 + bh, x0:x0 + bw] == i)[::-1]).astype(np.float32)
                (cx, cy), (rw, rh), a = cv2.minAreaRect(pts)
                if rw < rh:
                    rw, rh, a = rh, rw, a - 90
                a = (a + 90) % 180 - 90                      # 長い辺の傾き（-90〜90 度）
                if rw >= 1.2 * rh:
                    tilt = float(a)                          # 短い語（WHAT など）も、塊の傾きは記録する（少しの傾きも）
                if rw >= 2.2 * rh and ROT_MIN <= abs(a):
                    dd = area * 1.4 / (2 * (rw + rh))
                    rot = ((float((x0 + cx) * sx), float((y0 + cy) * sy)),
                           (float((rw + 2 * dd) * sx), float((rh + 2 * dd) * sy)), float(a))
            # DB の「広げる」: 面積×比率÷周長 だけ外側へ
            d = area * 1.4 / (2 * (bw + bh))
            box = (max(0, int((x0 - d) * sx)), max(0, int((y0 - d) * sy)),
                   min(w, int(math.ceil((x0 + bw + d) * sx))), min(h, int(math.ceil((y0 + bh + d) * sy))))
            if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                continue                                     # 画面の端で幅か高さがなくなった枠（読めない）
            boxes.append(box)
            if rot is not None:
                self.rot[box] = rot
            if tilt:
                self.tilt[box] = tilt
        return boxes

    def recognize_boxes(self, bgr: np.ndarray, boxes, batch: int | None = None) -> list[tuple[str, float, list]]:
        batch = batch or self.rec_batch
        crops = []
        out: list = [None] * len(boxes)
        for x0, y0, x1, y1 in boxes:
            c = bgr[y0:y1, x0:x1]
            ch, cw = c.shape[:2]
            if ch == 0 or cw == 0:
                crops.append(None)                           # 中身のない枠は読まない（空の結果）
                continue
            nw = max(8, int(math.ceil(48 * cw / max(1, ch))))
            crops.append((cv2.resize(c, (nw, 48)), cw / nw))
        for i, c in enumerate(crops):
            if c is None:
                out[i] = ("", 0.0, [])
        order = sorted((i for i in range(len(crops)) if crops[i] is not None), key=lambda i: crops[i][0].shape[1])
        for k in range(0, len(order), batch):
            idx = order[k:k + batch]
            W = max(crops[i][0].shape[1] for i in idx)
            W = -(-W // self.w_round) * self.w_round          # GPU は形が揃うほど速い
            x = np.zeros((len(idx), 3, 48, W), np.float32)
            for j, i in enumerate(idx):
                im = crops[i][0].astype(np.float32) / 255.0
                x[j, :, :, :im.shape[1]] = ((im - 0.5) / 0.5).transpose(2, 0, 1)
            if self.rec_argmax:
                all_ids, all_conf = self.rec.run(None, {"x": x})   # (B, T) ずつ
            else:
                probs = self.rec.run(None, {"x": x})[0]          # (B, T, C)
                all_ids, all_conf = probs.argmax(2), probs.max(2)
            T = all_ids.shape[1]
            for j, i in enumerate(idx):
                ids = all_ids[j]
                conf = all_conf[j]
                step = W / T * crops[i][1]                    # 1 ステップが元の画像で何ピクセルか
                chars, prev = [], 0
                for t, c in enumerate(ids):
                    if c != 0 and c != prev:
                        chars.append((self.chars[c], float(conf[t]), t * step, (t + 1) * step))
                    prev = c
                text = "".join(c[0] for c in chars)
                score = float(np.mean([c[1] for c in chars])) if chars else 0.0
                out[i] = (text, score, chars)
        return out

    def _keys(self, bgr: np.ndarray, boxes) -> list[tuple[bytes, tuple[int, int]]]:
        """枠ごとの (画素の鍵, インクの左上)。見るのは文字のインクの範囲だけ
        （検出の枠は画面の位置で 1px ずれることがあるので、枠そのものでは比べない）。"""
        out = []
        for x0, y0, x1, y1 in boxes:
            ink = _ink(bgr, (x0, y0, x1, y1))
            if ink is not None:
                rows, cols = np.flatnonzero(ink[0]), np.flatnonzero(ink[1])
                ox, oy = x0 + int(cols[0]), y0 + int(rows[0])
                crop = bgr[oy:y0 + rows[-1] + 1, ox:x0 + cols[-1] + 1]
            else:
                ox, oy = x0, y0
                crop = bgr[y0:y1, x0:x1]
            k = hashlib.blake2b(np.ascontiguousarray(crop).tobytes(), digest_size=16).digest() + f"{crop.shape}".encode()
            out.append((k, (ox, oy)))
        return out

    def read_cached(self, bgr: np.ndarray, boxes) -> list[tuple[str, float, list]]:
        """一度読んだ枠は、画素が同じなら読み直さない（スクロールで同じ行がまた出たとき）。"""
        keys = [k for k, _ in self._keys(bgr, boxes)]
        self._recognize_missing(bgr, boxes, keys)
        return [self.cache[k] for k in keys]

    def _recognize_missing(self, bgr, boxes, keys):
        if len(self.cache) > 20000:
            self.cache.clear()
            self.lines.clear()
        todo = [i for i, k in enumerate(keys) if k not in self.cache]
        if todo:
            for i, r in zip(todo, self.recognize_boxes(bgr, [boxes[i] for i in todo])):
                self.cache[keys[i]] = r
        self.last_new += len(todo)

    def _lines(self, rgb, bgr, boxes, min_score) -> list[Line]:
        """枠を読んで行にする。前と同じ画素の行は、前に作った行（単語の枠まで）をそのまま移して使う
        （検出の枠が 1px ずれても行の形が揺れないので、後の解析も使い回せる）。"""
        keys = self._keys(bgr, boxes)
        try:
            self._recognize_missing(bgr, boxes, [k for k, _ in keys])
        except Exception:
            if self.gpu is None:
                raise
            self.to_cpu()                                     # GPU が使えなくなった（ドライバのリセット等）
            self._recognize_missing(bgr, boxes, [k for k, _ in keys])
        lines = []
        for box, (k, (ox, oy)) in zip(boxes, keys):
            text, score, chars = self.cache[k]
            if box in self.rot:
                # 傾いた行（行は 1 語の枠＝傾いた四角を囲む水平な枠）。傾いているかどうかは形（検出した塊の傾き）で決める。
                # どちらの読みの自信が高いかで決めると、少しだけ傾いた文字は両方ほぼ同じ自信になり、拡大率で結果が変わる。
                # 読みは、傾きを戻して読んだものと水平に読んだもので、自信のある方を使う
                (rt, rs, rc), used = read_rotated(self, bgr, self.rot[box])
                if rt.strip() and rs >= min_score:
                    if text.strip() and score > rs:
                        rt, rs = text, score
                        rc = chars
                    conf = min((c[1] for c in rc), default=rs)
                    x0, y0, x1, y1 = box
                    lines.append(Line(rt.strip(), [Word(rt.strip(), x0, y0, x1 - x0, y1 - y0, conf)],
                                      angle=used[2], rot=used, tilt=self.rot[box][2]))
                    continue
            if not text.strip() or score < min_score:
                continue
            if k in self.lines:
                ln, cx, cy = self.lines[k]
                ln = _shift(ln, ox - cx, oy - cy) if ln is not None else None
            else:
                ln = make_line(rgb, box, chars)
                self.lines[k] = (ln, ox, oy)
            if ln is not None:
                if box in self.tilt:
                    ln = replace(ln, tilt=self.tilt[box])
                lines.append(ln)
        lines.sort(key=lambda l: (l.box[1], l.box[0]))
        return lines

    def _detect_safe(self, bgr, scale):
        try:
            return self.detect(bgr, scale)
        except Exception:
            if self.gpu is None:
                raise
            self.to_cpu()
            return self.detect(bgr, scale)

    def read_chunks(self, img: Image.Image, scale: float = 1.0, min_score: float = 0.5, first: int = 4,
                    size: int | None = None):
        """上から順に、区切りごとの行のリストを返す（読み終えた所から次の処理を始められる）。
        区切るのは、上下の行がつながらない（段落にまとまらない）だけ空いた所だけ。
        size（2 つ目以降の区切りの枠の数）は、省略すると一度に読む枠の数（GPU 32・CPU 8）と同じ。"""
        size = size or self.rec_batch
        rgb = np.asarray(img.convert("RGB"))
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        t = time.perf_counter()
        boxes = sorted(self._detect_safe(bgr, scale), key=lambda b: (b[1], b[0]))
        self.timings = {"det": time.perf_counter() - t, "rec": 0.0, "n": len(boxes), "new": 0}
        self.last_new = 0
        for chunk in _split_rows(boxes, first, size):
            t = time.perf_counter()
            lines = self._lines(rgb, bgr, chunk, min_score)
            self.timings["rec"] += time.perf_counter() - t
            self.timings["new"] = self.last_new
            yield lines

    def read(self, img: Image.Image, scale: float = 1.0, min_score: float = 0.5) -> list[Line]:
        rgb = np.asarray(img.convert("RGB"))
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        t = time.perf_counter()
        boxes = self._detect_safe(bgr, scale)
        t1 = time.perf_counter()
        self.last_new = 0
        lines = self._lines(rgb, bgr, boxes, min_score)
        self.timings = {"det": t1 - t, "rec": time.perf_counter() - t1, "n": len(boxes), "new": self.last_new}
        return lines


def derotate(img: np.ndarray, rot) -> np.ndarray:
    """傾いた四角 rot = ((中心), (長さ, 高さ), 回す角度) の中身を、その角度だけ回して水平に戻し、切り出す。"""
    (cx, cy), (rw, rh), a = rot
    W, H = max(1, int(math.ceil(rw))), max(1, int(math.ceil(rh)))
    M = cv2.getRotationMatrix2D((cx, cy), a, 1.0)
    M[0, 2] += W / 2 - cx
    M[1, 2] += H / 2 - cy
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def read_rotated(o: "PPOCR", bgr: np.ndarray, rot):
    """傾いた行を、傾きを戻して切り出して読む。回す向き（傾きの符号・上下逆さま）は 4 通り試し、一番自信のある読み。
    戻り値: ((読み, 自信, 文字), 実際に回した角度を入れた rot)。この角度の逆に回せば、水平な字形を元の向きに置ける。"""
    (cx, cy), (rw, rh), a = rot
    best, used = ("", 0.0, []), rot
    if rw < 4 or rh < 4:
        return best, used
    for ang in (a, -a, a + 180, -a + 180):
        r_ = ((cx, cy), (rw, rh), ang)
        crop = derotate(bgr, r_)
        r = o.recognize_boxes(crop, [(0, 0, crop.shape[1], crop.shape[0])])[0]
        if r[0].strip() and r[1] > best[1]:
            best, used = r, r_
    return best, used


def _split_rows(boxes, first: int, size: int) -> list[list]:
    """上から並んだ枠を区切る。最初は少なめ（早く翻訳を始めるため）、あとは size 個ほどずつ。
    段落にまとめる条件は「次の行の上端 − 前の行の下端 < 前の行の高さ × 0.9」なので、
    どの枠からも「下端 + 高さ」より下で始まる枠の前でだけ区切る（区切っても段落は切れない）。"""
    chunks, cur, reach = [], [], 0
    for b in boxes:
        want = first if not chunks else size
        if cur and len(cur) >= want and b[1] >= reach:
            chunks.append(cur)
            cur, reach = [], 0
        cur.append(b)
        reach = max(reach, b[3] + (b[3] - b[1]))
    if cur:
        chunks.append(cur)
    return chunks

def _shift(ln: Line, dx: int, dy: int) -> Line:
    if not dx and not dy:
        return ln
    return Line(ln.text, [Word(w.text, w.x + dx, w.y + dy, w.w, w.h, w.conf) for w in ln.words])

def _ink(rgb: np.ndarray, box) -> tuple[np.ndarray, np.ndarray] | None:
    """枠の中の、文字のインクがある行・列（背景は枠の縁の色の中央値）。"""
    x0, y0, x1, y1 = box
    c = rgb[y0:y1, x0:x1].astype(np.float32)
    if c.shape[0] < 3 or c.shape[1] < 3:
        return None
    edge = np.concatenate([c[0], c[-1], c[:, 0], c[:, -1]])
    bg = np.median(edge, axis=0)
    dist = np.linalg.norm(c - bg, axis=2)
    # 縁が 2 色に分かれている（帯の端に枠が掛かった）と縁のばらつきが大きくなり、しきい値が上がりすぎて
    # 文字が拾えなくなる。しきい値は 120 までにする
    m = dist > min(120.0, max(40.0, float(np.std(edge, axis=0).mean()) * 2.5))
    if m.sum() < 4:
        return None
    rows = m.any(axis=1)
    ys = np.flatnonzero(rows)
    # 文字の高さが枠の 3 割に満たない、または枠の上端か下端の 1 行だけ → 縁の色の違いを拾っただけ。詰めない
    if ys[-1] - ys[0] + 1 < 0.3 * c.shape[0]:
        return None
    return rows, m.any(axis=0)


def make_line(rgb: np.ndarray, box, chars) -> Line | None:
    """認識結果（文字と位置）から、単語ごとの枠を持つ行を作る。枠はインクの上端〜下端に詰める
    （後の解析は「枠＝文字の上端〜下端」として文字の大きさを推定し、枠の外側を背景として見るため）。"""
    x0, y0, x1, y1 = box
    ink = _ink(rgb, box)
    if ink is not None:
        rows, cols = ink
        ys = np.flatnonzero(rows)
        ty0, ty1 = y0 + int(ys[0]), y0 + int(ys[-1]) + 1
    else:
        cols = None
        ty0, ty1 = y0, y1
    words, cur = [], []
    for ch in [(unicodedata.normalize("NFKC", c[0]),) + tuple(c[1:]) for c in chars] + [(" ", 0, 0, 0)]:
        if ch[0] == " ":
            if cur:
                wx0 = x0 + int(cur[0][2])
                wx1 = min(x1, x0 + int(math.ceil(cur[-1][3])))
                if cols is not None:                      # 左右もインクに詰める
                    seg = np.flatnonzero(cols[max(0, wx0 - x0 - 2):min(len(cols), wx1 - x0 + 2)])
                    if len(seg):
                        base = max(0, wx0 - x0 - 2)
                        wx0, wx1 = x0 + base + int(seg[0]), x0 + base + int(seg[-1]) + 1
                words.append(Word("".join(c[0] for c in cur), wx0, ty0, max(1, wx1 - wx0), max(1, ty1 - ty0),
                                  min(float(c[1]) for c in cur)))
            cur = []
        else:
            cur.append(ch)
    if not words:
        return None
    return Line(" ".join(w.text for w in words), words)


_shared: PPOCR | None = None
OCR_DEVICE_CACHE = ROOT / "cache" / "ocr_device.json"
BENCH_IMAGE = RES / "testdata" / "settings.png"


def available() -> bool:
    return (MODEL_DIR / DET / "inference.onnx").exists() and (MODEL_DIR / REC / "inference.onnx").exists()


def _bench_here(gpu: int | None) -> dict:
    p = PPOCR(gpu=gpu)
    img = Image.open(BENCH_IMAGE).convert("RGB")
    p.read(img)                                               # 1 回目は準備で遅いので数えない
    ts = []
    for _ in range(3):
        p.cache.clear()
        t = time.perf_counter()
        texts = [ln.text for ln in p.read(img)]
        ts.append(time.perf_counter() - t)
    return {"seconds": min(ts), "texts": texts}


def _bench_gpu(gpu: int) -> dict | None:
    """別のプロセスで測る（遅すぎる GPU で固まらないように、時間を切る）。"""
    try:
        r = subprocess.run(child_cmd("ot.ppocr", "--bench", str(gpu)), cwd=ROOT,
                           capture_output=True, text=True, encoding="utf-8", timeout=40,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        return json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else None
    except (subprocess.TimeoutExpired, ValueError, IndexError):
        return None


def pick_gpu(mode: str = "auto") -> int | None:
    """OCR を動かす DirectML の装置番号。CPU より十分速く、読み取り結果が CPU と同じ GPU だけ選ぶ
    （内蔵 GPU は遅いうえに読み取りが崩れることがある）。結果は cache/ocr_device.json に残す。"""
    if mode == "cpu" or "DmlExecutionProvider" not in ort.get_available_providers():
        return None
    from .server import list_gpus
    key = json.dumps([[g[0], g[1]] for g in list_gpus()] + [ort.__version__, DET, REC])     # モデルを替えたら測り直す
    try:
        saved = json.loads(OCR_DEVICE_CACHE.read_text(encoding="utf-8"))
        if saved.get("key") == key:
            return saved["gpu"]
    except (OSError, ValueError, KeyError):
        pass
    print("OCR の装置を測っています（初回だけ）…", flush=True)
    cpu = _bench_here(None)
    best, best_t = None, cpu["seconds"] * 0.8
    results = {"cpu": cpu["seconds"]}
    for gpu in range(4):
        r = _bench_gpu(gpu)
        if r is None:
            results[str(gpu)] = None
            continue
        results[str(gpu)] = r["seconds"] if r["texts"] == cpu["texts"] else f"読み取りが違う {r['seconds']:.2f}"
        if r["texts"] == cpu["texts"] and r["seconds"] < best_t:
            best, best_t = gpu, r["seconds"]
    OCR_DEVICE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    OCR_DEVICE_CACHE.write_text(json.dumps({"key": key, "gpu": best, "seconds": results}, ensure_ascii=False),
                                encoding="utf-8")
    return best


def shared(mode: str | None = None) -> PPOCR:
    """mode を渡した最初の呼び出しで装置を決める（auto / cpu / gpu）。"""
    global _shared
    if _shared is None:
        _shared = PPOCR(gpu=pick_gpu(mode) if mode in ("auto", "gpu") else None)
    return _shared


def gpu_label() -> str:
    if _shared is None or _shared.gpu is None:
        return "CPU"
    return f"GPU（DirectML {_shared.gpu} 番）"


if __name__ == "__main__" and sys.argv[1:2] == ["--bench"]:
    print(json.dumps(_bench_here(int(sys.argv[2])), ensure_ascii=False))