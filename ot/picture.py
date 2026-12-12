"""写真・イラストの上の文字（サムネイルの大きな文字など）を、新しい方法で置き換える。

1. Hi-SAM（ot/textseg.py）で、その辺りの画素を「文字」と「それ以外」に塗り分ける
2. 文字の見た目（色・グラデーション・縁・影・光り・斜体・太さ）を測る（ot/textstyle.py）
3. 文字と飾りを消し、跡を学習済みの補完で埋める（ot/inpaint.py: LaMa → MI-GAN → Telea の順に使えるもの）
4. 測った見た目で訳文を日本語フォントで描く

使えない環境（Hi-SAM の ONNX がない等）では available() が False になり、写真の上の文字は今までどおり訳さない。
"""
from __future__ import annotations

import threading

import cv2
import numpy as np

from . import textseg, textstyle

MIN_COVER = 0.06     # 行の枠のうち Hi-SAM が文字とした画素がこの割合未満なら、その文は描かない

_lock = threading.Lock()
_seg = None
_inp = None


def available() -> bool:
    return textseg.available()


def _models():
    """塗り分けと補完のモデル（最初の 1 回だけ読む。数秒〜、初回の速さ測定は 1〜2 分）。"""
    return seg_model(), inpainter()


def seg_model():
    """Hi-SAM（使えない環境では None）。"""
    global _seg
    with _lock:
        if _seg is None and textseg.available():
            _seg = textseg.shared("auto")
        return _seg


def inpainter():
    """消し跡の補完: LaMa（CUDA）→ MI-GAN → Telea の順に使えるもの。Hi-SAM が使えなくても使う。"""
    global _inp
    with _lock:
        if _inp is None:
            from .inpaint import Inpainter
            for kind in ("lama", "migan", "telea"):
                try:
                    ip = Inpainter(kind)
                    if kind != "lama" or ip.torch is not None:      # LaMa を CPU で動かすと遅いので、その時は MI-GAN
                        _inp = ip
                        break
                except Exception as e:
                    print(f"消し跡の補完 {kind} が使えません:", type(e).__name__, e)
        return _inp


TIGHT_VRAM = 6 << 30   # GPU の専用メモリがこれ未満なら、OCR は CPU に回す（下の gpu_tight）


def gpu_tight() -> bool:
    """GPU メモリが少なく、写真の上の文字用のモデル（Hi-SAM 約 1GB・LaMa）と OCR（DirectML、画面を読むと約 1.3GB
    抱えたまま）と翻訳を全部 GPU に載せるとあふれるか。あふれると全部が何倍も遅くなる（GTX 1650 4GB で
    Veritasium の画面 9 秒 → 15 秒、2026-12-12）。そのときは OCR を CPU に回す方が速い。"""
    try:
        return max((v for _, _, v in textseg.dxgi_adapters()), default=0) < TIGHT_VRAM
    except Exception:
        return False


def warm():
    """アプリの起動時に裏で呼んでおく（最初にキーを押したときに待たせない）。"""
    seg, inp = _models()
    print("文字の形:", (textseg.label() if seg is not None else "色の違いだけ（Hi-SAM なし）"),
          "/ 消し跡の補完:", inp.kind if inp else "なし")


def text_mask(arr: np.ndarray, blocks) -> np.ndarray:
    """blocks のまわりだけを切り出して Hi-SAM に通し、画像全体の大きさの文字マスクを返す。"""
    seg = seg_model()
    H, W = arr.shape[:2]
    m = np.zeros((H, W), bool)
    if not blocks or seg is None:
        return m
    # 縮めずに（Hi-SAM の入力 1024 マスのまま）見る。ブロックをまとめた範囲が 1024 より大きければ、
    # 1024 マスの窓に区切り、ブロックに掛かる窓だけ通す（Hi-SAM は 1 回 約 1 秒）
    boxes = []
    for b in blocks:
        x0, y0, x1, y1 = b.box
        p = int((y1 - y0) * 0.6) + 8
        boxes.append((max(0, x0 - p), max(0, y0 - p), min(W, x1 + p), min(H, y1 + p)))
    ux0, uy0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    ux1, uy1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    S = textseg.SIZE
    step = S - 128                                   # 窓どうしを 128px 重ねる（窓の境目の文字も切れない）

    def starts(a, b):
        if b - a <= S:
            return [a]
        out = list(range(a, b - S, step)) + [b - S]
        return out

    for wy in starts(uy0, uy1):
        for wx in starts(ux0, ux1):
            win = (wx, wy, min(W, wx + S), min(H, wy + S))
            if not any(min(win[2], b[2]) > max(win[0], b[0]) and min(win[3], b[3]) > max(win[1], b[1]) for b in boxes):
                continue
            x0, y0, x1, y1 = win
            m[y0:y1, x0:x1] |= seg.mask(np.ascontiguousarray(arr[y0:y1, x0:x1]))
    return m


FLAT_STD = 10.0      # 消した所のまわりの色のばらつきがこれ未満なら、まわりの色で塗る（無地の背景。補完より速く、きれい）


class Replacer:
    """訳文への置き換え（どの文字も同じ手順）:
    1. 文字の形: Hi-SAM がその文字を拾えていれば Hi-SAM の塗り分け、拾えていなければ色の違いで取った形（ot/analyze.py）
    2. 見た目（色・縁・影・光り・斜体・太さ）を測る（ot/textstyle.py）
    3. 文字と飾りを消す。消した所のまわりが無地ならその色で塗り、そうでなければ補完（LaMa など）で埋める
    4. 測った見た目で訳文を描く
    訳がそろった文から順に add() し、image() で今の絵を出す（途中の絵も最後の絵も同じ手順）。"""

    def __init__(self, orig: np.ndarray, hisam: np.ndarray | None):
        self.orig = orig
        self.hisam = hisam
        self.erased = orig.copy()
        self.items: list = []                 # (ブロック, 訳, 見た目)
        H, W = orig.shape[:2]
        self.color = np.zeros((H, W), bool)   # 色の違いで取った文字の形（全部の行）。見た目を測るのに使う（線そのもの）
        self.color_erase = np.zeros((H, W), bool)   # 同じく、字の縁のにじみまで広げた形。消すのに使う
        self._inp = inpainter()

    def add_lines(self, blocks):
        for b in blocks:
            for li in b.lines:
                rx0, ry0, rx1, ry1 = li.region
                self.color[ry0:ry1, rx0:rx1] |= li.mask
                self.color_erase[ry0:ry1, rx0:rx1] |= li.erase_mask if li.erase_mask is not None else li.mask

    def _hisam_ok(self, b) -> bool:
        """Hi-SAM がこの文の文字を拾えているか。"""
        if self.hisam is None:
            return False
        return min(float(self.hisam[li.box[1]:li.box[3], li.box[0]:li.box[2]].mean()) for li in b.lines) >= MIN_COVER

    def _mask_for(self, b) -> np.ndarray:
        """この文の見た目を測るマスク。Hi-SAM が拾えていなければ色の違いで取った形。
        Hi-SAM の塗り分けは、小さな文字だと字の線のすき間まで文字として塗ることがある（線が太く、色が薄く測れる）。
        どの文字も同じように、塗った所のうち、すぐ外の背景と同じ色の画素は外す"""
        if not self._hisam_ok(b):
            return self.color
        H, W = self.hisam.shape
        lh = float(np.median([li.box[3] - li.box[1] for li in b.lines]))
        r = max(2, int(round(lh * 0.15)))
        x0 = max(0, min(li.box[0] for li in b.lines) - 2 * r); y0 = max(0, min(li.box[1] for li in b.lines) - 2 * r)
        x1 = min(W, max(li.box[2] for li in b.lines) + 2 * r); y1 = min(H, max(li.box[3] for li in b.lines) + 2 * r)
        hm = self.hisam[y0:y1, x0:x1]
        ring = cv2.dilate(hm.astype(np.uint8), np.ones((2 * r + 1,) * 2, np.uint8)).astype(bool) & ~hm
        if ring.sum() < 8:
            return self.hisam
        px = self.orig[y0:y1, x0:x1].astype(np.float32)
        bg = np.median(px[ring], axis=0)
        tol = min(40.0, max(25.0, 2.0 * float(np.mean(np.std(px[ring], axis=0)))))
        keep = hm & (np.linalg.norm(px - bg, axis=2) >= tol)
        if keep.sum() < 0.3 * hm.sum():          # 文字の色が背景とほぼ同じ（光り・縁取りで読ませる文字など）なら外さない
            return self.hisam
        m = self.hisam.copy()
        m[y0:y1, x0:x1] = keep | (m[y0:y1, x0:x1] & ~cv2.dilate(hm.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool))
        return m

    def add(self, pairs) -> None:
        """pairs = [(ブロック, 訳)]。測れない・読める大きさで収まらない文は描かない（元の文字のまま）。"""
        hole = np.zeros(self.orig.shape[:2], bool)
        for b, tr in pairs:
            mask = self._mask_for(b)
            st = textstyle.measure(self.orig, mask, [li.box for li in b.lines],
                                   rot=b.lines[0].line.rot if len(b.lines) == 1 else None)
            if st is None:
                continue
            st.align = b.align
            if not st.angle:
                # 文字の形が行の一部しか取れていなくても（Hi-SAM が行の端の文字を拾わないなど）、消す・描く範囲は
                # 行の枠（OCR）全体まで。行の端の英字が消え残らないように
                x0, y0, x1, y1 = st.box
                st.box = (min(x0, b.box[0]), min(y0, b.box[1]), max(x1, b.box[2]), max(y1, b.box[3]))
            if not textstyle.can_fit(st, tr, b.font_kind):
                continue
            # 消す範囲は両方のマスクを合わせたもの（Hi-SAM は文字のまわりの光り・にじみまで拾い、色の違いは
            # Hi-SAM が取りこぼす小さな文字まで拾う。どちらかで取りこぼすと、残った所を補完が文字として描き戻す）
            if self._hisam_ok(b):
                # Hi-SAM で取れた文は、Hi-SAM の形に、行の枠の中で色の違いで取った線そのもの（Hi-SAM が取りこぼした
                # 行の端の字など）を足す。にじみまで広げた形は、写真の上だと背景の模様までつながって広がるので足さない
                both = self.hisam.copy()
                for li in b.lines:
                    x0, y0, x1, y1 = li.box
                    both[y0:y1, x0:x1] |= self.color[y0:y1, x0:x1]
            else:
                both = self.color_erase
            em = textstyle.erase_mask(both, st, self.orig.shape)
            hole |= em
            ys, xs = np.nonzero(em)
            ebox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) else b.box
            self.items.append((b, tr, st, ebox))
        if hole.any():
            self.erased = self._fill(self.erased, hole)

    def _fill(self, img: np.ndarray, hole: np.ndarray) -> np.ndarray:
        out = img.copy()
        n, lab, stats, _ = cv2.connectedComponentsWithStats(hole.astype(np.uint8), connectivity=8)
        rest = np.zeros_like(hole)
        H, W = hole.shape
        for i in range(1, n):
            x, y, w, h, _ = stats[i]
            g = max(2, int(round(min(w, h) * 0.15)))
            x0, y0, x1, y1 = max(0, x - g), max(0, y - g), min(W, x + w + g), min(H, y + h + g)
            comp = lab[y0:y1, x0:x1] == i
            ring = cv2.dilate(comp.astype(np.uint8), np.ones((2 * g + 1,) * 2, np.uint8)).astype(bool) & ~hole[y0:y1, x0:x1]
            px = img[y0:y1, x0:x1][ring].astype(np.float32)
            if len(px) >= 8 and float(np.mean(np.std(px, axis=0))) < FLAT_STD:
                out[y0:y1, x0:x1][comp] = np.median(px, axis=0).astype(np.uint8)
            else:
                rest[y0:y1, x0:x1] |= comp
        if rest.any():
            out = self._inp.fill(out, rest) if self._inp is not None else cv2.inpaint(out, rest.astype(np.uint8), 5,
                                                                                         cv2.INPAINT_TELEA)
        return out

    def image(self):
        """(今の絵, 描いた所の枠のリスト)。"""
        img = self.erased
        boxes = []
        for b, tr, st, ebox in self.items:
            before = img
            img = textstyle.render(img, st, tr, b.font_kind)
            ch = np.abs(img.astype(np.int16) - before.astype(np.int16)).max(2) > 2
            # 描いた所の枠: 元の文の枠・消した範囲・描いて変わった範囲を合わせたもの
            x0, y0 = min(b.box[0], ebox[0]), min(b.box[1], ebox[1])
            x1, y1 = max(b.box[2], ebox[2]), max(b.box[3], ebox[3])
            ys, xs = np.nonzero(ch)
            if len(xs):
                x0, y0, x1, y1 = min(x0, xs.min()), min(y0, ys.min()), max(x1, xs.max() + 1), max(y1, ys.max() + 1)
            boxes.append((int(x0), int(y0), int(x1), int(y1)))
        return img, boxes
