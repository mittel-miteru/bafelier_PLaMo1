"""1行ごとに「文字の線マスク」「背景」「書式（色・大きさ・太さ・縁取り・揃え）」を推定する。"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from . import fontclass
from .ocr import Line

DESCENDERS = set("gjpqy,;()[]{}|/\\")


@dataclass
class LineInfo:
    line: Line
    box: tuple[int, int, int, int]          # OCR の行の枠
    region: tuple[int, int, int, int]       # 余白を足した処理範囲
    mask: np.ndarray                         # region 内の文字マスク（bool）
    bg: np.ndarray                           # 背景色 RGB
    bg_std: float                            # 背景のばらつき（大きいほど複雑）
    color: np.ndarray                        # 文字色 RGB
    outline: np.ndarray | None = None        # 縁取り色 RGB
    outline_w: float = 0.0
    size: float = 0.0                        # 推定フォントサイズ(px)
    stroke_ratio: float = 0.0                # 線の太さ / サイズ
    bold: bool = False
    centered: bool = False                   # 囲みの中で中央寄せっぽいか
    free_right: int = 0                      # 右側に続く同じ背景の幅（はみ出してよい量）
    free_left: int = 0
    erase_mask: np.ndarray | None = None     # 消す範囲（文字の線＋つながった薄いにじみ・はね）
    serif: float = 0.0                       # セリフ体らしさ 0〜1（fontclass）
    serif_n: int = 0                         # 判定に使った窓の数（重み）
    style: np.ndarray | None = None          # 書体の系統の確率（ゴシック・明朝・筆記体・丸ゴシック。fontclass.STYLES の順）
    style_n: int = 0


@dataclass
class Block:
    lines: list[LineInfo] = field(default_factory=list)
    align: str = "left"

    @property
    def box(self):
        xs0, ys0, xs1, ys1 = zip(*(l.box for l in self.lines))
        return min(xs0), min(ys0), max(xs1), max(ys1)

    @property
    def font_kind(self) -> str:
        """訳文に使う書体の系統: gothic（ゴシック）・mincho（明朝）・script（手書き風）・rounded（丸ゴシック）。
        筆記体・丸ゴシックは、外すと見た目が大きく変わるので、はっきりそうだと言えるときだけ（確率 0.6 以上、窓 3 つ以上）。
        明朝は今までどおり、セリフ体の判定（fontclass.serif_prob）がはっきりしていて、線が細いときだけ。"""
        n4 = sum(li.style_n for li in self.lines)
        if n4 >= 3:
            p4 = sum(li.style * li.style_n for li in self.lines if li.style is not None) / n4
            if p4[2] >= 0.6:
                return "script"
            if p4[3] >= 0.6:
                return "rounded"
        n = sum(li.serif_n for li in self.lines)
        p = sum(li.serif * li.serif_n for li in self.lines) / n if n else 0.0
        # 線の太い字（ミームの Impact のような極太の見出し）はセリフ体と判定されやすいが、明朝で描くと細く崩れて見える。
        # 太い字はゴシックにする（2026-12-12: ミームの字は 線/字 0.11〜0.13、セリフ体の見出しは 0.07〜0.09）
        sw = float(np.median([li.stroke_ratio for li in self.lines]))
        return "mincho" if p > 0.65 and n >= 2 and sw < 0.10 else "gothic"

    @property
    def text(self) -> str:
        return " ".join(l.line.text for l in self.lines)


def _estimate_size(line: Line, h: int) -> float:
    """OCR の枠の高さから元のフォントサイズを推定する。枠は「上端〜下端」なので、
    g/p/y などの下に伸びる文字がない行は高さが 8 割ほどになる。"""
    has_desc = any(c in DESCENDERS for c in line.text)
    return float(h if has_desc else h / 0.8)


def _otsu(values: np.ndarray) -> float:
    v = np.clip(values, 0, 255).astype(np.uint8).reshape(-1, 1)
    t, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(t)


def analyze_line(img: np.ndarray, line: Line) -> LineInfo:
    H, W = img.shape[:2]
    x0, y0, x1, y1 = line.box
    h = y1 - y0
    pad = max(3, int(round(h * 0.3)))
    rx0, ry0, rx1, ry1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    crop = img[ry0:ry1, rx0:rx1].astype(np.float32)

    # 背景 = OCR の枠の外側の帯
    inner = np.zeros(crop.shape[:2], bool)
    inner[y0 - ry0:y1 - ry0, x0 - rx0:x1 - rx0] = True
    ring = crop[~inner]
    bg = np.median(ring, axis=0)
    bg_std = float(np.mean(np.std(ring, axis=0)))

    # 文字マスク = 背景色から遠いピクセル（しきい値は大津の方法、最低限の差は確保）
    dist = np.linalg.norm(crop - bg, axis=2)
    thr = max(_otsu(dist[inner]), 28.0, bg_std * 2.5)
    mask = dist > thr
    # 消す範囲は、薄い部分（字の縁のにじみ、細いセリフや g・q の下のはね）まで広げる。
    # ただし太い線とつながっている薄い部分だけ（近くのボタンの枠などは巻き込まない）
    weak = (dist > max(10.0, bg_std * 2.0)).astype(np.uint8)
    n, lab = cv2.connectedComponents(weak, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[mask])] = True
    keep[0] = False
    erase_mask = keep[lab] | mask

    info = LineInfo(line=line, box=line.box, region=(rx0, ry0, rx1, ry1), mask=mask, bg=bg, bg_std=bg_std,
                    color=bg.copy(), erase_mask=erase_mask)
    info.size = _estimate_size(line, h)
    inten = fontclass.intensity(img[y0:y1, x0:x1], bg)
    if line.rot is not None:
        # 傾いた行: 書体の判定は、傾きを戻して切り出した画像で（水平な枠には、傾いた分の背景や近くの文字が入る）
        from .ppocr import derotate
        dr = derotate(img, line.rot)
        edge = np.concatenate([dr[0], dr[-1], dr[:, 0], dr[:, -1]]).astype(np.float32)
        inten = fontclass.intensity(dr, np.median(edge, axis=0))
        ys_, xs_ = np.nonzero(inten > 0.3)
        if len(ys_):
            inten = inten[ys_.min():ys_.max() + 1, xs_.min():xs_.max() + 1]
            info.size = float(inten.shape[0] / 0.8)
    info.serif, info.serif_n = fontclass.serif_prob(inten)
    info.style, info.style_n = fontclass.style_probs(inten)
    if mask.sum() < 4:
        return info

    # 文字色と縁取り: マスク内の色を 2 色に分け、内側（距離変換が大きい側）を本体とする
    # 本体と縁の境目の中間色は背景色に近くてマスクから抜けるので、閉じてから距離を測る
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    dt = cv2.distanceTransform(closed, cv2.DIST_L2, 3)
    pix = crop[mask]
    dtv = dt[mask]
    if len(pix) >= 20:
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, labels, centers = cv2.kmeans(pix.astype(np.float32), 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        labels = labels.ravel()
        d_bg = np.linalg.norm(centers - bg, axis=1)
        d_cc = float(np.linalg.norm(centers[0] - centers[1]))
        # 縁取りの色はマスクの外周（背景との境目）に多く、本体の色は外周にほとんど出ない
        # 外周の帯の幅は字の大きさに合わせる（固定の px だと、拡大して見ると縁取りの内側しか帯に入らない）
        edge = dtv <= max(1.5, info.size * 0.05)
        edge_share = [edge[labels == k].mean() if (labels == k).any() else 1 for k in range(2)]
        fill_k = int(np.argmin(edge_share))
        out_k = 1 - fill_k
        share = (labels == out_k).mean()
        # 縁取りなら、本体の色はほとんど背景に接しない（外周は縁の色が占める）
        ringed = edge_share[fill_k] < 0.4 and edge_share[out_k] > edge_share[fill_k] + 0.25
        if (d_bg.min() > 60 and d_cc > 90 and 0.2 < share < 0.85 and ringed
                and not _is_blend(centers[out_k], centers[fill_k], bg)):
            info.color = centers[fill_k]
            info.outline = centers[out_k]
            fill_mask = np.zeros_like(mask)
            fill_mask[mask] = labels == fill_k
            # 縁の幅 ≒ 縁ピクセル数 / 本体の輪郭の長さ
            contours, _ = cv2.findContours(fill_mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            perim = sum(len(c) for c in contours) or 1
            info.outline_w = float((labels == out_k).sum() / perim)
            core = fill_mask
        else:
            # 縁取りなし: 背景から遠い上位の色の中央値
            far = dist[mask] >= np.percentile(dist[mask], 60)
            info.color = np.median(pix[far], axis=0)
            if info.size >= 24:
                # 大きな文字は影・光彩が付いていることが多く、「背景から遠い色」が影の色になることがある。
                # 線の中心（縁から一番遠い所）の色を文字の色とする。ただし背景からはっきり離れた色の画素だけ
                # （細い字を拡大して見ていると、線の中心もにじみの中間色になる）
                inner_px = (dtv >= max(1.5, float(dtv.max()) * 0.6)) & (dist[mask] >= np.percentile(dist[mask], 40))
                if inner_px.sum() >= 10:
                    info.color = np.median(pix[inner_px], axis=0)
            core = mask
    else:
        info.color = np.median(pix, axis=0)
        core = mask

    # 線の太さ: 細長い線は 面積 ≒ 幅 × 長さ、輪郭 ≒ 2 × 長さ なので 幅 ≒ 2 × 面積 / 輪郭
    if core.any():
        contours, _ = cv2.findContours(core.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        perim = sum(cv2.arcLength(c, True) for c in contours) or 1.0
        sw = 2.0 * float(core.sum()) / perim
        info.stroke_ratio = sw / max(info.size, 1)
        info.bold = info.stroke_ratio > BOLD_RATIO

    info.centered, info.free_right, info.free_left = _container(img, info)
    return info



BOLD_RATIO = 0.1
_CACHE: dict[bytes, LineInfo] = {}


def analyze_line_cached(img: np.ndarray, line: Line) -> LineInfo:
    """analyze_line と同じ結果。解析に使う画素（行のまわり＋左右にたどる上下の 1 行）が前と同じなら、
    前の結果を今の位置に移して返す（スクロールで同じ行がまた出たとき、解析し直さない）。"""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = line.box
    h = y1 - y0
    pad = max(3, int(round(h * 0.3)))
    rx0, ry0, rx1, ry1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    far = 30 * max(h, 1)
    lx, rx = max(0, x0 - far), min(W, x1 + far + 1)
    hs = hashlib.blake2b(digest_size=16)
    hs.update(np.ascontiguousarray(img[ry0:ry1, rx0:rx1]).tobytes())
    for y in (y0 - 2, y1 + 1):
        if 0 <= y < H:
            hs.update(np.ascontiguousarray(img[y, lx:rx]).tobytes())
    hs.update(repr((line.text, x1 - x0, h, x0 - rx0, y0 - ry0, rx1 - x1, ry1 - y1, x0 - lx, rx - x1,
                    0 <= y0 - 2, y1 + 1 < H)).encode())
    k = hs.digest()
    hit = _CACHE.get(k)
    if hit is None:
        if len(_CACHE) > 5000:
            _CACHE.clear()
        hit = _CACHE[k] = analyze_line(img, line)
        return hit
    return replace(hit, line=line, box=line.box, region=(rx0, ry0, rx1, ry1))


def _is_blend(c, a, b) -> bool:
    """色 c が a と b を混ぜただけの色（文字の縁のにじみ）かどうか。"""
    ab = b - a
    t = float(np.dot(c - a, ab) / max(np.dot(ab, ab), 1e-6))
    if not 0.05 < t < 0.95:
        return False
    off = np.linalg.norm(c - (a + t * ab))
    return off < 30


def _container(img: np.ndarray, info: LineInfo) -> tuple[bool, int, int]:
    """文字の上下の行を左右にたどり、同じ背景色が続く範囲（ボタンなどの囲み）を調べる。
    戻り値: (囲みの中で左右の余白がほぼ同じ＝中央寄せか, 右側に空いている幅)"""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = info.box
    h = max(y1 - y0, 1)
    far = 30 * h
    ys = [y for y in (y0 - 2, y1 + 1) if 0 <= y < H]
    lefts, rights = [], []
    tol = max(25.0, info.bg_std * 3)
    for y in ys:
        row = img[y].astype(np.float32)
        same = np.linalg.norm(row - info.bg, axis=1) < tol
        l = x0
        while l > 0 and same[l - 1] and x0 - l < far:
            l -= 1
        r = x1
        while r < W - 1 and same[r] and r - x1 < far:
            r += 1
        lefts.append(x0 - l)
        rights.append(r - x1)
    if not lefts:
        return False, 0, 0
    lm, rm = min(lefts), min(rights)
    bounded = 2 < lm < 4 * h and 2 < rm < 4 * h
    centered = bool(bounded and abs(lm - rm) <= 0.35 * max(lm, rm) + 3)
    return centered, int(rm), int(lm)


def group_blocks(infos: list[LineInfo]) -> list[Block]:
    """近くて、大きさと色が同じ行を段落にまとめる。"""
    infos = sorted(infos, key=lambda i: (i.box[1], i.box[0]))
    blocks: list[Block] = []
    for inf in infos:
        x0, y0, x1, y1 = inf.box
        placed = False
        for b in blocks:
            last = b.lines[-1]
            lx0, ly0, lx1, ly1 = last.box
            h = max(ly1 - ly0, 1)
            # 写真・イラストの上の大きな文字（サムネイル・ポスター・ミーム）は、行ごとに大きさや色を変えて
            # 強調することが多い。並んで積まれていれば、大きさ・色の違いを広めに許して 1 つの文にする
            poster = inf.bg_std > 20 and last.bg_std > 20
            ratio = max(inf.size, last.size) / max(min(inf.size, last.size), 1)
            if poster:
                # 大きさの推定は、下に伸びる字（g・y など）があるかで変わる（CLASSIC と galage で 1.5 倍の差に出た）。
                # 写真の上の大きな文字は、行の枠の高さでも比べて、近い方を使う
                bh, lh2 = y1 - y0, ly1 - ly0
                ratio = min(ratio, max(bh, lh2) / max(min(bh, lh2), 1))
            same_size = ratio < (1.6 if poster else 1.12)      # ポスターは 2 行目を小さくして積むことが多い（I WANT YOU / FOR U.S. ARMY で 1.45 倍前後）
            # 大きな文字は行間を詰めて組むことが多く、上の行の下端と下の行の上端が少し重なる
            # 傾けて置いた文字（ポスターのシールなど）は行の枠どうしが大きく重なるので、写真の上では 0.6 倍まで許す
            close = (-0.6 * h if poster else 0) <= y0 - ly1 < 0.9 * h
            overlap = min(x1, lx1) - max(x0, lx0) > 0 or abs(x0 - lx0) < 1.5 * h
            if poster:                                 # 大きな文字は左端か中央がそろって積まれているときだけ
                hs = 0.5 * min(h, y1 - y0)
                # 中央揃えは手で置いた文字（ミーム・ポスター）だと少しずれる。中心は字の高さの 0.9 倍まで許す
                overlap = abs(x0 - lx0) < hs or abs((x0 + x1) - (lx0 + lx1)) / 2 < 1.8 * hs
            same_color = np.linalg.norm(inf.color - last.color) < (100 if poster else 60)
            if poster and not same_color:
                # 写真の上で、ほぼ同じ大きさの行がすき間なく積まれていれば、色の推定が外れていても（縁取りや
                # 背景の色を拾うことがある）、行ごとに色を変えて強調していても、1 つの文として訳す
                # 書体や色が行ごとに違っても、描くときは行ごとにその行の見た目で描く（ot/picture.py）
                tight = -0.4 * h <= y0 - ly1 < 0.25 * h
                same_color = tight and ratio < 1.25
            # 傾いた行どうしは、水平な枠で囲むと大きく重なる。まとめると別々の文が 1 つになるので、まとめない。
            # 水平な行と、少しだけ傾いた大きな行（ポスターの筆記体の見出しなど）は、ほかの条件がそろえばまとめる
            t1, t2 = _tilt(inf), _tilt(last)
            a1, a2 = abs(t1), abs(t2)
            tilted = bool((a1 and a2) or max(a1, a2) >= 15 or (max(a1, a2) and not poster))
            if not tilted and (a1 or a2):
                # 片方だけ傾いていると検出された: もう片方の字の並びも同じ向きに傾いていれば（短い語は検出では
                # 傾きを測れないことがある）、傾いたシールの中の 2 行なのでまとめない。測れなければまとめない
                other, t = (last, t1) if a1 else (inf, t2)
                ra = _raw_tilt(other)
                tilted = ra * t > 0 and abs(ra) >= 5
            # 2 つの行の間に別の行が挟まっていれば、続きの文ではない（ポスターの小さな帯の文字など）
            between = any(o is not inf and o is not last and o.box[1] >= ly1 - 2 and o.box[3] <= y0 + 2
                          and min(o.box[2], x1, lx1) > max(o.box[0], x0, lx0) for o in infos)
            if (same_size and close and overlap and same_color and (poster or not inf.centered)
                    and not tilted and not between):
                b.lines.append(inf)
                placed = True
                break
        if not placed:
            blocks.append(Block([inf]))
    for b in blocks:
        b.align = _align(b)
    return blocks


def _raw_tilt(i: LineInfo) -> float:
    """検出した文字の塊の傾き（度、少しの傾きも）。上下逆さまに読んだ向き（±180）も同じ傾き"""
    a = i.line.tilt or i.line.angle
    return (a + 90) % 180 - 90 if a else 0.0


def _tilt(i: LineInfo) -> float:
    """まとめるかどうかを決めるための傾き（度）。はっきり傾いた（ROT_MIN 度以上）ものだけ、ほかは 0"""
    from .ppocr import ROT_MIN
    a = _raw_tilt(i)
    return a if abs(a) >= ROT_MIN else 0.0


def _align(b: Block) -> str:
    if len(b.lines) == 1:
        return "center" if b.lines[0].centered else "left"
    ls = np.array([l.box[0] for l in b.lines], float)
    rs = np.array([l.box[2] for l in b.lines], float)
    cs = (ls + rs) / 2
    spread = {"left": ls.std(), "center": cs.std(), "right": rs.std()}
    return min(spread, key=spread.get)
