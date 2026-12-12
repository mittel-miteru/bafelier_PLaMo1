"""文字の見た目を、Hi-SAM の文字マスクと元の画像から測り、同じ見た目で日本語を描く。

測るもの（Style）:
- 塗り: 色。上下で色が変わっていればグラデーション（上の色・下の色）
- 縁取り: 色と幅（マスクの外側に同じ色の帯があるか、マスクの内側の外周だけ色が違うか）
- 影: ずれの向きと量、色、ぼかし（マスクをずらした所が背景より暗いか）
- 光り（グロー）: 色と広がり（マスクのまわりが背景より明るく、離れるほど薄くなるか）
- 傾き（斜体）と回転、線の太さ、文字の高さ

字形は本物の日本語フォントで描き、見た目だけを重ねる（字が化けない）。
背景の推定には、文字と飾り（縁・影・光り）をまとめて消して埋めた画像を使う。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = {
    ("gothic", False): "C:/Windows/Fonts/YuGothM.ttc",
    ("gothic", True): "C:/Windows/Fonts/YuGothB.ttc",
    ("mincho", False): "C:/Windows/Fonts/yumin.ttf",
    ("mincho", True): "C:/Windows/Fonts/yumindb.ttf",
}
SIZE = 0.9         # 和文の字の高さ ÷ 元の英字の高さ（和文は同じ高さでも大きく見える）
JA_STROKE = 0.8    # 和文の線の太さ ÷ 元の英字の線の太さ
from . import fit  # noqa: E402
from .server import ROOT  # noqa: E402

FONT_DIR = ROOT / "runtime" / "fonts"
NO_HEAD = set("、。，．・：；？！ー）」』】〕〉》’”ぁぃぅぇぉっゃゅょァィゥェォッャュョ")


@dataclass
class Style:
    box: tuple[int, int, int, int]           # 元の文字（マスク）の枠（画像の座標）
    height: float                            # 元の文字の高さ（大文字の高さ くらい）
    stroke: float                            # 塗りの線の太さ px
    fill_top: np.ndarray
    fill_bot: np.ndarray
    gradient: bool = False
    outline: np.ndarray | None = None
    outline_w: float = 0.0
    shadow: np.ndarray | None = None
    shadow_dx: float = 0.0
    shadow_dy: float = 0.0
    shadow_blur: float = 0.0
    glow: np.ndarray | None = None
    glow_r: float = 0.0
    glow_a: float = 0.0
    tex: np.ndarray | None = None            # 塗りの模様（元の文字の枠の大きさ、RGB）。かすれ・ざらつき・模様入りの文字だけ
    rot_w: float = 0.0                       # 傾いた行の、傾きを戻したときの長さと高さ
    rot_h: float = 0.0
    halo: float = 0.0                        # 文字のまわりで背景と明るさが違う幅（にじみ・光り。消す範囲に使う）
    slant: float = 0.0                       # 上へ 1px 行くごとに右へずれる量（斜体なら正）
    angle: float = 0.0                       # 行の回転（度、反時計回りが正）
    align: str = "center"                    # 行の揃え（left / center / right）
    lines: int = 1                           # 元の行数
    pitch: float = 0.0                       # 元の行の間隔

    def describe(self) -> str:
        c = lambda v: "#%02x%02x%02x" % tuple(int(x) for x in v)
        s = [f"高さ{self.height:.0f} 線{self.stroke:.1f}", "塗り " + (f"{c(self.fill_top)}→{c(self.fill_bot)}" if self.gradient else c(self.fill_top))]
        if self.outline is not None:
            s.append(f"縁 {c(self.outline)} {self.outline_w:.1f}px")
        if self.shadow is not None:
            s.append(f"影 {c(self.shadow)} ({self.shadow_dx:+.0f},{self.shadow_dy:+.0f}) ぼかし{self.shadow_blur:.0f}")
        if self.glow is not None:
            s.append(f"光り {c(self.glow)} {self.glow_r:.0f}px")
        if self.tex is not None:
            s.append("模様あり")
        if abs(self.slant) > 0.01:
            s.append(f"斜体 {self.slant:+.2f}")
        if self.halo:
            s.append(f"にじみ{self.halo:.0f}px")
        if abs(self.angle) > 0.5:
            s.append(f"回転 {self.angle:+.1f}°")
        return " / ".join(s)


def _lum(a: np.ndarray) -> np.ndarray:
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


# ---------------- 測る ----------------

SLANT_H = 100.0     # 斜体を測るときは、字の高さがこの px になるように拡大・縮小してから測る（大きさで結果を変えない）


def _slant(m: np.ndarray, h: float) -> float:
    """マスクを横にずらして（せん断）、縦線がいちばん揃う量を探す。揃えるのに必要な量 = 斜体の傾き。"""
    # 縦に近い縁（文字の縦線の左右の縁）の傾きの中央値。縁の向きは、なめらかにしたマスクの明るさの勾配で測る。
    # 斜体の縦線の縁は「上へ 1px で右へ s px」傾いていて、その縁の勾配は (1, s) の向きになる（gy / gx = s）
    k_ = SLANT_H / max(h, 1.0)
    if abs(k_ - 1) > 0.05:
        m = cv2.resize(m.astype(np.float32), None, fx=k_, fy=k_, interpolation=cv2.INTER_LINEAR)
    # 縁の階段（ジャギー）を拾わないようにぼかす。小さな字を拡大すると階段も拡大されるので、その分強く
    f = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2.5 + 0.5 * max(0.0, k_ - 1))
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    sel = (mag > 0.25 * mag.max()) & (np.abs(gx) > 2.0 * np.abs(gy))
    if sel.sum() < 40:
        return 0.0
    # 中央値だと A・V・R の斜めの線に引っぱられる。縦線の縁がそろう一番多い傾き（最頻値）を取る
    r = gy[sel] / gx[sel]
    hist, edges = np.histogram(r, bins=40, range=(-0.5, 0.5), weights=mag[sel])
    hist = np.convolve(hist, [1, 2, 1], "same")
    k = int(np.argmax(hist))
    s = float((edges[k] + edges[k + 1]) / 2)
    # A・V・Y の斜めの線は左右に同じくらい出る。反対向きの傾きよりはっきり多いときだけ斜体とする
    mirror = hist[len(hist) - 1 - k]
    return round(s, 3) if abs(s) >= 0.07 and hist[k] > 1.25 * mirror else 0.0


def _angle(m: np.ndarray, h: float) -> tuple[float, float, float]:
    """行の傾き（度、反時計回りが正）と、傾きを戻したときの行の (長さ, 高さ)。傾いていなければ (0, 0, 0)。
    縦に置いた英字（90 度）まで扱う。"""
    ys, xs = np.nonzero(m)
    if len(xs) < 50:
        return 0.0, 0.0, 0.0
    (cx, cy), (rw, rh), a = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
    if rw < rh:
        a, rw, rh = a - 90, rh, rw
    a = (a + 90) % 180 - 90
    # 細長い（行の形の）ときだけ。cv2 の角度は時計回りが正なので、反時計回りを正にして返す
    if rw < 2.5 * rh or abs(a) < 3:
        return 0.0, 0.0, 0.0
    return -float(a), float(rw), float(rh)


TEX_STD = 9.0       # 塗りの明るさのばらつき（グラデーション分を除く）がこれ以上なら、模様として写す


def _texture(crop: np.ndarray, core: np.ndarray, box, origin, st) -> np.ndarray | None:
    """元の文字の塗りの模様（かすれた印刷・ざらつき・金属っぽさなど）を、文字の枠いっぱいに広げた画像。
    文字の画素（core）の色はそのまま、文字のない所は近くの文字の色で埋める（Telea 法）。
    描くときは新しい字形の枠に合わせて伸縮し、字形の形で切り抜いて塗る。単色・なめらかなグラデーションなら None。"""
    bx0, by0, bx1, by1 = box
    ox, oy = origin
    sub = crop[by0 - oy:by1 - oy, bx0 - ox:bx1 - ox]
    c = core[by0 - oy:by1 - oy, bx0 - ox:bx1 - ox]
    if sub.size == 0 or c.sum() < 50:
        return None
    # ばらつきは線の真ん中の方（縁から 2px 以上内側）だけで見る。縁は背景とのにじみで色が混ざる
    inner = cv2.distanceTransform(c.astype(np.uint8), cv2.DIST_L2, 3) >= 2
    if inner.sum() < 50:
        return None
    # 塗りの色から大きく外れた画素（字の中に入り込んだ縁取り・影・背景）は模様に入れない
    L = _lum(sub.astype(np.float32))
    med = float(np.median(L[inner]))
    ok = np.abs(L - med) <= 60
    inner &= ok
    c = c & ok
    if inner.sum() < 50:
        return None
    lum = _lum(sub[inner].astype(np.float32))
    ys = np.nonzero(inner)[0].astype(np.float32)
    # 上下のグラデーションで説明できる分は除き、残りのばらつき（外れ値に強い四分位範囲）を見る
    A = np.column_stack([np.ones_like(ys), ys])
    coef, *_ = np.linalg.lstsq(A, lum, rcond=None)
    q1, q3 = np.percentile(lum - A @ coef, [25, 75])
    st.tex_spread = float((q3 - q1) / 1.35)
    if st.tex_spread < TEX_STD:
        return None
    hole = (~c).astype(np.uint8)
    field = cv2.inpaint(np.ascontiguousarray(sub), hole, 3, cv2.INPAINT_TELEA)
    return field.astype(np.float32)


def _stroke(m: np.ndarray) -> float:
    """線の太さ: 線の真ん中（中心からの距離が近傍で一番大きい所）の距離 × 2 の、上から 3 割くらいの値。
    中央値だと、明朝やセリフ体の細い横線に引っぱられて、太い縦線の違い（書体の太さ）が出ない。"""
    d = cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    ridge = m & (d >= cv2.dilate(d, np.ones((3, 3), np.uint8)) - 1e-3) & (d >= 1)
    return 2.0 * float(np.percentile(d[ridge], 70)) if ridge.any() else 1.0


def _bands(dist: np.ndarray, img: np.ndarray, bg: np.ndarray, sel: np.ndarray, upto: int):
    """マスクからの距離ごとの (色の中央値, 背景との明るさの差の中央値, ばらつき, 画素数)。
    ばらつき = 中央値の色から 45 以上離れた画素の割合（0〜1）。標準偏差だと、詰まった行の隣の行の文字や
    字の中の穴が少し混ざるだけで大きくなり、縁取りを見落とす。"""
    out = []
    for d in range(1, upto + 1):
        b = sel & (dist > d - 1) & (dist <= d)
        if b.sum() < 8:
            out.append(None)
            continue
        px = img[b].astype(np.float32)
        out.append((np.median(px, axis=0), float(np.median(_lum(px) - _lum(bg[b].astype(np.float32)))),
                    float((np.linalg.norm(px - np.median(px, axis=0), axis=1) > 45).mean()), int(b.sum())))
    return out


def measure(img: np.ndarray, mask: np.ndarray, boxes: list[tuple[int, int, int, int]], rot=None) -> Style | None:
    """img: 画像全体（RGB）、mask: Hi-SAM の文字マスク（画像全体）、boxes: この文の行の枠（OCR）。"""
    H, W = img.shape[:2]
    x0 = min(b[0] for b in boxes); y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes); y1 = max(b[3] for b in boxes)
    lh = float(np.median([b[3] - b[1] for b in boxes]))
    if rot is not None:
        # 傾いた行の水平な枠は、傾いた分だけ縦に大きい。行の高さは傾いた四角の短い辺から（検出の広げた分を除く）
        lh = max(8.0, float(rot[1][1]) / 2.2)
    pad = int(round(lh * 0.6)) + 4
    rx0, ry0, rx1, ry1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    crop = img[ry0:ry1, rx0:rx1]
    # 行の枠に少しでも掛かるマスクの塊だけ（隣の文字は入れない）
    near = np.zeros(crop.shape[:2], bool)
    g = int(round(lh * 0.15))
    for bx0, by0, bx1, by1 in boxes:
        near[max(0, by0 - ry0 - g):by1 - ry0 + g, max(0, bx0 - rx0 - g):bx1 - rx0 + g] = True
    M_rot = None
    if rot is not None:
        # 傾いた行（OCR が傾きを戻して読んだ行）: 水平な枠ではなく、傾いた四角の中だけを見る
        # （水平な枠には、近くの別の文字が入り込む）。M_rot は画像 → 傾きを戻した座標
        (cx, cy), (rw, rh), ang = rot
        M_rot = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
        inv = cv2.invertAffineTransform(M_rot)
        corners = np.array([[cx - rw / 2, cy - rh / 2], [cx + rw / 2, cy - rh / 2],
                            [cx + rw / 2, cy + rh / 2], [cx - rw / 2, cy + rh / 2]], np.float32)
        poly = (corners @ inv[:, :2].T + inv[:, 2]) - np.array([rx0, ry0], np.float32)
        near[:] = False
        cv2.fillPoly(near.view(np.uint8), [np.round(poly).astype(np.int32)], 1)
    raw = mask[ry0:ry1, rx0:rx1]
    n, lab = cv2.connectedComponents(raw.astype(np.uint8), connectivity=8)
    hit = np.unique(lab[raw & near])
    m = np.isin(lab, hit[hit > 0]) & near
    if m.sum() < 30:
        return None

    ys, xs = np.nonzero(m)
    box = (rx0 + int(xs.min()), ry0 + int(ys.min()), rx0 + int(xs.max()) + 1, ry0 + int(ys.max()) + 1)
    if len(boxes) > 1:
        tops = sorted(b[1] for b in boxes)
        pitch = float(np.median(np.diff(tops)))
    else:
        pitch = 0.0
    # 1 行ぶんの文字の高さ: 一番上の行のマスクの縦の広がり（ばらつきを除いて 2〜98%）
    first = m & (np.arange(m.shape[0])[:, None] < (boxes[0][3] - ry0 + g))
    fy = np.nonzero(first)[0] if first.any() else ys
    height = float(np.percentile(fy, 98) - np.percentile(fy, 2) + 1)
    rot_wh = None
    if M_rot is not None:
        # 傾いた行の長さと高さは、文字の画素を傾きを戻した座標に移して測る
        pts = np.column_stack([xs + rx0, ys + ry0]).astype(np.float32)
        q = pts @ M_rot[:, :2].T + M_rot[:, 2]
        rot_wh = (float(np.percentile(q[:, 0], 99) - np.percentile(q[:, 0], 1) + 1),
                  float(np.percentile(q[:, 1], 98) - np.percentile(q[:, 1], 2) + 1))
        height = rot_wh[1]

    # 背景の推定: 文字と飾りの範囲をまとめて消して埋める
    reach = int(round(lh * 0.35)) + 2
    hole = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2))
    bg = cv2.inpaint(np.ascontiguousarray(crop), hole, 5, cv2.INPAINT_TELEA)
    f = crop.astype(np.float32)

    # ---- 塗りと、マスクの内側の縁取り ----
    din = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
    core_t = max(1.5, float(np.percentile(din[m], 90)) * 0.5)
    core = m & (din >= core_t)
    if core.sum() < 20:
        core = m
    rim = m & (din <= max(1.5, lh * 0.02))          # 外周の帯の幅は字の大きさに合わせる
    outline, outline_w = None, 0.0
    cc, rc = np.median(f[core], axis=0), np.median(f[rim], axis=0)
    # 外周の大部分が同じ色か。一部の語だけ色を変えた見出し（I WANT YOU の YOU だけ赤い字に黒い縁など）でも、
    # 多い方の縁取りは写す
    rim_same = float((np.linalg.norm(f[rim] - rc, axis=1) < 60).mean()) if rim.any() else 0.0
    if np.linalg.norm(cc - rc) > 70 and (np.mean(np.std(f[rim], axis=0)) < 40 or rim_same >= 0.6):
        # 外周だけ色が違う: 縁取りがマスクの中に入っている。色が塗りに近づく深さを幅とする
        for d in range(1, int(din.max()) + 1):
            band = m & (din > d) & (din <= d + 1)
            if band.sum() < 8 or np.linalg.norm(np.median(f[band], axis=0) - cc) < np.linalg.norm(cc - rc) * 0.5:
                outline, outline_w = rc, float(d)
                break
        if outline is not None:
            core = m & (din > outline_w)
    fill_px = f[core]
    fy_ = np.nonzero(core)[0].astype(np.float32)
    t = (fy_ - fy_.min()) / max(1.0, float(fy_.max() - fy_.min()))
    # 上下のグラデーション: 色を縦位置の 1 次式で当てはめ、上と下の色の差が大きく、よく当てはまるとき
    A = np.column_stack([np.ones_like(t), t])
    coef, *_ = np.linalg.lstsq(A, fill_px, rcond=None)
    top, bot = coef[0], coef[0] + coef[1]
    resid = fill_px - A @ coef
    r2 = 1 - resid.var(axis=0).sum() / max(1e-6, fill_px.var(axis=0).sum())
    gradient = bool(np.linalg.norm(top - bot) > 45 and r2 > 0.35)
    if not gradient:
        top = bot = np.median(fill_px, axis=0)
    stroke_mask = core if outline is not None else m
    # Hi-SAM のマスクは字の縁のにじみまで含み、線が 1px ほど太く出る
    stroke = max(1.0, _stroke(stroke_mask) - 1.0)

    st = Style(box=box, height=height, stroke=stroke, fill_top=np.clip(top, 0, 255), fill_bot=np.clip(bot, 0, 255),
               gradient=gradient, outline=outline, outline_w=outline_w, lines=len(boxes), pitch=pitch)
    st.tex = _texture(crop, core, box, (rx0, ry0), st)

    # ---- マスクの外側: 縁取り → 影 → 光り ----
    dout = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3)
    sel = near | cv2.dilate(near.astype(np.uint8), np.ones((2 * reach + 1,) * 2, np.uint8)).astype(bool)
    bands = _bands(dout, crop, bg, sel & ~m, reach)
    if st.outline is None and bands[0] is not None:
        c0, dl0, sd0, _ = bands[0]
        far_ = [b for b in bands[max(1, reach // 2):] if b is not None]
        bgc = np.median(bg[sel & (dout > reach * 0.6)].astype(np.float32), axis=0) if far_ else None
        # 外側すぐの帯が、塗りとも背景とも違う一様な色で、数 px 続いて切れる → 縁取り
        # 背景との違いは、推定した背景の明るさではなく、離れた所の実際の色で見る（暗い背景の上の黒い縁取りも拾う）
        if (bgc is not None and sd0 < 0.35 and np.linalg.norm(c0 - st.fill_top) > 70
                and (abs(dl0) > 45 or np.linalg.norm(c0 - np.median(f[sel & ~m & (dout > reach * 0.6)], axis=0)) > 40)):
            w = 1
            for b in bands[1:]:
                if b is None or np.linalg.norm(b[0] - c0) > 45 or b[2] > 0.45:
                    break
                w += 1
            # 縁取りなら、その外側はもう縁の色ではない（黒い板の上の白い文字などを縁取りと間違えない）
            beyond = sel & ~m & (dout > w + 1) & (dout <= w + 4)
            after = (np.linalg.norm(f[beyond] - c0, axis=1) > 45).mean() if beyond.sum() >= 20 else 0.0
            if w <= max(2.0, height * 0.12) and after > 0.6:
                st.outline, st.outline_w = c0, float(w)

    body = m if st.outline is None else (dout <= st.outline_w + 0.5)
    lum_d = _lum(bg.astype(np.float32)) - _lum(f)           # 正 = 背景より暗い
    outside = ~cv2.dilate(body.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    # 影: 文字（縁込み）をずらした所が、背景より暗いか
    # 比べる相手は、文字から同じくらい離れた周りの画素（影の無い側）。背景の推定は使わない
    best = (0.0, 0, 0)
    # 大きな文字（画面で拡大して見ている時など）は粗い刻みで探してから
    # 一番良い所のまわりを 1px 刻みで探し直す（探す数を抑えつつ、拡大率で探せる範囲が変わらないように）
    lim = max(2, int(round(lh * 0.08)))              # 影のずれは字の高さの 8% まで（それ以上は後ろの絵の模様を拾う）
    step = max(1, -(-lim // 12))
    bu = body.astype(np.uint8)
    lum = _lum(f)
    ring = outside & sel & (cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 3) <= lim + 2)
    min_sh = max(20, body.sum() * 0.05)
    min_d2 = max(4, (lh * 0.03) ** 2)                 # 字の縁のにじみと見分ける最小のずれ

    def _try(dx, dy):
        nonlocal best
        if dx * dx + dy * dy < min_d2:
            return
        shm = np.roll(np.roll(bu, dy, 0), dx, 1).astype(bool)
        sh, rest = shm & ring, ring & ~shm
        if sh.sum() < min_sh or rest.sum() < 20:
            return
        s = float(np.median(lum[rest]) - np.median(lum[sh]))
        if s > best[0]:
            best = (s, dx, dy)

    for dy in range(-lim, lim + 1, step):
        for dx in range(-lim, lim + 1, step):
            _try(dx, dy)
    if step > 1 and best[0] > 0:
        _, bx, by = best
        for dy in range(by - step + 1, by + step):
            for dx in range(bx - step + 1, bx + step):
                if (dx, dy) != (bx, by) and abs(dx) <= lim and abs(dy) <= lim:
                    _try(dx, dy)
    s, dx, dy = best
    if s > 35:
        # 反対側にずらした所も同じくらい暗いなら、影ではなく文字のまわり全体が暗いだけ
        opp = np.roll(np.roll(bu, -dy, 0), -dx, 1).astype(bool) & ring
        sh = np.roll(np.roll(bu, dy, 0), dx, 1).astype(bool) & ring
        # 影ならその先（2 倍ずらした所）は背景に戻って明るい。その先も同じくらい暗ければ、後ろの絵の暗い所
        # （ポスターの地の色の境目など）をたまたま拾っただけ
        beyond = np.roll(np.roll(bu, 2 * dy, 0), 2 * dx, 1).astype(bool) & ring & ~sh
        back = beyond.sum() < 20 or float(np.median(lum[beyond]) - np.median(lum[sh])) > s * 0.5
        # 何行かある文は、どの行にも同じずれの影が付いているときだけ（1 行の下にだけ暗い所があるのは後ろの絵）
        each = True
        if len(boxes) > 1:
            for bx in boxes:
                part = np.zeros_like(bu)
                part[max(0, bx[1] - ry0):max(0, bx[3] - ry0), max(0, bx[0] - rx0):max(0, bx[2] - rx0)] = 1
                pb = bu & part
                psh = np.roll(np.roll(pb, dy, 0), dx, 1).astype(bool) & ring
                prest = ring & ~np.roll(np.roll(bu, dy, 0), dx, 1).astype(bool) & cv2.dilate(part, np.ones((2 * lim + 5,) * 2, np.uint8)).astype(bool)
                if psh.sum() < 20 or prest.sum() < 20 or float(np.median(lum[prest]) - np.median(lum[psh])) < 35:
                    each = False
                    break
        if each and back and (opp.sum() < 20 or float(np.median(lum[opp]) - np.median(lum[sh])) > s * 0.5):
            sh = np.roll(np.roll(bu, dy, 0), dx, 1).astype(bool) & outside & sel
            st.shadow = np.median(f[sh], axis=0)
            st.shadow_dx, st.shadow_dy = float(dx), float(dy)
            # 影の端のぼけ: 影の端で、暗さが半分になるまでの幅
            st.shadow_blur = max(0.0, min(lh * 0.1, float(np.std(lum_d[sh])) / 20))

    # 光り: 縁（あれば）のすぐ外が背景より明るく（または暗く）、離れるにつれて薄れる。全周で同じ向き
    d_ring = cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 3)
    # 文字の上側と下側に分けて見る。光り・にじみは全周に同じように付くが、後ろの絵の境目（ポスターの地の色の
    # 違いなど）は片側にしか無い。両側で同じように見えたものだけを光り・にじみとする
    ys_m = np.nonzero(body)[0]
    mid = (ys_m.min() + ys_m.max()) / 2 if len(ys_m) else body.shape[0] / 2
    upper = np.arange(body.shape[0])[:, None] < mid
    sides = [np.broadcast_to(upper, body.shape), np.broadcast_to(~upper, body.shape)]
    shm_ = None if st.shadow is None else np.roll(np.roll(bu, int(st.shadow_dy), 0), int(st.shadow_dx), 1).astype(bool)

    def _prof(side):
        out = []
        for d in range(1, reach + 1):
            b = sel & (d_ring > d - 1) & (d_ring <= d) & ~body & side
            if shm_ is not None:
                b &= ~shm_
            out.append(float(np.median(-lum_d[b])) if b.sum() >= 8 else 0.0)
        return out

    profs = [_prof(sd) for sd in sides]
    prof = [min(a, b) for a, b in zip(*profs)]
    # 明るい光りだけを扱う（暗いにじみは背景の推定の誤差と見分けにくい）
    if len(prof) >= 3 and prof[0] > 30 and prof[1] > 18:
        r = next((i for i, v in enumerate(prof) if v < prof[0] * 0.2), len(prof))
        # 縁取りと見分ける: 光りはだんだん薄れる（2 px 目以降も残る）
        # 光りなら、すぐ外は光りが消えた先の実際の背景より明るい（背景の推定がまわりの暗い絵に引っぱられただけの
        # ときは、すぐ外も先も同じ明るさ）
        b_in = sel & (d_ring > 0) & (d_ring <= 2) & ~body
        b_out = sel & (d_ring > r + 1) & (d_ring <= r + 5) & ~body
        brighter = b_in.sum() >= 8 and b_out.sum() >= 8 and float(np.median(lum[b_in]) - np.median(lum[b_out])) > 20
        if r >= 3 and brighter:
            b1 = sel & (d_ring > 0) & (d_ring <= 2) & ~body
            bgl = float(np.median(_lum(bg[b1].astype(np.float32))))
            st.glow = np.median(f[b1], axis=0)
            # 光りの色の明るさに対して、背景をどれだけ明るくしているか = すぐ外の濃さ
            st.glow_a = float(np.clip(prof[0] / max(20.0, _lum(st.glow) - bgl + prof[0]), 0.3, 1.0))
            st.glow = np.clip(st.glow + (st.glow - np.median(bg[b1].astype(np.float32), axis=0)) * (1 / st.glow_a - 1),
                              0, 255)
            st.glow_r = float(r)

    # にじみ・光りの幅: 文字から離れていき、明るさが遠くの背景と同じくらいに落ち着くまでの距離。
    # 消す範囲をここまで広げないと、残ったにじみが文字の形をなぞっていて、補完がそれを文字として描き戻す
    halos = []
    for side in sides:
        # 文字から離れていく帯ごとの明るさ。にじみ・光りは離れるにつれて変わり、消えると平らになる。
        # 平らになった所までをにじみとする（遠くの背景と比べると、絵の別の所やビューアーの枠まで拾ってしまう）
        L = []
        for d in range(1, reach + 1):
            b_ = sel & ~m & (dout > d - 1) & (dout <= d) & side
            L.append(float(np.median(lum[b_])) if b_.sum() >= 8 else None)
        L = [v for v in L]
        for d in range(len(L) - 3):
            win = L[d:d + 4]
            if None in win:
                continue
            if max(win) - min(win) < 8:
                halos.append(float(d + 1))
                break
        else:
            halos.append(max(2.0, height * 0.02))
    if halos:
        st.halo = min(halos)                  # にじみなら両側に同じように付く。片側だけ広いのは後ろの絵
        # 広げすぎると、文字の後ろの物（戦車の砲身・顔・ポスターの地の模様など）まで消して描き直すことになる。字の高さの 12% まで
        st.halo = min(st.halo, max(4.0, height * 0.12))

    # 斜体: 1 行目の文字の塊だけで測る（塊の大部分が 1 行目の高さに入っているもの。上下の行の端が混ざると外れる）
    b0 = boxes[0]
    n1, lab1, st1, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    row0, row1 = b0[1] - ry0 - g, b0[3] - ry0 + g
    keep1 = np.zeros(n1, bool)
    for i in range(1, n1):
        x, y, w, h, area = st1[i]
        inside = max(0, min(y + h, row1) - max(y, row0)) / max(1, h)
        keep1[i] = inside >= 0.7 and area >= 10
    line0 = keep1[lab1]
    st.slant = _slant(line0 if line0.sum() >= 50 else m, height)
    if rot_wh is not None:
        st.angle = float(-((rot[2] + 180) % 360 - 180))      # 字形を戻す向き（傾きを戻した角度の逆）
        st.rot_w, st.rot_h = rot_wh
        if abs(st.angle) > 20:
            st.slant = 0.0
    elif len(boxes) == 1:
        st.angle, st.rot_w, st.rot_h = _angle(m, lh)
        if st.angle:
            # 傾いた行: 字の高さは、傾きを戻した行の高さ（水平な枠の高さは、傾いた分だけ大きく出る）
            st.height = st.rot_h * 0.9
            if abs(st.angle) > 20:
                st.slant = 0.0          # 大きく傾いた行では、斜体の測り方が当てにならない
    return st


def erase_mask(mask_crop_full: np.ndarray, st: Style, shape) -> np.ndarray:
    """この文を消す範囲（画像全体の bool）。文字＋縁＋影＋光り。"""
    H, W = shape[:2]
    x0, y0, x1, y1 = st.box
    out = np.zeros((H, W), np.uint8)
    # 測りきれなかった縁・影の分のゆとり: 字の高さの 3%（固定の px だと、拡大して見ると影が残り、補完が字を描き戻す）
    spare = max(3.0, st.height * 0.03)
    pad = int(st.outline_w + max(st.glow_r * 1.5, st.halo) + abs(st.shadow_dx) + abs(st.shadow_dy)
              + st.shadow_blur * 2 + spare + 3)
    rx0, ry0, rx1, ry1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    m = mask_crop_full[ry0:ry1, rx0:rx1].astype(np.uint8)
    grow = int(round(max(st.outline_w + st.glow_r * 1.5, st.halo) + spare))
    e = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2))
    if st.shadow is not None:
        e |= np.roll(np.roll(e, int(st.shadow_dy), 0), int(st.shadow_dx), 1)
    out[ry0:ry1, rx0:rx1] = e
    return out > 0


# ---------------- 描く ----------------

_fcache: dict = {}
_ink: dict = {}


def faces(kind: str) -> list[tuple[str, int | None]]:
    """その系統で使える書体（ファイル, 太さ）。同梱の無料フォント（OFL）を優先し、なければ Windows の游書体。
    gothic: Noto Sans JP（太さ 300〜900 を連続で選べる）＋ さらに極太の Dela Gothic One
    mincho: Noto Serif JP（300〜900）
    script: Klee One・Yusei Magic（手書き風）／ rounded: M PLUS Rounded 1c。系統は ot/fontclass.py の 4 系統の判定で決める。"""
    sans, serif, dela = FONT_DIR / "NotoSansJP[wght].ttf", FONT_DIR / "NotoSerifJP[wght].ttf", FONT_DIR / "DelaGothicOne-Regular.ttf"
    if kind == "script":
        # 筆記体・手書き風の英字 → 手書き風の和文: Klee One（鉛筆書き風、普通・やや太）、Yusei Magic（マーカー書き風、太い）
        hand = [FONT_DIR / "KleeOne-Regular.ttf", FONT_DIR / "KleeOne-SemiBold.ttf", FONT_DIR / "YuseiMagic-Regular.ttf"]
        hand = [(str(p), None) for p in hand if p.exists()]
        if hand:
            return hand
    if kind == "rounded":
        rnd = [FONT_DIR / f"MPLUSRounded1c-{w}.ttf" for w in ("Medium", "Bold", "ExtraBold")]
        rnd = [(str(p), None) for p in rnd if p.exists()]
        if rnd:
            return rnd
    if kind == "mincho" and serif.exists():
        return [(str(serif), w) for w in (300, 400, 500, 600, 700, 800, 900)]
    if kind != "mincho" and sans.exists():
        out = [(str(sans), w) for w in (300, 400, 500, 600, 700, 800, 900)]
        return out + ([(str(dela), None)] if dela.exists() else [])
    k = kind if kind in ("gothic", "mincho") else "gothic"
    return [(FONTS[(k, False)], None), (FONTS[(k, True)], None)]


def _font(face, px):
    k = (face, px)
    if k not in _fcache:
        path, w = face
        f = ImageFont.truetype(path, px)
        if w is not None:
            f.set_variation_by_axes([w])
        _fcache[k] = f
    return _fcache[k]


def ink_ratio(face) -> tuple[float, float]:
    """(和文の字の高さ / フォントの px, 線の太さ / px)。実際に描いて、元の文字と同じ測り方で測る。"""
    if face not in _ink:
        px = 200
        im = Image.new("L", (px * 8, px * 2), 0)
        ImageDraw.Draw(im).text((10, px), "東京国際空港漢字", font=_font(face, px), fill=255, anchor="lm")
        a = np.asarray(im) > 127
        rows = np.nonzero(a.any(1))[0]
        _ink[face] = ((rows[-1] - rows[0] + 1) / px, _stroke(a) / px)
    return _ink[face]


def _wrap(text: str, font, width: float) -> list[str]:
    tokens, buf = [], ""
    for ch in text:
        if ch.isascii() and not ch.isspace():
            buf += ch
            continue
        if buf:
            tokens.append(buf); buf = ""
        tokens.append(ch)
    if buf:
        tokens.append(buf)
    lines, cur = [], ""
    for t in tokens:
        if cur and font.getlength(cur + t) > width and t not in NO_HEAD:
            lines.append(cur.rstrip()); cur = t.lstrip()
        else:
            cur += t
    if cur:
        lines.append(cur)
    return lines or [""]


def _layout(st: Style, text: str, kind: str, px_cap: int | None = None):
    """(フォント, 書体, 太らせる px, 行のリスト, 行の間隔)。
    書体（太さ）は元の線の太さに合わせて選び、大きさ・行数・改行位置は、元の文字の枠（st.box）の中に
    必ず収まるように選ぶ（ot/fit.py）。元の大きさより大きくはしない。"""
    bw, bh = st.box[2] - st.box[0], st.box[3] - st.box[1]
    if st.angle and st.rot_w:
        bw, bh = st.rot_w, st.rot_h
    # 線の太さが元に一番近い書体（太さ）を選ぶ。一番太い書体でも足りなければ、同じ色の縁で少しだけ太らせる
    # （和文は画数が多いので、太らせすぎると潰れる。字の大きさの 4% まで。明朝は横線の細さが持ち味なので太らせない）
    target = st.stroke * JA_STROKE
    cands = faces(kind)
    best = None
    for face in cands:
        ih, sr = ink_ratio(face)
        px0 = max(8, int(round(st.height / ih * SIZE)))
        cost = abs(target - sr * px0)
        if best is None or cost < best[0]:
            best = (cost, face, px0, sr)
    _, face, px0, sr = best
    px_start = min(px0, px_cap) if px_cap else px0
    cap = px0 * 0.04 if (kind != "mincho" and face == cands[-1]) else 0
    extra = int(np.clip(round((target - sr * px0) / 2), 0, cap))
    ow = int(round(st.outline_w)) if st.outline is not None else 0
    ih = ink_ratio(face)[0]

    def ex_at(px):
        return int(round(extra * px / px0))

    f, px, lines, pitch, ok = fit.fit(
        text, bw, bh, lambda p: _font(face, p), px_start, px_min=min(px_start, MIN_PX), gap=1.12, ink=ih,
        extra_w=lambda p: 2 * (ex_at(p) + ow) + abs(st.slant) * p * ih,
        extra_h=lambda p: 2 * (ex_at(p) + ow))
    return f, face, ex_at(px), lines, pitch, ok


def _grad(h: int, w: int, top: np.ndarray, bot: np.ndarray, y0: int, y1: int) -> np.ndarray:
    ys = np.clip((np.arange(h, dtype=np.float32) - y0) / max(1, y1 - y0), 0, 1)[:, None, None]
    return np.broadcast_to(top + (bot - top) * ys, (h, w, 3)).astype(np.float32)


def _draw_glyphs(st: Style, f, extra: int, lines: list[str], pitch: float, ow: int):
    """字形（塗りの範囲 g と、縁込みの範囲 o。0〜1）を描き、斜体と回転をかける。"""
    margin = int(ow + st.glow_r * 2 + abs(st.shadow_dx) + abs(st.shadow_dy) + st.shadow_blur * 3 + f.size)
    widths = [f.getlength(s) + 2 * extra for s in lines]
    cw = int(max(widths)) + 2 * margin
    ch = int(pitch * (len(lines) - 1) + f.size * 1.3) + 2 * margin
    glyph = Image.new("L", (cw, ch), 0)
    outl = Image.new("L", (cw, ch), 0)
    dg, do = ImageDraw.Draw(glyph), ImageDraw.Draw(outl)
    for i, s in enumerate(lines):
        shift = {"left": 0.0, "right": 1.0}.get(st.align, 0.5)
        x = margin + (max(widths) - widths[i]) * shift + extra
        y = margin + f.size * 0.65 + i * pitch
        dg.text((x, y), s, font=f, fill=255, anchor="lm", stroke_width=extra, stroke_fill=255)
        do.text((x, y), s, font=f, fill=255, anchor="lm", stroke_width=extra + ow, stroke_fill=255)
    g = np.asarray(glyph, np.float32) / 255
    o = np.asarray(outl, np.float32) / 255
    rows = np.nonzero(g.max(1) > 0.5)[0]
    yc = (rows[0] + rows[-1]) / 2 if len(rows) else ch / 2
    M = np.float32([[1, -st.slant, st.slant * yc], [0, 1, 0]])
    if st.angle:
        R = cv2.getRotationMatrix2D((cw / 2, ch / 2), st.angle, 1.0)
        M = (np.vstack([R, [0, 0, 1]]) @ np.vstack([M, [0, 0, 1]]))[:2].astype(np.float32)
    if st.slant or st.angle:
        g = cv2.warpAffine(g, M, (cw, ch), flags=cv2.INTER_LINEAR)
        o = cv2.warpAffine(o, M, (cw, ch), flags=cv2.INTER_LINEAR)
    return g, o


MIN_PX = 8          # これより小さくしないと枠に収まらない訳は、描かずに元の文字を残す（読めない大きさにしない）


def can_fit(st: Style, text: str, kind: str = "gothic") -> bool:
    """訳文が、読める大きさ（MIN_PX 以上）で元の文字の枠に収まるか。"""
    return _layout(st, text, kind)[5]


def render(bg: np.ndarray, st: Style, text: str, kind: str = "gothic") -> np.ndarray:
    """消した背景 bg（画像全体 RGB）に、st の見た目で text を描いた画像を返す。"""
    ow = int(round(st.outline_w)) if st.outline is not None else 0
    bw, bh = st.box[2] - st.box[0], st.box[3] - st.box[1]
    cap = None
    # 描いた後の実際の大きさ（縁・斜体・回転・字形の出っ張りまで込み）で確かめ、枠からはみ出したら縮めて描き直す
    for _ in range(6):
        f, bold, extra, lines, pitch, _ = _layout(st, text, kind, cap)
        g, o = _draw_glyphs(st, f, extra, lines, pitch, ow)
        ys, xs = np.nonzero(o > 0.15)
        if not len(xs):
            return bg
        w_, h_ = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        if (w_ <= bw + 1 and h_ <= bh + 1) or f.size <= MIN_PX:
            break
        cap = max(MIN_PX, int(f.size * min(bw / w_, bh / h_)) - 1)
    cw, ch = g.shape[1], g.shape[0]
    ys, xs = np.nonzero(o > 0.15)

    # 置く位置: 新しい字形（縁込み）の中心を、元の文字の枠の中心に
    gcy = (ys.min() + ys.max()) / 2
    bx0, by0, bx1, by1 = st.box
    if st.align == "left":
        ox = int(round(bx0 - xs.min()))
    elif st.align == "right":
        ox = int(round(bx1 - xs.max()))
    else:
        ox = int(round((bx0 + bx1) / 2 - (xs.min() + xs.max()) / 2))
    oy = int(round((by0 + by1) / 2 - gcy))

    out = bg.astype(np.float32).copy()
    H, W = out.shape[:2]
    sx0, sy0 = max(0, -ox), max(0, -oy)
    dx0, dy0 = max(0, ox), max(0, oy)
    w_ = min(cw - sx0, W - dx0)
    h_ = min(ch - sy0, H - dy0)
    if w_ <= 0 or h_ <= 0:
        return bg
    reg = out[dy0:dy0 + h_, dx0:dx0 + w_]
    G = g[sy0:sy0 + h_, sx0:sx0 + w_, None]
    O = o[sy0:sy0 + h_, sx0:sx0 + w_, None]

    def over(color, alpha):
        nonlocal reg
        reg[:] = reg * (1 - alpha) + color * alpha

    body = O if ow else G
    if st.glow is not None:
        # 字形（縁込み）からの距離で薄れていく光り。すぐ外で glow_a、glow_r で 0
        r = max(1.0, st.glow_r)
        d = cv2.distanceTransform((body[..., 0] < 0.5).astype(np.uint8), cv2.DIST_L2, 5)
        a = st.glow_a * np.clip(1 - d / (r * 1.3), 0, 1) ** 1.6
        over(np.asarray(st.glow, np.float32), a[..., None])
    if st.shadow is not None:
        sh = np.roll(np.roll(body[..., 0], int(st.shadow_dy), 0), int(st.shadow_dx), 1)
        if st.shadow_blur > 0.5:
            sh = cv2.GaussianBlur(sh, (0, 0), st.shadow_blur)
        over(np.asarray(st.shadow, np.float32), sh[..., None])
    if ow:
        over(np.asarray(st.outline, np.float32), O)
    rows = np.nonzero(G[..., 0].max(1) > 0.5)[0]
    gy0, gy1 = (rows[0], rows[-1]) if len(rows) else (0, h_)
    fill = _grad(h_, w_, st.fill_top, st.fill_bot, gy0, gy1)
    if st.tex is not None:
        # 元の文字の塗りの模様を、新しい字形の枠に合わせて伸縮して写す
        cols = np.nonzero(G[..., 0].max(0) > 0.5)[0]
        if len(rows) and len(cols):
            gx0, gx1 = cols[0], cols[-1]
            tw, th = max(1, gx1 - gx0 + 1), max(1, gy1 - gy0 + 1)
            fill = fill.copy()
            fill[gy0:gy0 + th, gx0:gx0 + tw] = cv2.resize(st.tex, (tw, th), interpolation=cv2.INTER_LINEAR)
    over(fill, G)
    return np.clip(out, 0, 255).astype(np.uint8)
