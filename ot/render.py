"""訳文を、元の文字の書式（色・大きさ・太さ・縁取り・揃え）に合わせて描く。"""
from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

from . import fit
from .analyze import Block

JP_SCALE = 0.88          # 和文は同じ px でも英字より大きく見えるので少し小さく
MIN_SHRINK = 0.6         # 収まらないときに縮める下限
NO_HEAD = set("、。，．・：；？！ー）」』】〕〉》’”ぁぃぅぇぉっゃゅょァィゥェォッャュョ")
_cache: dict = {}


def _font(face, px: int):
    """face = (フォントのファイル, 太さ)。ot/textstyle.faces が返す形。"""
    from .textstyle import _font as face_font
    return face_font(face, px)


_ratio_cache: dict = {}


def face_stroke_ratio(face) -> float:
    """書体の線の太さ / 文字の大きさ。実際に和文を描いて、解析（ot/analyze.py）と同じ式（2 × 面積 / 輪郭の長さ）で測る。"""
    if face not in _ratio_cache:
        import cv2
        import numpy as np
        px = 100
        im = Image.new("L", (px * 9, px * 2), 0)
        ImageDraw.Draw(im).text((10, px), "設定を変更する画面", font=_font(face, px), fill=255, anchor="lm")
        m = (np.asarray(im) > 127).astype(np.uint8)
        contours, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        perim = sum(cv2.arcLength(c, True) for c in contours) or 1.0
        _ratio_cache[face] = 2.0 * float(m.sum()) / perim / px
    return _ratio_cache[face]


def pick_face(kind: str, target_sw: float, px: int, size: float, bold: bool):
    """(書体, 足りない分を縁で太らせる px)。
    大きな文字（24px 以上）は、元の線の太さ（px）に一番近い太さの書体を選ぶ。一番太い書体でも足りなければ、
    同じ色の縁で少し太らせる（字の大きさの 4% まで。明朝は横線の細さが持ち味なので太らせない）。
    小さい文字は線の太さの測定がにじみで不安定なので、太字かどうかだけ見る（太字 700・普通 400 に近いもの）。"""
    from .textstyle import faces
    cands = faces(kind)
    if size < 24:
        want = 700 if bold else 400
        named = [f for f in cands if f[1] is not None]
        if named:
            return min(named, key=lambda f: abs(f[1] - want)), 0
        return cands[1 if bold and len(cands) > 1 else 0], 0
    face = min(cands, key=lambda f: abs(face_stroke_ratio(f) * px - target_sw))
    cap = px * 0.04 if (kind != "mincho" and face == cands[-1]) else 0
    extra = int(min(cap, max(0, round((target_sw - face_stroke_ratio(face) * px) / 2))))
    return face, extra


def _wrap(text: str, font, width: float) -> list[str]:
    """文字単位で折り返す。英単語や数字の途中では切らず、行頭禁則も守る。"""
    tokens: list[str] = []
    buf = ""
    for ch in text:
        if ch.isascii() and not ch.isspace():
            buf += ch
            continue
        if buf:
            tokens.append(buf)
            buf = ""
        tokens.append(ch)
    if buf:
        tokens.append(buf)
    lines, cur = [], ""
    for t in tokens:
        if cur and font.getlength(cur + t) > width and not (t in NO_HEAD):
            lines.append(cur.rstrip())
            cur = t.lstrip()
        else:
            cur += t
    if cur:
        lines.append(cur)
    return lines or [""]


def _rgb(c):
    return tuple(int(round(v)) for v in c)


MIN_PX = 8          # これより小さくしないと枠に収まらない訳は、描かずに元の文字を残す（読めない大きさにしない）


def can_fit(block: Block, text: str, kind: str = "gothic") -> bool:
    """訳文が、読める大きさ（MIN_PX 以上）で元の文字の枠に収まるか。"""
    return draw_block(None, block, text, kind, dry=True)


def draw_block(img, block: Block, text: str, kind: str = "gothic", dry: bool = False):
    first = block.lines[0]
    x0, y0, x1, y1 = block.box
    width = max(x1 - x0, 1)
    height = y1 - y0
    n_src = len(block.lines)
    pitch = ((block.lines[-1].box[1] - first.box[1]) / (n_src - 1)) if n_src > 1 else None
    base = max(8, int(round(first.size * JP_SCALE)))
    target_sw = first.stroke_ratio * first.size          # 元の文字の線の太さ（px）
    face, extra0 = pick_face(kind, target_sw, base, first.size, first.bold)
    stroke_w = int(round(first.outline_w)) if first.outline is not None else 0
    # 大きさ・行数・改行位置は、元の文字の枠（block.box）の中に必ず収まるように選ぶ（ot/fit.py）
    f, px, lines, lh, _ok = fit.fit(
        text, width, height, lambda p: _font(face, p), base, px_min=min(base, MIN_PX),
        gap=(pitch / max(1.0, first.size * JP_SCALE)) if pitch else 1.25, ink=0.92,
        extra_w=lambda p: 2 * (stroke_w + extra0 * p / base), extra_h=lambda p: 2 * (stroke_w + extra0 * p / base))

    if dry:
        return _ok
    d = ImageDraw.Draw(img)
    fill = _rgb(first.color)
    stroke_fill = _rgb(first.outline) if first.outline is not None else None
    # 太い文字（サムネ・見出し）: 書体の太さで足りない分は、同じ色の縁で太らせる（元の線の太さに合わせる）
    extra = int(round(extra0 * px / base))
    # 縦位置: 元と同じ行数なら元の各行の位置に。違えば、枠の中で上下の真ん中に
    if len(lines) == n_src and n_src > 1:
        top = (first.box[1] + first.box[3]) / 2
        lh = pitch
    else:
        top = (y0 + y1) / 2 - ((len(lines) - 1) * lh) / 2
    sw_all = stroke_w + extra
    pos = []
    for i, s in enumerate(lines):
        w = f.getlength(s)
        if block.align == "center":
            cx = (x0 + x1) / 2
            x = cx - w / 2
        elif block.align == "right":
            x = x1 - w - sw_all
        else:
            x = x0 + sw_all                    # 縁・太らせた分も枠の内側に
        pos.append((x, top + i * lh))
    # 実際の字形の外形（縁込み）で、枠からはみ出す分だけずらす（字の出っ張り・上下の位置のずれを直す）
    ink = [f.getbbox(s, anchor="lm", stroke_width=sw_all) for s in lines]
    L = min(x + b[0] for (x, _), b in zip(pos, ink)); R = max(x + b[2] for (x, _), b in zip(pos, ink))
    T = min(y + b[1] for (_, y), b in zip(pos, ink)); B = max(y + b[3] for (_, y), b in zip(pos, ink))
    dx = (x0 - L) if L < x0 else ((x1 - R) if R > x1 else 0)
    dy = (y0 - T) if T < y0 else ((y1 - B) if B > y1 else 0)
    if R - L > x1 - x0:
        dx = (x0 + x1) / 2 - (L + R) / 2
    if B - T > y1 - y0:
        dy = (y0 + y1) / 2 - (T + B) / 2
    for s, (x, y) in zip(lines, pos):
        x, y = x + dx, y + dy
        if stroke_w:
            d.text((x, y), s, font=f, fill=stroke_fill, anchor="lm", stroke_width=stroke_w + extra, stroke_fill=stroke_fill)
        d.text((x, y), s, font=f, fill=fill, anchor="lm", stroke_width=extra, stroke_fill=fill if extra else None)
