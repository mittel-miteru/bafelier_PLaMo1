"""写真・イラストの上の文字（サムネイルの大きな文字など）を、新しい方法で置き換える。

1. Hi-SAM（ot/textseg.py）で、その辺りの画素を「文字」と「それ以外」に塗り分ける
2. 文字の見た目（色・グラデーション・縁・影・光り・斜体・太さ）を測る（ot/textstyle.py）
3. 文字と飾りを消し、跡を学習済みの補完で埋める（ot/inpaint.py: LaMa → MI-GAN → Telea の順に使えるもの）
4. 測った見た目で訳文を日本語フォントで描く

使えない環境（Hi-SAM の ONNX がない等）では available() が False になり、写真の上の文字は今までどおり訳さない。
"""
from __future__ import annotations

import threading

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
    global _seg, _inp
    with _lock:
        if _seg is None:
            _seg = textseg.shared("auto")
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
        return _seg, _inp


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
    if available():
        seg, inp = _models()
        print("写真の上の文字:", textseg.label(), "/ 消し跡の補完:", inp.kind if inp else "なし")


def text_mask(arr: np.ndarray, blocks) -> np.ndarray:
    """blocks のまわりだけを切り出して Hi-SAM に通し、画像全体の大きさの文字マスクを返す。"""
    seg, _ = _models()
    H, W = arr.shape[:2]
    m = np.zeros((H, W), bool)
    if not blocks:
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


def apply(out: np.ndarray, orig: np.ndarray, pairs, mask: np.ndarray):
    """out（ほかの文字を置き換え済みの画像）に、pairs = [(ブロック, 訳)] を新しい方法で描く。
    戻り値: (描いた画像, 描いた所の枠のリスト)。測れなかったブロックは描かない（元の文字のまま）。"""
    _, inp = _models()
    styles = []
    hole = np.zeros(out.shape[:2], bool)
    for b, tr in pairs:
        # Hi-SAM がこの文字をほとんど拾えていなければ、消し残して上に重ねてしまうので描かない（英語のまま）
        cover = [float(mask[li.box[1]:li.box[3], li.box[0]:li.box[2]].mean()) for li in b.lines]
        if min(cover) < MIN_COVER:
            continue
        st = textstyle.measure(orig, mask, [li.box for li in b.lines],
                               rot=b.lines[0].line.rot if len(b.lines) == 1 else None)
        if st is None:
            continue
        st.align = b.align
        if not textstyle.can_fit(st, tr, b.font_kind):
            continue                    # 読める大きさで元の枠に収まらない訳は描かない（元の文字を残す）
        em = textstyle.erase_mask(mask, st, orig.shape)
        styles.append((b, tr, st, em))
        hole |= em
    if not styles:
        return out, []
    img = inp.fill(out, hole) if inp is not None else out
    boxes = []
    for b, tr, st, em in styles:
        before = img
        img = textstyle.render(img, st, tr, b.font_kind)
        # 描いた所の枠（消した範囲と、描いて変わった範囲を合わせたもの）
        ch = (np.abs(img.astype(np.int16) - before.astype(np.int16)).max(2) > 2) | em
        x0, y0, x1, y1 = b.box
        ys, xs = np.nonzero(ch)
        if len(xs):
            x0, y0, x1, y1 = min(x0, xs.min()), min(y0, ys.min()), max(x1, xs.max() + 1), max(y1, ys.max() + 1)
        boxes.append((int(x0), int(y0), int(x1), int(y1)))
    return img, boxes

