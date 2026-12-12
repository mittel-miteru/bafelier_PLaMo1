"""Hi-SAM で取り出した文字だけの画像を OCR して翻訳する試し。

  python tools/textseg_translate_try.py testdata/veritasium.png [--patch]

元の画像をそのまま OCR した結果とも並べる。out/textseg_tr/<名前>_*.png と結果の表を出す。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ot import ocr, textseg  # noqa: E402
from ot.server import LlamaServer  # noqa: E402
from ot.translate import make_translator, worth_translating  # noqa: E402

OUT = ROOT / "out" / "textseg_tr"


def text_mask(seg: textseg.TextSeg, arr: np.ndarray, patch: bool) -> np.ndarray:
    if not patch:
        return seg.mask(arr)
    h, w = arr.shape[:2]
    acc = seg.logits(arr)
    win, stride = 512, 384
    for y in range(0, max(1, h - win + stride), stride):
        for x in range(0, max(1, w - win + stride), stride):
            y0, x0 = min(y, max(0, h - win)), min(x, max(0, w - win))
            sub = seg.logits(arr[y0:y0 + win, x0:x0 + win])
            acc[y0:y0 + win, x0:x0 + win] = np.maximum(acc[y0:y0 + win, x0:x0 + win], sub)
    return acc > 0


def clean_image(m: np.ndarray, arr: np.ndarray, style: str) -> Image.Image:
    """bw: 文字だけを白地に黒で描く。keep: 文字の周り数画素は元の画素のまま残し、他を白にする。"""
    if style == "bw":
        out = np.full(m.shape, 255, np.uint8)
        out[m] = 0
        return Image.fromarray(out).convert("RGB")
    if style == "cut":          # 文字の画素だけ元の色、他は黒
        out = np.zeros_like(arr)
        out[m] = arr[m]
        return Image.fromarray(out)
    near = cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    out = np.full_like(arr, 255)
    out[near] = arr[near]
    return Image.fromarray(out)


def on_mask(lines, m: np.ndarray, frac: float = 0.08):
    """元の画像を読んだ行のうち、枠の中に Hi-SAM の文字画素がある程度あるもの。"""
    out = []
    for box, t in lines:
        x0, y0, x1, y1 = map(int, box)
        sub = m[max(0, y0):y1, max(0, x0):x1]
        if sub.size and sub.mean() >= frac:
            out.append((box, t))
    return out


def lines_text(lines) -> list[tuple[tuple, str]]:
    return [(ln.box, ln.text) for ln in lines if worth_translating(ln.text)]


def draw(img: Image.Image, pairs, path: Path):
    im = img.copy()
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype("C:/Windows/Fonts/meiryo.ttc", 18)
    for (box, src), tr in pairs:
        d.rectangle(box, outline=(255, 0, 255), width=2)
        d.text((box[0], box[3] + 2), tr, fill=(255, 255, 0), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    im.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--patch", action="store_true", help="512 マスの窓でも探す（小さい文字も拾う）")
    ap.add_argument("--style", choices=["bw", "cut", "keep", "ocr"], default="keep",
                    help="bw=白地に黒 / keep=文字の周りだけ元の画素 / ocr=元を読んで文字の所の行だけ")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    seg = textseg.shared("auto")
    print("文字の塗り分け:", textseg.label())
    server = LlamaServer().start()
    tr = make_translator(server.url, server.kind)
    try:
        for p in a.images:
            p = Path(p)
            img = Image.open(p).convert("RGB")
            arr = np.asarray(img)
            s = time.perf_counter()
            m = text_mask(seg, arr, a.patch)
            t_seg = time.perf_counter() - s
            m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
            s = time.perf_counter()
            raw_lines = lines_text(ocr.recognize_screen_pp(img))
            if a.style == "ocr":        # 元の画像を読み、Hi-SAM が文字と言った所の行だけ取る
                seg_lines = on_mask(raw_lines, m)
            else:
                clean = clean_image(m, arr, a.style)
                clean.save(OUT / f"{p.stem}_{a.style}.png")
                seg_lines = lines_text(ocr.recognize_screen_pp(clean))
            t_ocr = time.perf_counter() - s

            s = time.perf_counter()
            srcs = [t for _, t in seg_lines]
            trs = tr.translate(srcs, srcs) if srcs else []
            t_tr = time.perf_counter() - s
            draw(img, list(zip(seg_lines, trs)), OUT / f"{p.stem}_{a.style}_tr.png")

            print(f"\n=== {p.name}  塗り分け {t_seg:.1f}s / OCR {t_ocr:.1f}s / 翻訳 {t_tr:.1f}s")
            print("-- 文字だけの画像から読んだ行 → 訳")
            for (_, src), t in zip(seg_lines, trs):
                print(f"  {src!r} → {t}")
            print("-- （比較）元の画像をそのまま読んだ行")
            for _, src in raw_lines:
                print(f"  {src!r}")
    finally:
        server.stop()


if __name__ == "__main__":
    main()
