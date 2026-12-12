"""Hi-SAM の文字マスクから行の枠を作り、元の画像をその枠で切り出して読む試し。

  python tools/textseg_crop_read.py testdata/real_youtube.png [--min-h 24]

PP-OCR の「文字を見つける」段階を飛ばし、切り出しを読み取り部分に直接渡す。
大きな文字（高さ min-h 以上）だけを対象にする。out/textseg_crop/<名前>.png に枠と訳を描く。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ot import ppocr, textseg  # noqa: E402
from ot.server import LlamaServer  # noqa: E402
from ot.translate import make_translator  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
from textseg_translate_try import text_mask  # noqa: E402

OUT = ROOT / "out" / "textseg_crop"


def line_boxes(m: np.ndarray, min_h: int) -> list[tuple[int, int, int, int]]:
    """マスクの塊を、横に並んだもの同士でつないで行の枠にする。
    つなぐのは、高さが近く（0.5〜2 倍）、上下が半分以上重なり、すき間が高さの 1.5 倍以内のもの。"""
    n, _, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    comps = [tuple(int(v) for v in st[i][:4]) for i in range(1, n) if st[i][4] >= 6]
    boxes = [[x, y, x + w, y + h] for x, y, w, h in comps]
    changed = True
    while changed:
        changed = False
        boxes.sort()
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                ha, hb = a[3] - a[1], b[3] - b[1]
                big = max(ha, hb)
                ov = min(a[3], b[3]) - max(a[1], b[1])
                gap = max(a[0], b[0]) - min(a[2], b[2])
                # 小さい塊（i の点・句読点など）は高さが違っても、大きい方の行の中にあれば入れる
                inside = ov >= 0.8 * min(ha, hb) and min(ha, hb) < 0.5 * big
                if (ov >= 0.5 * min(ha, hb) and (0.5 <= ha / max(1, hb) <= 2 or inside)
                        and gap <= 1.5 * big):
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del boxes[j]
                    changed = True
                    break
            if changed:
                break
    return [tuple(b) for b in boxes if b[3] - b[1] >= min_h and b[2] - b[0] >= b[3] - b[1] * 0.8]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--min-h", type=int, default=24)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    seg = textseg.shared("auto")
    ocr = ppocr.shared()
    server = LlamaServer().start()
    tr = make_translator(server.url, server.kind)
    font = ImageFont.truetype("C:/Windows/Fonts/meiryo.ttc", 20)
    try:
        for p in map(Path, a.images):
            img = Image.open(p).convert("RGB")
            rgb = np.asarray(img)
            bgr = np.ascontiguousarray(rgb[:, :, ::-1])
            H, W = rgb.shape[:2]
            m = text_mask(seg, rgb, True)
            boxes = line_boxes(m, a.min_h)
            # 枠を高さの 15% 広げて切り出す
            padded = []
            for x0, y0, x1, y1 in boxes:
                d = max(2, int((y1 - y0) * 0.15))
                padded.append((max(0, x0 - d), max(0, y0 - d), min(W, x1 + d), min(H, y1 + d)))
            direct = ocr.recognize_boxes(bgr, padded)
            # 比べ: 切り出しを 2 倍にして、見つける段階からやり直す
            redet = []
            for b in padded:
                c = img.crop(b)
                c = c.resize((c.width * 2, c.height * 2), Image.LANCZOS)
                redet.append(" ".join(ln.text for ln in ocr.read(c)))
            srcs = [t for t, _, _ in direct]
            trs = tr.translate(srcs, srcs)

            print(f"\n=== {p.name}  大きな文字の行 {len(boxes)}")
            im = img.copy()
            d = ImageDraw.Draw(im)
            for b, (t, sc, _), rd, ja in zip(padded, direct, redet, trs):
                print(f"  直接 {t!r} ({sc:.2f}) | 見つけ直し {rd!r} → {ja}")
                d.rectangle(b, outline=(255, 0, 255), width=3)
                d.text((b[0], b[3] + 2), f"{t} → {ja}", fill=(255, 255, 0), font=font,
                       stroke_width=2, stroke_fill=(0, 0, 0))
            im.save(OUT / f"{p.stem}.png")
    finally:
        server.stop()


if __name__ == "__main__":
    main()
