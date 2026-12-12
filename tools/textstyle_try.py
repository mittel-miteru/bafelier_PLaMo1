"""元の文字の見た目（塗り・グラデーション・縁・影・光り・斜体）を Hi-SAM のマスクから測り、
同じ見た目で訳文を描く試し（ot/textstyle.py）。今の描き方（ot/render.py）と並べる。

  python tools/textstyle_try.py testdata/veritasium.png testdata/real_youtube.png

out/textstyle/<名前>_new.png（新）、_old.png（今の方法）、_cmp_<番号>.png（元 | 今 | 新 の切り出し）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import time  # noqa: E402

from ot import analyze, inpaint, ocr, pipeline, textseg, textstyle  # noqa: E402
from ot.server import LlamaServer  # noqa: E402
from ot.translate import make_translator  # noqa: E402
from textseg_translate_try import text_mask  # noqa: E402

OUT = ROOT / "out" / "textstyle"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--min-size", type=float, default=22, help="この大きさ以上の文字だけ（写真の上の大きな文字）")
    ap.add_argument("--inpaint", default="telea,migan,lama", help="消し跡の埋め方（カンマ区切り）")
    ap.add_argument("--harmonize", action="store_true", help="PCT-Net でなじませた版も作る（手元の試し専用）")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    inpainters = {k: inpaint.Inpainter(k) for k in a.inpaint.split(",")}
    seg = textseg.shared("auto")
    harm = None
    if a.harmonize:
        from ot.harmonize import Harmonizer      # 手元の試し専用（学習済みモデルのライセンスが不明）
        harm = Harmonizer()
        print("なじませ: 読み込み済み", flush=True)
    server = LlamaServer().start()
    tr = make_translator(server.url, server.kind)
    try:
        for p in map(Path, a.images):
            img = Image.open(p).convert("RGB")
            arr = np.asarray(img)
            mask = text_mask(seg, arr, True)
            lines = ocr.recognize_screen_pp(img)
            blocks = analyze.group_blocks([analyze.analyze_line_cached(arr, ln) for ln in lines])
            picked = []
            for b in blocks:
                if max(li.size for li in b.lines) < a.min_size:
                    continue
                x0, y0, x1, y1 = b.box
                if mask[y0:y1, x0:x1].mean() < 0.05:
                    continue
                picked.append(b)
            texts = [b.text for b in picked]
            trs = tr.translate(texts, texts) if texts else []

            # 今の方法
            old = np.asarray(pipeline._compose(arr, list(zip(picked, trs))))

            # 新しい方法: 全部の文を測ってから、まとめて消して、1 つずつ描く
            styles = []
            hole = np.zeros(arr.shape[:2], bool)
            for b, t in zip(picked, trs):
                st = textstyle.measure(arr, mask, [li.box for li in b.lines])
                if st is None or t.strip() == b.text.strip():
                    styles.append(None)
                    continue
                st.align = b.align
                styles.append(st)
                hole |= textstyle.erase_mask(mask, st, arr.shape)
            erased, drawn = {}, {}
            for k, ip in inpainters.items():
                s = time.perf_counter()
                erased[k] = ip.fill(arr, hole)
                print(f"  消す（{k}）{time.perf_counter() - s:.2f}s")
                d = erased[k]
                for b, t, st in zip(picked, trs, styles):
                    if st is not None:
                        d = textstyle.render(d, st, t, b.font_kind)
                drawn[k] = d
                Image.fromarray(d).save(OUT / f"{p.stem}_new_{k}.png")
            new = drawn[list(drawn)[-1]]
            if harm is not None:
                # なじませ: 文の近く（文字の高さの 2 倍まで）を切り出し、描いた所だけをなじませる
                k = list(drawn)[-1]
                base, d = erased[k], drawn[k].copy()
                diff = np.abs(d.astype(np.int16) - base.astype(np.int16)).max(2) > 6
                s = time.perf_counter()
                for b, st in zip(picked, styles):
                    if st is None:
                        continue
                    x0, y0, x1, y1 = st.box
                    pd = int((y1 - y0) * 2) + 16
                    cx0, cy0 = max(0, x0 - pd), max(0, y0 - pd)
                    cx1, cy1 = min(arr.shape[1], x1 + pd), min(arr.shape[0], y1 + pd)
                    fg = cv2.GaussianBlur(diff[cy0:cy1, cx0:cx1].astype(np.float32), (3, 3), 0)
                    d[cy0:cy1, cx0:cx1] = harm.run(np.ascontiguousarray(d[cy0:cy1, cx0:cx1]), fg)
                print(f"  なじませ {time.perf_counter() - s:.2f}s")
                drawn[k + "+harm"] = d
                Image.fromarray(d).save(OUT / f"{p.stem}_new_{k}_harm.png")

            for f in OUT.glob(f"{p.stem}_cmp_*.png"):
                f.unlink()
            Image.fromarray(old).save(OUT / f"{p.stem}_old.png")
            Image.fromarray(new).save(OUT / f"{p.stem}_new.png")
            print(f"\n=== {p.name}")
            H, W = arr.shape[:2]
            for i, (b, t, st) in enumerate(zip(picked, trs, styles)):
                print(f"[{i}] {b.text!r} → {t}")
                if st is None:
                    print("    （描かない）")
                    continue
                print("    " + st.describe())
                x0, y0, x1, y1 = b.box
                pad = int((y1 - y0) * 0.6) + 10
                cx0, cy0, cx1, cy1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
                # 元 | 消しただけ（方法ごと）| 描いたもの（方法ごと）
                tiles = [arr] + [erased[k] for k in erased] + [drawn[k] for k in drawn if k != "telea"]
                sep = np.full((cy1 - cy0, 6, 3), 255, np.uint8)
                row = []
                for tl in tiles:
                    row += [tl[cy0:cy1, cx0:cx1], sep]
                Image.fromarray(np.hstack(row[:-1])).save(OUT / f"{p.stem}_cmp_{i}.png")
    finally:
        server.stop()
    # 切り出しを 1 枚にまとめる（大きな文字の分だけ）
    ims = [Image.open(f) for f in sorted(OUT.glob("*_cmp_*.png"))]
    ims = [i for i in ims if i.height >= 60]
    if ims:
        sheet = Image.new("RGB", (max(i.width for i in ims), sum(i.height + 8 for i in ims)), (128, 128, 128))
        y = 0
        for i in ims:
            sheet.paste(i, (0, y))
            y += i.height + 8
        sheet.save(OUT / "sheet.png")


if __name__ == "__main__":
    main()
