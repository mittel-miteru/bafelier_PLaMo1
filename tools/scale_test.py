"""拡大率を変えても結果がそろうかを確かめる。

同じ画像を何段階かの拡大率にして翻訳の処理に通し、次をくらべる:
- まとまり: どの英文が 1 つの文にまとめられたか（英文の並び）
- 置き換えた文: 日本語に置き換えた文の英文
- 置き方: 描いた所の枠（元の大きさに縮めて、100% のときの枠と重なる割合）

  python tools/scale_test.py [画像 ...] [--scales 0.75,1,1.6,2]
結果の画像は out/scale_test/<名前>_<拡大率>.png。ずれがあれば一覧で出す（終了コード 1）。
"""
from __future__ import annotations

import argparse
import difflib
import re
import sys
import time
import warnings
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from ot import picture, pipeline, ppocr  # noqa: E402
from ot.pipeline import process  # noqa: E402
from ot.server import LlamaServer  # noqa: E402
from ot.translate import make_translator  # noqa: E402

OUT = ROOT / "out" / "scale_test"
DEFAULT = ["testdata/rotated.png", "testdata/settings.png", "testdata/posters/classic_garage.jpg",
           "testdata/posters/simba_meme.jpg", "testdata/veritasium.png", "testdata/real_youtube.png"]


def norm(t: str) -> str:
    return " ".join(t.split()).lower()


def key(t: str) -> str:
    return re.sub(r"[^a-z0-9]", "", t.lower())


def unmatched(a, b) -> list[str]:
    """a のうち、b に似た文（綴りの読み違い 1〜2 文字程度は同じとみなす）が無いもの。"""
    bk = [key(x) for x in b]
    out = []
    for x in a:
        k = key(x)
        if len(k) < 2:
            continue
        if not any(k == y or difflib.SequenceMatcher(None, k, y).ratio() >= 0.8 for y in bk):
            out.append(x)
    return sorted(out)


def run(img: Image.Image, tr, s: float):
    w, h = img.size
    im = img if s == 1 else img.resize((round(w * s), round(h * s)), Image.LANCZOS)
    t = time.perf_counter()
    res = process(im, tr)
    dt = time.perf_counter() - t
    groups = sorted(norm(b.text) for b in res.blocks if len(b.text.strip()) > 1)
    done = {}
    for b in res.blocks:                     # 描いた所の枠に大部分が入っている文 = 置き換えた文
        area = max(1, (b.box[2] - b.box[0]) * (b.box[3] - b.box[1]))
        for sb in res.shown or []:
            ix = min(b.box[2], sb[2]) - max(b.box[0], sb[0])
            iy = min(b.box[3], sb[3]) - max(b.box[1], sb[1])
            if ix > 0 and iy > 0 and ix * iy > 0.3 * area:
                done[norm(b.text)] = [v / s for v in b.box]
                break
    shown = [[v / s for v in box] for box in (res.shown or [])]
    return im, res, dt, groups, done, shown


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="*")
    ap.add_argument("--scales", default="0.75,1,1.6,2")
    ap.add_argument("--out", default=None, help="結果の画像の置き場（既定: out/scale_test）")
    a = ap.parse_args()
    global OUT
    if a.out:
        OUT = ROOT / a.out
    scales = [float(v) for v in a.scales.split(",")]
    files = a.images or DEFAULT
    OUT.mkdir(parents=True, exist_ok=True)
    ppocr.shared("cpu")
    picture.warm()
    srv = LlamaServer(port=8091).start()
    bad = 0
    try:
        tr = make_translator(srv.url, srv.kind, parallel=srv.parallel)
        for f in files:
            path = Path(f) if Path(f).is_absolute() else ROOT / f
            if not path.exists():
                print(f"\n=== {Path(f).stem}: 画像がありません（公開版に入っていないテスト画像は飛ばす）")
                continue
            img = Image.open(path).convert("RGB")
            name = Path(f).stem
            rows = {}
            for s in scales:
                im, res, dt, groups, done, shown = run(img, tr, s)
                rows[s] = (groups, done, shown, dt)
                res.image.save(OUT / f"{name}_{int(s * 100)}.png")
            base = rows[1.0] if 1.0 in rows else rows[scales[0]]
            print(f"\n=== {name}")
            for s in scales:
                groups, done, shown, dt = rows[s]
                g_diff = unmatched(groups, base[0]) + unmatched(base[0], groups)
                d_miss = unmatched(list(base[1]), list(done))
                d_extra = unmatched(list(done), list(base[1]))
                # 置き方: 100% で描いた所の枠それぞれに、一番重なる枠
                ious = [max((iou(b0, b1) for b1 in shown), default=0.0) for b0 in base[2]]
                place = sum(ious) / len(ious) if ious else 1.0
                ok = not g_diff and not d_miss and not d_extra and place >= 0.6
                bad += 0 if ok else 1
                print(f"  {int(s * 100):3d}%  {dt:5.1f}s  置き換え {len(done):2d}  置き方の重なり {place:.2f}  "
                      + ("そろっている" if ok else "ずれあり"))
                for t in g_diff[:5]:
                    print(f"        まとまりが違う: {t[:60]!r}")
                for t in d_miss[:5]:
                    print(f"        置き換えなかった: {t[:60]!r}")
                for t in d_extra[:5]:
                    print(f"        余分に置き換えた: {t[:60]!r}")
    finally:
        srv.stop()
    print("\nずれ:", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
