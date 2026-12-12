"""使い方: python tools/run_image.py 入力.png [出力フォルダ] [--url URL --model 名前]
置き換えた画像（*_ja.png）と、推定結果を描いた確認用画像（*_debug.png）を書き出す。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image  # noqa: E402

from ot.pipeline import process  # noqa: E402
from ot.translate import LocalLLMTranslator, StubTranslator  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", default=str(ROOT / "out"))
    ap.add_argument("--url")
    ap.add_argument("--model", default="local")
    a = ap.parse_args()
    tr = LocalLLMTranslator(a.url) if a.url else StubTranslator(ROOT / "testdata" / "stub_ja.json")
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    for p in map(Path, a.images):
        r = process(Image.open(p), tr)
        r.image.save(out / f"{p.stem}_ja.png")
        r.debug.save(out / f"{p.stem}_debug.png")
        ms = " ".join(f"{k}={v * 1000:.0f}ms" for k, v in r.timings.items())
        print(f"== {p.name}: {ms}")
        for b, t in zip(r.blocks, r.translations):
            li = b.lines[0]
            print(f"  [{b.align:6}] {li.size:4.0f}px sw={li.stroke_ratio:.3f} bold={li.bold} "
                  f"bgstd={li.bg_std:5.1f} color={tuple(int(c) for c in li.color)} "
                  f"outline={None if li.outline is None else tuple(int(c) for c in li.outline)}/{li.outline_w:.1f} "
                  f"| {b.text!r} -> {t!r}")


if __name__ == "__main__":
    main()
