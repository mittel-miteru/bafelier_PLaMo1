"""OCR の各段の時間と、倍率を変えたときの読み取り結果を比べる。"""
import asyncio
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ot import ocr  # noqa: E402


def t(f, *a, n=3, **k):
    best = 1e9
    for _ in range(n):
        s = time.perf_counter()
        r = f(*a, **k)
        best = min(best, time.perf_counter() - s)
    return r, best


for name in ["real_youtube", "settings", "game"]:
    img = Image.open(ROOT / f"testdata/{name}.png").convert("RGB")
    if name == "real_youtube":
        img = img.crop((0, 120, 1920, 1032))      # ブラウザの中身くらい
    print(f"== {name} {img.size}")
    for sc in (1.0, 1.5, 2.0):
        r, dt = t(ocr.recognize, img, sc, "ja")
        print(f"  ja x{sc}: {dt:.3f}s  ja-words={sum(1 for l in r for w in l.words if ocr._JA.search(w.text))}")
    base = None
    for sc in (1.0, 1.5, 2.0):
        r, dt = t(ocr.recognize, img, sc)
        txt = [l.text for l in r]
        print(f"  en x{sc}: {dt:.3f}s  lines={len(r)}  avg-plaus={sum(ocr._plausibility(x) for x in txt) / max(1, len(txt)):.2f}")
        if sc == 2.0:
            base = set(txt)
        if sc == 1.5:
            s15 = set(txt)
    print("   only x2:", sorted(base - s15)[:8])
    print("   only x1.5:", sorted(s15 - base)[:8])
    r, dt = t(ocr.recognize_screen, img, n=2)
    print(f"  recognize_screen: {dt:.3f}s")
