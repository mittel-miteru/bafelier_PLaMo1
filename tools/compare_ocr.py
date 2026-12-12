"""Windows OCR（今の recognize_screen）と PP-OCRv6 を、同じ画像で速さ・読みを比べる。"""
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ot import ocr  # noqa: E402
from ot.ppocr import PPOCR  # noqa: E402

pp = PPOCR(*(sys.argv[1:3] if len(sys.argv) >= 3 else ()))
for name, box in [("settings", None), ("game", None), ("real_youtube", (0, 120, 1920, 1032))]:
    img = Image.open(ROOT / f"testdata/{name}.png").convert("RGB")
    if box:
        img = img.crop(box)
    pp.read(img)                                       # 準備運転
    t = time.perf_counter()
    a = pp.read(img)
    ta = time.perf_counter() - t
    ocr._REREAD_CACHE.clear()
    t = time.perf_counter()
    b = ocr.recognize_screen(img)
    tb = time.perf_counter() - t
    print(f"== {name}  PP-OCRv6 {ta:.2f}s (det {pp.timings['det']:.2f} rec {pp.timings['rec']:.2f}, {pp.timings['n']} boxes)"
          f"  /  Windows OCR {tb:.2f}s")
    print("  -- PP-OCRv6")
    for ln in a:
        print("   ", ln.box, ln.text)
    print("  -- Windows OCR")
    for ln in b:
        print("   ", ln.box, ln.text)
