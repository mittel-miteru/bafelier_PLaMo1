"""CPU と GPU（auto）で、YouTube の画面を訳す時間とサーバーのメモリを比べる。"""
import sys
import time
from pathlib import Path

import psutil
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ot.pipeline import process  # noqa: E402
from ot.server import DEVICE_CACHE, LlamaServer  # noqa: E402
from ot.translate import LocalLLMTranslator  # noqa: E402

img = Image.open(ROOT / "testdata/real_youtube.png")
shots = [("first", img.crop((240, 120, 1920, 900))), ("scrolled", img.crop((240, 250, 1920, 1030)))]
for dev in sys.argv[1:] or ["auto", "cpu"]:
    t = time.perf_counter()
    s = LlamaServer(port=8095, device=dev).start()
    st = time.perf_counter() - t
    try:
        tr = LocalLLMTranslator(s.url)
        out = []
        for name, im in shots:
            t = time.perf_counter()
            r = process(im, tr)
            out.append(f"{name} {time.perf_counter() - t:.2f}s (translate {r.timings['translate']:.2f})")
        mem = psutil.Process(s.proc.pid).memory_info().private / 2**20
        print(dev, s.device_label, f"start {st:.1f}s", " / ".join(out), f"server private {mem:.0f}MB", flush=True)
    finally:
        s.stop()
if DEVICE_CACHE.exists():
    print(DEVICE_CACHE.read_text(encoding="utf-8"))
