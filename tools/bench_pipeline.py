import sys, time
sys.path.insert(0, ".")
from PIL import Image
from ot.server import LlamaServer
from ot.translate import make_translator
from ot.pipeline import process
img = Image.open("testdata/real_youtube.png")
shots = [("settings", Image.open("testdata/settings.png")), ("game", Image.open("testdata/game.png")),
         ("yt_first", img.crop((240, 120, 1920, 900))), ("yt_scrolled", img.crop((240, 250, 1920, 1030)))]
from ot import ppocr
for dev in sys.argv[1:] or ["auto"]:
    ppocr._shared = None
    ppocr.shared(dev); print("OCR:", ppocr.gpu_label())
    t = time.perf_counter()
    with LlamaServer(port=8095, device=dev) as s:
        print(s.model.name, s.device_label, f"start {time.perf_counter()-t:.1f}s", flush=True)
        tr = make_translator(s.url, s.kind, parallel=s.parallel)
        for name, im in shots:
            t = time.perf_counter(); r = process(im, tr); dt = time.perf_counter() - t
            r.image.save(f"out/plamo_{dev}_{name}.png")
            print(" ", name, f"{dt:.2f}s", {k: round(v, 2) for k, v in r.timings.items()}, flush=True)
