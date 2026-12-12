"""確認用: 確かめる画面を一通り置き換えて、out/cmp/<名前>.png（元 | 置き換え後）に保存する。
python tools/compare_screens.py ラベル [--pictures]   （--pictures: 写真の上の文字も訳す）"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image  # noqa: E402

from ot import pipeline, ppocr  # noqa: E402
from ot.server import LlamaServer  # noqa: E402
from ot.translate import make_translator  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
yt = Image.open(ROOT / "testdata/real_youtube.png")
SCREENS = {
    "youtube": yt.crop((240, 120, 1920, 900)),
    "settings": Image.open(ROOT / "testdata/settings.png"),
    "game": Image.open(ROOT / "testdata/game.png"),
    "meme": Image.open(ROOT / "testdata/meme.png").crop((440, 180, 1500, 760)),
    "veritasium": Image.open(ROOT / "testdata/veritasium.png").crop((410, 220, 1720, 1032)),
}
label = sys.argv[1] if len(sys.argv) > 1 else "now"
pipeline.SKIP_PICTURE_TEXT = "--pictures" not in sys.argv
out = ROOT / "out" / "cmp"
out.mkdir(parents=True, exist_ok=True)
ppocr.shared("auto")
with LlamaServer(port=8095, device="auto") as s:
    tr = make_translator(s.url, s.kind, parallel=s.parallel)
    for name, im in SCREENS.items():
        im = im.convert("RGB")
        t = time.perf_counter()
        r = pipeline.process(im, tr)
        print(name, f"{time.perf_counter() - t:.2f}s", {k: round(v, 2) for k, v in r.timings.items()}, flush=True)
        for b, tx in zip(r.blocks, r.translations):
            if tx != b.text:
                print("   ", b.text[:50], "->", tx[:40])
        r.image.save(out / f"{name}_{label}.png")
        r.debug.save(out / f"{name}_{label}_debug.png")
