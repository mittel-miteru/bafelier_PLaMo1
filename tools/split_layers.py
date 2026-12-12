"""確認用: 画面を「文字」と「文字以外」に分けて並べる（out/layers/<名前>.png）。
左から: 元 | 文字の画素だけ | 文字以外だけ | 文字を取り除いた背景。
testdata/layers_*_text.png（正解の文字の画素）があれば、当たり具合も出す:
  拾えた割合 = 正解の文字の画素のうち文字と分類できた割合（残ると消し残しになる）
  正しい割合 = 文字と分類した画素のうち本当に文字だった割合（低いと文字でない物まで消す）"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from ot import analyze, layers, ocr, ppocr  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
yt = Image.open(ROOT / "testdata/real_youtube.png")
SCREENS = {
    "layers_object": Image.open(ROOT / "testdata/layers_object.png"),
    "layers_text": Image.open(ROOT / "testdata/layers_text.png"),
    "layers_style": Image.open(ROOT / "testdata/layers_style.png"),
    "youtube": yt.crop((240, 120, 1920, 900)),
    "settings": Image.open(ROOT / "testdata/settings.png"),
    "game": Image.open(ROOT / "testdata/game.png"),
    "meme": Image.open(ROOT / "testdata/meme.png").crop((440, 180, 1500, 760)),
    "veritasium": Image.open(ROOT / "testdata/veritasium.png").crop((410, 220, 1720, 1032)),
}
out = ROOT / "out" / "layers"
out.mkdir(parents=True, exist_ok=True)
ppocr.shared("auto")
for name, im in SCREENS.items():
    im = im.convert("RGB")
    arr = np.asarray(im)
    lines = ocr.recognize_screen(im)
    infos = [analyze.analyze_line(arr, ln) for ln in lines]
    t = time.perf_counter()
    L = layers.split(arr, infos)
    dt = time.perf_counter() - t
    text_img = np.where(L.text[..., None], arr, 0).astype(np.uint8)
    other_img = np.where(L.text[..., None], 255, arr).astype(np.uint8)
    Image.fromarray(np.concatenate([arr, text_img, other_img, L.background], axis=1)).save(out / f"{name}.png")
    msg = f"{name}: {len(lines)}行 {dt * 1000:.0f}ms"
    gt = ROOT / f"testdata/{name}_text.png"
    if gt.exists():
        g = np.asarray(Image.open(gt)) > 127
        # 縁の 1px のにじみは、どちらに分けても問題ないので数えない
        edge = (cv2.dilate(g.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~(cv2.erode(g.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        gi, pi = g & ~edge, L.text & ~edge
        recall = (gi & pi).sum() / max(1, gi.sum())
        precision = (gi & pi).sum() / max(1, pi.sum())
        msg += f"  拾えた割合 {recall:.1%}  正しい割合 {precision:.1%}  （読めた行: {', '.join(l.text for l in lines)}）"
    print(msg, flush=True)
