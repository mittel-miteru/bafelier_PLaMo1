"""確認用: Hi-SAM（SAM-TS-B、TextSeg で学習）で画面の文字の画素を塗り分ける（PyTorch・CPU）。
runtime/hisam/src に Hi-SAM のコードと重み（pretrained_checkpoint/sam_tss_b_textseg.pth・sam_vit_b_01ec64.pth）がある前提。
出力: out/hisam/<名前>.png（元 | 文字の画素 | 文字以外）。正解（testdata/layers_*_text.png）があれば当たり具合も出す。
python tools/hisam_try.py [--patch]   （--patch: 512 四方に切って 384 ずつずらして読む。Hi-SAM の README の方法）"""
import os
import sys
import time
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "runtime" / "hisam" / "src"
sys.path.insert(0, str(SRC))
os.chdir(SRC)                                  # Hi-SAM は重みを pretrained_checkpoint/ から相対パスで読む
from hi_sam.modeling.build import model_registry  # noqa: E402
from hi_sam.modeling.predictor import SamPredictor  # noqa: E402

torch.set_num_threads(4)
args = Namespace(checkpoint="pretrained_checkpoint/sam_tss_b_textseg.pth", model_type="vit_b", hier_det=False,
                 attn_layers=1, prompt_len=12)
model = model_registry["vit_b"](args).eval()
pred = SamPredictor(model)

yt = Image.open(ROOT / "testdata/real_youtube.png")
SCREENS = {
    "layers_object": Image.open(ROOT / "testdata/layers_object.png"),
    "layers_text": Image.open(ROOT / "testdata/layers_text.png"),
    "layers_style": Image.open(ROOT / "testdata/layers_style.png"),
    "game": Image.open(ROOT / "testdata/game.png"),
    "meme": Image.open(ROOT / "testdata/meme.png").crop((440, 180, 1500, 760)),
    "veritasium": Image.open(ROOT / "testdata/veritasium.png").crop((410, 220, 1720, 1032)),
    "youtube": yt.crop((240, 120, 1920, 900)),
    "settings": Image.open(ROOT / "testdata/settings.png"),
}


def run(img: np.ndarray) -> np.ndarray:
    if "--patch" not in sys.argv:
        pred.set_image(img)
        _, hr, _, _ = pred.predict(multimask_output=False, return_logits=True)
        return hr[0] > model.mask_threshold
    h, w = img.shape[:2]
    acc = np.zeros((h, w), np.float32)
    cnt = np.zeros((h, w), np.float32)
    for y in list(range(0, max(1, h - 512), 384)) + [max(0, h - 512)]:
        for x in list(range(0, max(1, w - 512), 384)) + [max(0, w - 512)]:
            p = img[y:y + 512, x:x + 512]
            pred.set_image(p)
            _, hr, _, _ = pred.predict(multimask_output=False, return_logits=True)
            acc[y:y + p.shape[0], x:x + p.shape[1]] += hr[0][:p.shape[0], :p.shape[1]]
            cnt[y:y + p.shape[0], x:x + p.shape[1]] += 1
    return acc / np.maximum(cnt, 1) > model.mask_threshold


out = ROOT / "out" / "hisam"
out.mkdir(parents=True, exist_ok=True)
tag = "_patch" if "--patch" in sys.argv else ""
for name, im in SCREENS.items():
    arr = np.asarray(im.convert("RGB"))
    t = time.perf_counter()
    with torch.no_grad():
        m = run(arr)
    dt = time.perf_counter() - t
    text_img = np.where(m[..., None], arr, 0).astype(np.uint8)
    other = np.where(m[..., None], 255, arr).astype(np.uint8)
    Image.fromarray(np.concatenate([arr, text_img, other], axis=1)).save(out / f"{name}{tag}.png")
    msg = f"{name}: {arr.shape[1]}x{arr.shape[0]} {dt:.1f}s"
    gt = ROOT / f"testdata/{name}_text.png"
    if gt.exists():
        g = np.asarray(Image.open(gt)) > 127
        edge = (cv2.dilate(g.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~(cv2.erode(g.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        gi, pi = g & ~edge, m & ~edge
        msg += f"  拾えた割合 {(gi & pi).sum() / max(1, gi.sum()):.1%}  正しい割合 {(gi & pi).sum() / max(1, pi.sum()):.1%}"
    print(msg, flush=True)
