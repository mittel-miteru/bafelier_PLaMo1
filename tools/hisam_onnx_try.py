"""確認用: 書き出した Hi-SAM の ONNX を DirectML（GPU）と CPU で動かし、速さと当たり具合を測る。
python tools/hisam_onnx_try.py [--cpu] [--patch]
出力: out/hisam/<名前>_onnx[_patch].png（元 | 文字の画素 | 文字以外）"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "runtime" / "hisam" / "sam_ts_b_textseg.onnx"
cpu = "--cpu" in sys.argv
patch = "--patch" in sys.argv
prov = ["CPUExecutionProvider"] if cpu else [("DmlExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
so = ort.SessionOptions()
t = time.perf_counter()
sess = ort.InferenceSession(str(MODEL), so, providers=prov)
print("読み込み", f"{time.perf_counter() - t:.1f}s", sess.get_providers()[0], flush=True)


def infer(img: np.ndarray) -> np.ndarray:
    """img: RGB uint8。長い辺を 1024 に合わせて推論し、元の大きさの logits を返す。"""
    h, w = img.shape[:2]
    s = 1024 / max(h, w)
    nh, nw = round(h * s), round(w * s)
    x = np.zeros((1024, 1024, 3), np.float32)
    x[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = sess.run(None, {"image": x.transpose(2, 0, 1)[None]})[0][0, 0]
    return cv2.resize(out[:nh, :nw], (w, h), interpolation=cv2.INTER_LINEAR)


def run(img: np.ndarray) -> np.ndarray:
    if not patch:
        return infer(img) > 0
    h, w = img.shape[:2]
    acc = np.zeros((h, w), np.float32)
    cnt = np.zeros((h, w), np.float32)
    for y in list(range(0, max(1, h - 512), 384)) + [max(0, h - 512)]:
        for x in list(range(0, max(1, w - 512), 384)) + [max(0, w - 512)]:
            p = img[y:y + 512, x:x + 512]
            acc[y:y + p.shape[0], x:x + p.shape[1]] += infer(p)
            cnt[y:y + p.shape[0], x:x + p.shape[1]] += 1
    return acc / np.maximum(cnt, 1) > 0


yt = Image.open(ROOT / "testdata/real_youtube.png")
SCREENS = {
    "layers_object": Image.open(ROOT / "testdata/layers_object.png"),
    "layers_text": Image.open(ROOT / "testdata/layers_text.png"),
    "layers_style": Image.open(ROOT / "testdata/layers_style.png"),
    "meme": Image.open(ROOT / "testdata/meme.png").crop((440, 180, 1500, 760)),
    "veritasium": Image.open(ROOT / "testdata/veritasium.png").crop((410, 220, 1720, 1032)),
    "youtube": yt.crop((240, 120, 1920, 900)),
    "settings": Image.open(ROOT / "testdata/settings.png"),
}
out = ROOT / "out" / "hisam"
out.mkdir(parents=True, exist_ok=True)
tag = "_onnx" + ("_cpu" if cpu else "") + ("_patch" if patch else "")
infer(np.zeros((64, 64, 3), np.uint8))          # 初回の準備を測定から外す
for name, im in SCREENS.items():
    arr = np.asarray(im.convert("RGB"))
    t = time.perf_counter()
    m = run(arr)
    dt = time.perf_counter() - t
    Image.fromarray(np.concatenate([arr, np.where(m[..., None], arr, 0).astype(np.uint8),
                                    np.where(m[..., None], 255, arr).astype(np.uint8)], axis=1)).save(out / f"{name}{tag}.png")
    msg = f"{name}: {arr.shape[1]}x{arr.shape[0]} {dt * 1000:.0f}ms"
    gt = ROOT / f"testdata/{name}_text.png"
    if gt.exists():
        g = np.asarray(Image.open(gt)) > 127
        k = np.ones((3, 3), np.uint8)
        edge = (cv2.dilate(g.astype(np.uint8), k) > 0) & ~(cv2.erode(g.astype(np.uint8), k) > 0)
        gi, pi = g & ~edge, m & ~edge
        msg += f"  拾えた割合 {(gi & pi).sum() / max(1, gi.sum()):.1%}  正しい割合 {(gi & pi).sum() / max(1, pi.sum()):.1%}"
    print(msg, flush=True)
