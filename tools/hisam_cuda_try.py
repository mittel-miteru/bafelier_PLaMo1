"""確認用: Hi-SAM（SAM-TS-B、TextSeg）を PyTorch の CUDA 版で動かし、FP32 と FP16 の速さと当たり具合を測る。
.venv（CUDA 版 PyTorch 入り）で実行する
出力: out/hisam/<名前>_cuda_<fp32|fp16>.png（元 | 文字の画素 | 文字以外）"""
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
os.chdir(SRC)
import torch.utils.checkpoint as _cp  # noqa: E402
_cp.checkpoint = lambda fn, *a, **k: fn(*a)  # 推論では勾配の節約は不要
from hi_sam.modeling.build import model_registry  # noqa: E402

torch.backends.cudnn.benchmark = True
args = Namespace(checkpoint="pretrained_checkpoint/sam_tss_b_textseg.pth", model_type="vit_b", hier_det=False,
                 attn_layers=1, prompt_len=12)
M = model_registry["vit_b"](args).eval().cuda()


@torch.no_grad()
def logits(x: torch.Tensor) -> torch.Tensor:
    """x: [1,3,1024,1024] RGB 0–255（右と下を 0 埋め）→ [1024,1024] の logits"""
    x = (x - M.pixel_mean) / M.pixel_std
    emb = M.image_encoder(x)
    sparse = M.modal_aligner(emb)
    _, hr, _, _ = M.mask_decoder(image_embeddings=emb, image_pe=M.prompt_encoder.get_dense_pe(),
                                 sparse_prompt_embeddings=sparse, multimask_output=False)
    return torch.nn.functional.interpolate(hr.float(), (1024, 1024), mode="bilinear", align_corners=False)[0, 0]


def infer(img: np.ndarray, fp16: bool) -> np.ndarray:
    h, w = img.shape[:2]
    s = 1024 / max(h, w)
    nh, nw = round(h * s), round(w * s)
    x = np.zeros((1024, 1024, 3), np.float32)
    x[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    t = torch.from_numpy(x.transpose(2, 0, 1)[None]).cuda()
    with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
        out = logits(t)
    out = out[:nh, :nw].cpu().numpy()
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)


yt = Image.open(ROOT / "testdata/real_youtube.png")
SCREENS = {
    "layers_object": Image.open(ROOT / "testdata/layers_object.png"),
    "layers_text": Image.open(ROOT / "testdata/layers_text.png"),
    "layers_style": Image.open(ROOT / "testdata/layers_style.png"),
    "meme": Image.open(ROOT / "testdata/meme.png").crop((440, 180, 1500, 760)),
    "veritasium": Image.open(ROOT / "testdata/veritasium.png").crop((410, 220, 1720, 1032)),
    "youtube": yt.crop((240, 120, 1920, 900)),
}
out = ROOT / "out" / "hisam"
out.mkdir(parents=True, exist_ok=True)
ref = {}
for fp16 in (False, True):
    tag = "fp16" if fp16 else "fp32"
    for _ in range(3):
        infer(np.zeros((64, 64, 3), np.uint8), fp16)   # 準備運転を測定から外す
    print(f"--- {tag}", flush=True)
    for name, im in SCREENS.items():
        arr = np.asarray(im.convert("RGB"))
        ts = []
        for _ in range(3):
            torch.cuda.synchronize()
            t = time.perf_counter()
            m = infer(arr, fp16) > 0
            ts.append(time.perf_counter() - t)
        Image.fromarray(np.concatenate([arr, np.where(m[..., None], arr, 0).astype(np.uint8),
                                        np.where(m[..., None], 255, arr).astype(np.uint8)], axis=1)).save(out / f"{name}_cuda_{tag}.png")
        msg = f"{name}: {min(ts) * 1000:.0f}ms"
        if fp16:
            r = ref[name]
            msg += f"  FP32 との一致 {(r & m).sum() / max(1, (r | m).sum()):.1%}"
        else:
            ref[name] = m
        gt = ROOT / f"testdata/{name}_text.png"
        if gt.exists():
            g = np.asarray(Image.open(gt)) > 127
            k = np.ones((3, 3), np.uint8)
            edge = (cv2.dilate(g.astype(np.uint8), k) > 0) & ~(cv2.erode(g.astype(np.uint8), k) > 0)
            gi, pi = g & ~edge, m & ~edge
            msg += f"  拾えた割合 {(gi & pi).sum() / max(1, gi.sum()):.1%}  正しい割合 {(gi & pi).sum() / max(1, pi.sum()):.1%}"
        print(msg, flush=True)
print(f"GPU メモリ最大 {torch.cuda.max_memory_allocated() / 2**20:.0f}MB")
