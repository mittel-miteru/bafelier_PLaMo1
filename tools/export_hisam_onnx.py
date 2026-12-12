"""Hi-SAM（SAM-TS-B、TextSeg）を ONNX に書き出す。DirectML（GPU）と CPU で動かすため（ot/textseg.py が使う）。
前提: runtime/hisam/src に Hi-SAM のコード、src/pretrained_checkpoint/ に sam_tss_b_textseg.pth と sam_vit_b_01ec64.pth。
入力: image float32 [1,3,1024,1024]（RGB 0–255、右と下を 0 で埋めた正方形。正規化はモデル内）
出力: logits float32 [1,1,1024,1024]（0 より大きければ文字）
出力先: runtime/hisam/sam_ts_b_textseg.onnx（FP32）と sam_ts_b_textseg_fp16.onnx（FP16。入出力は FP32 のまま）"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ot.textseg import ONNX, SIZE, build_net  # noqa: E402

net = build_net()
dummy = torch.rand(1, 3, SIZE, SIZE) * 255
with torch.no_grad():
    torch.onnx.export(net, (dummy,), str(ONNX[32]), input_names=["image"], output_names=["logits"],
                      opset_version=17, dynamo=False)
print(ONNX[32], round(ONNX[32].stat().st_size / 2**20, 1), "MB")

# FP16（入出力は FP32 のまま）。onnxconverter-common の変換は Cast の型が合わず読み込めないので、onnxruntime 付属のものを使う。
import onnx  # noqa: E402
from onnxruntime.transformers.float16 import convert_float_to_float16  # noqa: E402

onnx.save(convert_float_to_float16(onnx.load(str(ONNX[32])), keep_io_types=True), str(ONNX[16]))
print(ONNX[16], round(ONNX[16].stat().st_size / 2**20, 1), "MB")