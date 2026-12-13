"""PP-OCR の認識モデルの最後に「一番確率の高い文字」と「その確率」を求める処理を足したモデルを作る。
GPU から取り出すのが 18,710 文字分の確率から 2 つの値だけになり、速くなる（読み取り結果は同じ）。
python tools/make_argmax_model.py  → runtime/ocr/rec_medium/inference_argmax.onnx"""
import sys
from pathlib import Path

import onnx
from onnx import TensorProto, helper

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ot.server import ROOT  # noqa: E402  exe にまとめたときも runtime/ は exe の隣

d = ROOT / "runtime" / "ocr" / (sys.argv[1] if len(sys.argv) > 1 else "rec_medium")
m = onnx.load(str(d / "inference.onnx"))
out = m.graph.output[0].name
assert m.opset_import[0].version < 18, "ReduceMax の書き方が opset 18 から変わる"
m.graph.node.extend([helper.make_node("ArgMax", [out], ["ids"], axis=2, keepdims=0),
                     helper.make_node("ReduceMax", [out], ["conf"], axes=[2], keepdims=0)])
del m.graph.output[:]
m.graph.output.extend([helper.make_tensor_value_info("ids", TensorProto.INT64, ["batch", "steps"]),
                       helper.make_tensor_value_info("conf", TensorProto.FLOAT, ["batch", "steps"])])
onnx.checker.check_model(m)
onnx.save(m, str(d / "inference_argmax.onnx"))
print("saved", d / "inference_argmax.onnx")
