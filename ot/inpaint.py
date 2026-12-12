"""消した文字の跡を、学習済みの補完モデルで背景らしく埋める。

- MI-GAN（Picsart AI Research、MIT ライセンス、28MB）: 速い。runtime/inpaint/migan_pipeline_v2.onnx
- LaMa（Samsung Research、Apache-2.0、208MB）: 大きな穴に強い。runtime/inpaint/lama_fp32.onnx（入力 512×512 固定）
- telea: OpenCV の Telea 法（モデルなし。比べる用）

穴の近くだけを切り出して埋め、穴の画素だけを元の画像に戻す（画面全体をモデルに通さない）。
"""
from __future__ import annotations

import cv2
import numpy as np
import onnxruntime as ort

from .server import ROOT

DIR = ROOT / "runtime" / "inpaint"
FILES = {"migan": "migan_pipeline_v2.onnx", "lama": "lama_fp32.onnx"}


def _lama_cuda():
    """LaMa の ONNX を PyTorch に変換し、TorchScript に固めて CUDA で動かす（1 枚 約 0.33 秒、GTX 1650）。
    変換しただけだと細かい処理を 1 つずつ Python から呼ぶ待ちで 3 倍遅い。固める処理は 2 分ほどかかるので、
    結果を cache/ に残して 2 回目からはすぐ読む（PyTorch の版が変わったら作り直す）。"""
    import torch
    if not torch.cuda.is_available():
        return None
    cache = ROOT / "cache" / f"lama_ts_{torch.__version__.replace('+', '_')}.pt"
    if cache.exists():
        return torch.jit.load(str(cache), map_location="cuda").eval()
    import warnings

    import onnx
    from onnx2torch import convert
    m = convert(onnx.load(str(DIR / FILES["lama"]))).eval().cuda()
    x = torch.rand(1, 3, 512, 512, device="cuda")
    k = (torch.rand(1, 1, 512, 512, device="cuda") > 0.8).float()
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ts = torch.jit.freeze(torch.jit.trace(m, (x, k), check_trace=False).eval())
    cache.parent.mkdir(exist_ok=True)
    ts.save(str(cache))
    return ts


class Inpainter:
    def __init__(self, kind: str = "migan", gpu: int | None = 0):
        self.kind = kind
        self.sess = None
        if kind == "telea":
            return
        self._open(gpu)

    def _open(self, gpu):
        self.torch = None
        if self.kind == "lama":
            # LaMa は DirectML だとフーリエ変換部分で失敗し、落ちることもある。CUDA の PyTorch があればそちらで
            gpu = None
            try:
                self.torch = _lama_cuda()
            except Exception as e:
                print("LaMa: CUDA で使えないので CPU で動かします:", type(e).__name__, e)
                self.torch = None
            if self.torch is not None:
                self.gpu = None
                return                # CPU 版（ONNX）は読み込まない。読み込みだけで 20 秒以上かかる
        prov: list = ["CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.log_severity_level = 3
        if gpu is not None and "DmlExecutionProvider" in ort.get_available_providers():
            so.enable_mem_pattern = False
            prov = [("DmlExecutionProvider", {"device_id": gpu}), "CPUExecutionProvider"]
        self.gpu = gpu
        self.sess = ort.InferenceSession(str(DIR / FILES[self.kind]), so, providers=prov)

    def _run(self, img: np.ndarray, hole: np.ndarray) -> np.ndarray:
        try:
            return self._run1(img, hole)
        except Exception:
            if self.gpu is None:
                raise
            self._open(None)          # LaMa のフーリエ変換部分は DirectML で動かないことがある → CPU で
            return self._run1(img, hole)

    # 1 枚の切り出し（RGB uint8）と穴（bool）→ 埋めた切り出し
    def _run1(self, img: np.ndarray, hole: np.ndarray) -> np.ndarray:
        if self.kind == "migan":
            # 穴は 0、残す所は 255
            m = np.where(hole, 0, 255).astype(np.uint8)
            out = self.sess.run(None, {"image": img.transpose(2, 0, 1)[None], "mask": m[None, None]})[0]
            return out[0].transpose(1, 2, 0)
        h, w = img.shape[:2]
        x = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA if max(h, w) > 512 else cv2.INTER_CUBIC)
        m = cv2.resize(hole.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST)
        m = cv2.dilate(m, np.ones((3, 3), np.uint8))
        xi = (x.astype(np.float32) / 255).transpose(2, 0, 1)[None]
        mi = m.astype(np.float32)[None, None]
        if self.torch is not None:
            import torch
            # TorchScript の実行時最適化は、最初の 2 回に 1 分ほどかかるうえ速くならないので切る
            with torch.no_grad(), torch.jit.optimized_execution(False):
                out = self.torch(torch.from_numpy(xi).cuda(), torch.from_numpy(mi).cuda())[0].permute(1, 2, 0).cpu().numpy()
        else:
            out = self.sess.run(None, {"image": xi, "mask": mi})[0][0].transpose(1, 2, 0)
        if out.max() <= 1.5:
            out = out * 255
        return cv2.resize(np.clip(out, 0, 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)

    def fill(self, img: np.ndarray, hole: np.ndarray) -> np.ndarray:
        """img: RGB uint8 画像全体、hole: 埋める所（bool）。"""
        if not hole.any():
            return img.copy()
        if self.kind == "telea":
            return cv2.inpaint(img, hole.astype(np.uint8), 5, cv2.INPAINT_TELEA)
        H, W = img.shape[:2]
        out = img.copy()
        # 近い穴はまとめて 1 枚で埋める。まわりに穴と同じくらいの幅の手がかり（背景）を付けて切り出す
        n, lab, st, _ = cv2.connectedComponentsWithStats(hole.astype(np.uint8), connectivity=8)
        boxes = []
        for i in range(1, n):
            x, y, w, h, _ = st[i]
            c = max(32, int(max(w, h) * 0.6))
            boxes.append([max(0, x - c), max(0, y - c), min(W, x + w + c), min(H, y + h + c)])
        merged = True
        while merged:
            merged = False
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    a, b = boxes[i], boxes[j]
                    if min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1]):
                        boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                        del boxes[j]
                        merged = True
                        break
                if merged:
                    break
        for x0, y0, x1, y1 in boxes:
            sub_h = hole[y0:y1, x0:x1]
            if sub_h.size == 0 or not sub_h.any():
                continue
            filled = self._run(np.ascontiguousarray(out[y0:y1, x0:x1]), sub_h)
            out[y0:y1, x0:x1][sub_h] = filled[sub_h]
        return out
