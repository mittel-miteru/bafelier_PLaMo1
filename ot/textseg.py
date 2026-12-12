"""文字の画素を塗り分ける（文字 / 文字以外）。Hi-SAM の SAM-TS-B（TextSeg で学習、Apache-2.0）を使う。

動かし方（backend）は次のどれか。初回に全部を測って、その PC でいちばん速く、結果が CPU と同じものを選ぶ。
  cuda32 / cuda16   PyTorch の CUDA 版（NVIDIA の GPU）。16 は半精度（Tensor コアのある RTX で速い）
  dml32:N / dml16:N onnxruntime の DirectML、N 番の GPU（NVIDIA・AMD・Intel）
  cpu               onnxruntime の CPU（基準。遅い）
結果は cache/textseg_device.json に残す。

必要なもの（runtime/hisam/。tools/export_hisam_onnx.py が作る）:
  src/                       Hi-SAM のコード（cuda で使う）と pretrained_checkpoint/ の重み
  sam_ts_b_textseg.onnx      DirectML・CPU 用（FP32）
  sam_ts_b_textseg_fp16.onnx DirectML 用（FP16）"""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .server import ROOT

HISAM = ROOT / "runtime" / "hisam"
SRC = HISAM / "src"
ONNX = {32: HISAM / "sam_ts_b_textseg.onnx", 16: HISAM / "sam_ts_b_textseg_fp16.onnx"}
SIZE = 1024                                   # モデルの入力は 1024 四方で固定
DEVICE_CACHE = ROOT / "cache" / "textseg_device.json"
BENCH_IMAGE = ROOT / "testdata" / "rotated.png"     # 速さを測る画像（自作。公開するコードにも入っている）
AGREE = 0.97                                  # CPU の結果との一致（IoU）がこれ未満の動かし方は使わない


@contextlib.contextmanager
def _in_src():
    """Hi-SAM は重みを pretrained_checkpoint/ から相対パスで読むので、その間だけ作業フォルダを移す。"""
    old = os.getcwd()
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    os.chdir(SRC)
    try:
        yield
    finally:
        os.chdir(old)


def _chunked_attention(ie):
    """SAM の画像エンコーダの「画像全体を見る注意」（64×64＝4096 マスどうし）を、問い合わせ側 16 行ずつに分けて計算する。
    一度に計算すると注意の表だけで 12 頭 × 4096 × 4096 × 4 バイト ＝ 約 800MB 使い、Hi-SAM 全体で GPU メモリを
    約 3.1GB 占める。4GB の GPU では OCR・翻訳・補完と取り合って全部が何十倍も遅くなった（2026-12-12）。
    分けても結果は同じ（softmax は問い合わせごとに独立）。"""
    import torch

    def forward(self, x):
        B, H, W, _ = x.shape
        if H * W <= CHUNK_ROWS * W or not self.use_rel_pos:
            return self._orig_forward(x)
        qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, B * self.num_heads, H * W, -1).unbind(0)
        Rh = ie.get_rel_pos(H, H, self.rel_pos_h)
        Rw = ie.get_rel_pos(W, W, self.rel_pos_w)
        BH, _, C = q.shape
        r_q = q.reshape(BH, H, W, C)
        kt = k.transpose(-2, -1)
        out = torch.empty_like(q)
        for h0 in range(0, H, CHUNK_ROWS):
            h1 = min(H, h0 + CHUNK_ROWS)
            n = (h1 - h0) * W
            a = (q[:, h0 * W:h1 * W] * self.scale) @ kt
            rel_h = torch.einsum("bhwc,hkc->bhwk", r_q[:, h0:h1], Rh[h0:h1])
            rel_w = torch.einsum("bhwc,wkc->bhwk", r_q[:, h0:h1], Rw)
            a = (a.view(BH, h1 - h0, W, H, W) + rel_h[:, :, :, :, None] + rel_w[:, :, :, None, :]).view(BH, n, H * W)
            out[:, h0 * W:h1 * W] = a.softmax(dim=-1) @ v
            del a
        x = out.view(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
        return self.proj(x)

    if not hasattr(ie.Attention, "_orig_forward"):
        ie.Attention._orig_forward = ie.Attention.forward
        ie.Attention.forward = forward


CHUNK_ROWS = 16


def build_net(chunked: bool = False):
    """PyTorch の Hi-SAM（SAM-TS-B）を作り、画像 [1,3,1024,1024]（RGB 0–255）→ logits [1,1,1024,1024] の形に包む。
    chunked: 画像全体を見る注意を分けて計算する（GPU メモリを減らす。CUDA で動かすとき用。ONNX の書き出しでは使わない）。"""
    from argparse import Namespace

    import torch
    import torch.utils.checkpoint as cp
    cp.checkpoint = lambda fn, *a, **k: fn(*a)  # 学習用の勾配の節約。推論では要らない（ONNX にも書き出せない）
    torch.backends.mha.set_fastpath_enabled(False)  # 高速経路の演算は ONNX にない（CUDA でも速さは変わらない）
    with _in_src(), contextlib.redirect_stdout(open(os.devnull, "w")):
        from hi_sam.modeling.build import model_registry
        if chunked:
            from hi_sam.modeling import image_encoder
            _chunked_attention(image_encoder)
        args = Namespace(checkpoint="pretrained_checkpoint/sam_tss_b_textseg.pth", model_type="vit_b",
                         hier_det=False, attn_layers=1, prompt_len=12)
        model = model_registry["vit_b"](args).eval()

    class Net(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, image):
            m = self.m
            x = (image - m.pixel_mean) / m.pixel_std
            emb = m.image_encoder(x)
            sparse = m.modal_aligner(emb)
            _, hr, _, _ = m.mask_decoder(image_embeddings=emb, image_pe=m.prompt_encoder.get_dense_pe(),
                                         sparse_prompt_embeddings=sparse, multimask_output=False)
            return torch.nn.functional.interpolate(hr.float(), (SIZE, SIZE), mode="bilinear", align_corners=False)

    return Net(model).eval()


def available() -> bool:
    return ONNX[32].exists()


class TextSeg:
    def __init__(self, backend: str = "cpu"):
        self.backend = backend
        self._run = None
        self._load(backend)

    def _load(self, backend: str) -> None:
        self.backend = backend
        if backend.startswith("cuda"):
            import torch
            net = build_net(chunked=True).cuda()
            half = backend == "cuda16"
            dev = torch.device("cuda")

            def run(x: np.ndarray) -> np.ndarray:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=half):
                    return net(torch.from_numpy(x).to(dev))[0, 0].float().cpu().numpy()
        else:
            import onnxruntime as ort
            if backend == "cpu":
                path, prov = ONNX[32], ["CPUExecutionProvider"]
            else:
                kind, gpu = backend.split(":")
                path = ONNX[16 if kind == "dml16" else 32]
                prov = [("DmlExecutionProvider", {"device_id": int(gpu)}), "CPUExecutionProvider"]
            so = ort.SessionOptions()
            so.log_severity_level = 3
            sess = ort.InferenceSession(str(path), so, providers=prov)
            if backend != "cpu" and sess.get_providers()[0] != "DmlExecutionProvider":
                raise RuntimeError(f"DirectML の {backend} が使えない")   # ない装置番号だと黙って CPU に落ちる

            def run(x: np.ndarray) -> np.ndarray:
                return sess.run(None, {"image": x})[0][0, 0]
        self._run = run

    def logits(self, img: np.ndarray) -> np.ndarray:
        """img: RGB uint8（H×W×3）。長い辺を 1024 に合わせて推論し、元の大きさの logits（>0 が文字）を返す。"""
        h, w = img.shape[:2]
        if h == 0 or w == 0:
            return np.full((h, w), -1.0, np.float32)
        s = SIZE / max(h, w)
        nh, nw = max(1, round(h * s)), max(1, round(w * s))
        x = np.zeros((SIZE, SIZE, 3), np.float32)
        x[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        try:
            out = self._run(x)
        except Exception:
            if self.backend == "cpu":
                raise
            print(f"文字の塗り分け: {self.backend} が使えなくなったので CPU に切り替えます", flush=True)
            self._load("cpu")                  # GPU が使えなくなった（ドライバのリセット等）
            out = self._run(x)
        return cv2.resize(np.ascontiguousarray(out[:nh, :nw]), (w, h), interpolation=cv2.INTER_LINEAR)

    def mask(self, img: np.ndarray) -> np.ndarray:
        """文字の画素なら True。"""
        return self.logits(img) > 0


# --- 動かし方の自動選択 -------------------------------------------------------------------

MIN_VRAM = 3 << 30   # 推論に GPU メモリを約 2.8GB 使う。専用メモリがこれ未満の GPU（内蔵 GPU など）では測らない
                     # （内蔵 GPU で測ったら PC ごと落ちた。2026-12-11）


def dxgi_adapters() -> list[tuple[int, str, int]]:
    """DirectML の装置番号の順（DXGI の列挙順）に [(番号, 名前, 専用メモリのバイト数)]。ソフトウェアの装置は除く。"""
    import ctypes
    import ctypes.wintypes as w

    class LUID(ctypes.Structure):
        _fields_ = [("lo", w.DWORD), ("hi", w.LONG)]

    class DESC1(ctypes.Structure):
        _fields_ = [("Description", ctypes.c_wchar * 128), ("VendorId", w.UINT), ("DeviceId", w.UINT),
                    ("SubSysId", w.UINT), ("Revision", w.UINT), ("DedicatedVideoMemory", ctypes.c_size_t),
                    ("DedicatedSystemMemory", ctypes.c_size_t), ("SharedSystemMemory", ctypes.c_size_t),
                    ("AdapterLuid", LUID), ("Flags", w.UINT)]

    class GUID(ctypes.Structure):
        _fields_ = [("a", w.DWORD), ("b", w.WORD), ("c", w.WORD), ("d", ctypes.c_ubyte * 8)]

    def vtable(p):
        return ctypes.cast(ctypes.cast(p, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))

    iid = GUID(0x770aae78, 0xf26f, 0x4dba, (ctypes.c_ubyte * 8)(0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87))
    factory = ctypes.c_void_p()
    try:
        if ctypes.windll.dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0:
            return []
    except OSError:
        return []
    enum = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, w.UINT, ctypes.POINTER(ctypes.c_void_p))(vtable(factory)[12])
    out = []
    for i in range(16):
        a = ctypes.c_void_p()
        if enum(factory, i, ctypes.byref(a)) != 0:
            break
        d = DESC1()
        ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(DESC1))(vtable(a)[10])(a, ctypes.byref(d))
        ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtable(a)[2])(a)          # Release
        if not d.Flags & 2:                                                            # 2 = ソフトウェア
            out.append((i, d.Description, d.DedicatedVideoMemory))
    ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtable(factory)[2])(factory)
    return out


def candidates() -> list[str]:
    out = []
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= MIN_VRAM:
            out += ["cuda32", "cuda16"]
    except Exception:
        pass
    import onnxruntime as ort
    if "DmlExecutionProvider" in ort.get_available_providers():
        for gpu, _, vram in dxgi_adapters():
            if vram >= MIN_VRAM:
                out += [f"dml32:{gpu}", f"dml16:{gpu}"] if ONNX[16].exists() else [f"dml32:{gpu}"]
    return out


def _bench_image() -> np.ndarray:
    """速さを測る画像。testdata の画像が無ければ、写真風の背景に文字を描いた画像をその場で作る。"""
    from PIL import Image
    if BENCH_IMAGE.exists():
        return np.asarray(Image.open(BENCH_IMAGE).convert("RGB"))
    from PIL import ImageDraw, ImageFont
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:720, 0:1024].astype(np.float32)
    bg = np.stack([120 + 80 * np.sin(xx / 210), 90 + 60 * np.cos(yy / 170), 140 + 50 * np.sin((xx + yy) / 260)], 2)
    im = Image.fromarray(np.clip(bg + rng.normal(0, 12, bg.shape), 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 64)
    except Exception:
        f = ImageFont.load_default()
    for i, t in enumerate(["SUMMER SALE", "Grand Opening", "FREE SHIPPING", "Best Coffee"]):
        d.text((60, 80 + i * 150), t, font=f, fill=(255, 255, 255), stroke_width=3, stroke_fill=(20, 20, 20))
    return np.asarray(im)


def _bench_here(backend: str) -> dict:
    """1 回目（準備）を除いた 2 回の速いほうの秒数と、マスクを保存した場所を返す。"""
    from PIL import Image
    img = _bench_image()
    t = time.perf_counter()
    ts = TextSeg(backend)
    ts.mask(img)
    load = time.perf_counter() - t
    times = []
    for _ in range(1 if backend == "cpu" else 2):
        t = time.perf_counter()
        m = ts.mask(img)
        times.append(time.perf_counter() - t)
    if ts.backend != backend:                  # 途中で CPU に落ちた
        raise RuntimeError("fell back to cpu")
    path = DEVICE_CACHE.parent / f"textseg_bench_{backend.replace(':', '_')}.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, m)
    return {"seconds": min(times), "load": load, "mask": str(path)}


def _bench(backend: str, timeout: float) -> dict | None:
    """別のプロセスで測る（遅すぎる装置・壊れた装置で固まらないように、時間を切る）。"""
    try:
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", "ot.textseg", "--bench", backend], cwd=ROOT,
                           capture_output=True, text=True, encoding="utf-8", timeout=timeout,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        return json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else None
    except (subprocess.TimeoutExpired, ValueError, IndexError):
        return None


def _key() -> str:
    import onnxruntime as ort
    from .server import list_gpus
    try:
        import torch
        tv = [torch.__version__, torch.cuda.is_available()]
    except Exception:
        tv = None
    return json.dumps([[g[0], g[1]] for g in list_gpus()] + [ort.__version__, tv]
                      + [p.stat().st_size if p.exists() else 0 for p in ONNX.values()])


def pick_backend(mode: str = "auto") -> str:
    """mode: auto（測って選ぶ）/ cpu / 動かし方の名前そのもの（cuda16 など）。"""
    if mode not in ("auto", "gpu"):
        return mode
    DEVICE_CACHE.parent.mkdir(parents=True, exist_ok=True)   # 初めての環境では cache/ がまだ無い
    key = _key()
    try:
        saved = json.loads(DEVICE_CACHE.read_text(encoding="utf-8"))
        if saved.get("key") == key:
            return saved["backend"]
    except (OSError, ValueError, KeyError):
        pass
    print("文字の塗り分けの装置を測っています（初回だけ、数分かかります）…", flush=True)
    ref = _bench("cpu", 300)
    results: dict = {"cpu": ref and round(ref["seconds"], 3)}
    best, best_t = "cpu", ref["seconds"] if ref else float("inf")
    ref_mask = np.load(ref["mask"]) if ref else None
    for b in candidates():
        r = _bench(b, 120)
        if r is None:
            results[b] = None
            continue
        m = np.load(r["mask"])
        iou = 1.0 if ref_mask is None else (m & ref_mask).sum() / max(1, (m | ref_mask).sum())
        results[b] = {"seconds": round(r["seconds"], 3), "load": round(r["load"], 1), "agree": round(float(iou), 4)}
        if iou >= AGREE and r["seconds"] < best_t:
            best, best_t = b, r["seconds"]
    for p in DEVICE_CACHE.parent.glob("textseg_bench_*.npy"):
        p.unlink(missing_ok=True)
    DEVICE_CACHE.write_text(json.dumps({"key": key, "backend": best, "results": results}, ensure_ascii=False,
                                       indent=1), encoding="utf-8")
    return best


_shared: TextSeg | None = None


def shared(mode: str = "auto") -> TextSeg:
    global _shared
    if _shared is None:
        _shared = TextSeg(pick_backend(mode))
    return _shared


def label() -> str:
    if _shared is None:
        return "-"
    b = _shared.backend
    if b.startswith("cuda"):
        return f"GPU（CUDA、{'半精度' if b == 'cuda16' else '単精度'}）"
    if b.startswith("dml"):
        kind, gpu = b.split(":")
        return f"GPU（DirectML {gpu} 番、{'半精度' if kind == 'dml16' else '単精度'}）"
    return "CPU"


if __name__ == "__main__" and sys.argv[1:2] == ["--bench"]:
    print(json.dumps(_bench_here(sys.argv[2]), ensure_ascii=False))
