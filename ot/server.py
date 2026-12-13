"""翻訳サーバー（llama.cpp の llama-server）を裏で起動・停止する。"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import psutil
import requests

# exe にまとめたときは exe の隣、開発中はリポジトリ直下に runtime/ がある
ROOT = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent.parent
SERVER = ROOT / "runtime" / "llama.cpp" / "llama-server.exe"               # CPU 版
GPU_DIR = ROOT / "runtime" / "llama.cpp-vulkan"                             # GPU 版（Vulkan。NVIDIA/AMD/Intel 共通）
DEVICE_CACHE = ROOT / "cache" / "device.json"
GPU_PARALLEL = 8     # 2026-12-12 測定（GTX 1650、47 ブロック）: 4 件同時 1.9 秒 → 8 件 1.3〜1.5 秒。12 件はほぼ同じ
MODELS = ROOT / "runtime" / "models"
CREATE_NO_WINDOW = 0x08000000
# exe にまとめたときに一緒に入れる読み取り専用のもの（testdata の測定用画像・licenses・tools）の置き場所
RES = Path(getattr(sys, "_MEIPASS", ROOT))


def child_cmd(target: str, *args: str) -> list[str]:
    """別のプロセスで ot のモジュール（ot.ppocr など）か tools/ のスクリプト（tools/xxx.py）を動かすコマンド。
    exe にまとめたときは python が無いので、exe 自身に --child で頼む（launcher.py）。"""
    if getattr(sys, "frozen", False):
        return [sys.executable, "--child", target, *args]
    if target.endswith(".py"):
        return [sys.executable, "-W", "ignore", str(ROOT / target), *args]
    return [sys.executable, "-W", "ignore", "-m", target, *args]


def default_model() -> Path:
    """runtime/models にある 4bit モデル。PLaMo 3 Translate があればそれ、なければ自前の sft の一番新しい版。"""
    plamo = sorted(MODELS.glob("plamo-*-Q4_K_M.gguf"))
    if plamo:
        return plamo[-1]
    cands = sorted(MODELS.glob("sft*-Q4_K_M.gguf"))
    if not cands:
        raise FileNotFoundError(f"モデルがありません: {MODELS}")
    return cands[-1]


def default_threads() -> int:
    # 物理コア数くらい。論理コアを全部使うと他のアプリが重くなる
    return max(2, min(6, (os.cpu_count() or 4) // 2))


_job = None


def _tie_to_this_process(proc: subprocess.Popen) -> None:
    """アプリが落ちても（強制終了されても）翻訳サーバーが残らないよう、Windows のジョブにまとめる。
    ジョブのハンドルを持っているこのプロセスが終わると、中のプロセスも OS が止める。"""
    global _job
    import ctypes
    import ctypes.wintypes as wt

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in ("r", "w", "o", "rb", "wb", "ob")]

    class BASIC(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wt.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wt.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wt.DWORD), ("SchedulingClass", wt.DWORD)]

    class EXTENDED(ctypes.Structure):
        _fields_ = [("Basic", BASIC), ("Io", IO_COUNTERS), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wt.HANDLE
    k32.OpenProcess.restype = wt.HANDLE
    try:
        if _job is None:
            _job = k32.CreateJobObjectW(None, None)
            info = EXTENDED()
            info.Basic.LimitFlags = 0x2000                     # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            k32.SetInformationJobObject(wt.HANDLE(_job), 9, ctypes.byref(info), ctypes.sizeof(info))
        h = k32.OpenProcess(0x0101, False, proc.pid)          # PROCESS_SET_QUOTA | PROCESS_TERMINATE
        k32.AssignProcessToJobObject(wt.HANDLE(_job), wt.HANDLE(h))
        k32.CloseHandle(wt.HANDLE(h))
    except Exception as e:                                     # うまくいかなくても動作には影響しない
        print("ジョブ設定に失敗:", e, file=sys.stderr)


def list_gpus() -> list[tuple[str, str, int]]:
    """GPU 版が使える GPU の一覧 [(名前 VulkanN, 製品名, 空きメモリ MiB)]。GPU 版がない・GPU がないときは空。"""
    exe = GPU_DIR / "llama-server.exe"
    if not exe.exists():
        return []
    try:
        out = subprocess.run([str(exe), "--list-devices"], capture_output=True, text=True, timeout=30,
                             creationflags=CREATE_NO_WINDOW).stdout
    except Exception:
        return []
    return [(m[1], m[2].strip(), int(m[4])) for m in re.finditer(r"^\s*(\w+): (.+?) \((\d+) MiB, (\d+) MiB free\)", out, re.M)]


def _bench(exe_dir: Path, model: Path, extra: list[str]) -> float:
    """短い翻訳 1 件ぶん（読み込み 64 トークン＋書き出し 16 トークン）にかかる秒数。失敗したら無限大。"""
    try:
        out = subprocess.run([str(exe_dir / "llama-bench.exe"), "-m", str(model), "-p", "64", "-n", "16", "-r", "1",
                              "-o", "csv", *extra], capture_output=True, text=True, timeout=120,
                             creationflags=CREATE_NO_WINDOW).stdout
        import csv
        rows = list(csv.DictReader(out.strip().splitlines()))
        sec = sum((int(d["n_prompt"]) or int(d["n_gen"])) / float(d["avg_ts"]) for d in rows)
        return sec if len(rows) >= 2 else float("inf")
    except Exception:
        return float("inf")


def pick_device(model: Path, threads: int, gpu_only: bool = False) -> str | None:
    """CPU と各 GPU で実際に速さを測り、一番速いものを選ぶ（GPU の名前、CPU なら None）。
    結果は cache/device.json に残し、GPU の顔ぶれとモデルが同じなら測り直さない。
    内蔵 GPU は CPU より遅いことが多いので、測って負けたら使わない。"""
    gpus = [g for g in list_gpus() if g[2] >= 1024]
    if not gpus:
        return None
    key = json.dumps([[g[0], g[1]] for g in gpus] + [model.name, threads])
    try:
        saved = json.loads(DEVICE_CACHE.read_text(encoding="utf-8"))
        if saved.get("key") == key:
            return _best(saved["seconds"], gpu_only)
    except Exception:
        pass
    print("翻訳に使う装置（CPU・GPU）の速さを測っています（初回だけ）…", flush=True)
    times = {None: _bench(SERVER.parent, model, ["-t", str(threads)])}
    for name, _, _ in gpus:
        times[name] = _bench(GPU_DIR, model, ["-dev", name, "-ngl", "99"])
    try:
        DEVICE_CACHE.parent.mkdir(parents=True, exist_ok=True)
        DEVICE_CACHE.write_text(json.dumps({"key": key, "seconds": {str(k): v for k, v in times.items()}},
                                           ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
    return _best({str(k): v for k, v in times.items()}, gpu_only)


def _best(seconds: dict[str, float], gpu_only: bool) -> str | None:
    """測った秒数から選ぶ。キー "None" は CPU。gpu_only なら GPU の中で一番速いもの（どれも動かなければ CPU）。"""
    cands = {k: v for k, v in seconds.items() if v != float("inf") and not (gpu_only and k == "None")}
    if not cands:
        return None
    best = min(cands, key=lambda k: cands[k])
    return None if best == "None" else best


def model_kind(path: Path) -> str:
    """"plamo"（PLaMo 3 Translate）か "qwen"（自前で鍛えた Qwen3 の sft）。"""
    return "plamo" if "plamo" in Path(path).name.lower() else "qwen"


class LlamaServer:
    """device: "auto"（測って速い方。GPU がなければ CPU）、"cpu"（常に CPU）、"gpu"（GPU があれば GPU）。
    GPU で起動できなかったときは、自動で CPU に切り替える。"""

    def __init__(self, model: Path | None = None, port: int = 8090, threads: int | None = None, parallel: int = 2,
                 ctx_per_slot: int = 1024, low_memory: bool | None = None, device: str = "auto"):
        self.model = Path(model) if model else default_model()
        self.kind = model_kind(self.model)
        self.port = port
        self.url = f"http://127.0.0.1:{port}"
        self.threads = threads or default_threads()
        self.requested = device
        self.cpu_parallel = parallel
        self.parallel = parallel             # 実際の同時翻訳数（GPU なら増やす）。翻訳クラスの parallel と合わせる
        self.ctx_per_slot = ctx_per_slot
        if low_memory is None:
            low_memory = psutil.virtual_memory().total <= 6 * 2**30
        self.low_memory = low_memory
        self.device: str | None = None       # 実際に使っている GPU（CPU なら None）
        self.proc: subprocess.Popen | None = None

    def _common(self, parallel: int) -> list[str]:
        # 文脈の記憶（KV キャッシュ）は 8bit に縮めて省メモリ。-fa on が必要
        c = ["-m", str(self.model), "--port", str(self.port), "-t", str(self.threads),
             "-np", str(parallel), "-c", str(self.ctx_per_slot * parallel), "-fa", "on", "-ctk", "q8_0",
             "-ctv", "q8_0", "-b", "512", "-ub", "128", "--no-webui", "--log-disable"]
        if self.kind == "plamo":
            # PLaMo は GGUF に入っている会話テンプレートで訳文の形式（PFML）を組み立てる
            c += ["--jinja", "--no-prefill-assistant"]
        return c

    def _cmd(self, gpu: str | None) -> list[str]:
        if gpu:
            # GPU は同時に流しても 1 件ずつの遅れがほとんど増えないので、同時翻訳数を増やす
            self.parallel = max(self.cpu_parallel, GPU_PARALLEL)
            return [str(GPU_DIR / "llama-server.exe"), *self._common(self.parallel), "-dev", gpu, "-ngl", "99"]
        self.parallel = self.cpu_parallel
        cmd = [str(SERVER), *self._common(self.parallel)]
        if self.low_memory:
            # 重みを CPU 向けに並べ替えたコピーを作らない（約 200MB 減、訳は 2 割ほど遅くなる）
            cmd.append("--no-repack")
        return cmd

    @property
    def device_label(self) -> str:
        if self.device is None:
            return "CPU"
        names = {g[0]: g[1] for g in list_gpus()}
        return f"GPU（{names.get(self.device, self.device)}）"

    def start(self, timeout: float = 60) -> "LlamaServer":
        gpu = None
        if self.requested in ("auto", "gpu"):
            gpu = pick_device(self.model, self.threads, gpu_only=self.requested == "gpu")
        if gpu:
            try:
                return self._start(gpu, timeout)
            except Exception as e:
                print(f"GPU（{gpu}）で起動できなかったので CPU で動かします:", e, file=sys.stderr)
        return self._start(None, timeout)

    def _start(self, gpu: str | None, timeout: float) -> "LlamaServer":
        self.cmd = self._cmd(gpu)
        self.device = gpu
        self.proc = subprocess.Popen(self.cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                     creationflags=CREATE_NO_WINDOW)
        _tie_to_this_process(self.proc)
        t = time.time()
        while time.time() - t < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server が終了しました（コード {self.proc.returncode}）: {' '.join(self.cmd)}")
            try:
                if requests.get(self.url + "/health", timeout=1).status_code == 200:
                    if gpu:
                        self._smoke_test()
                    return self
            except requests.RequestException:
                pass
            time.sleep(0.3)
        self.stop()
        raise RuntimeError("llama-server が起動しません")

    def _smoke_test(self):
        """GPU では、起動しても計算が壊れている（ドライバの不具合など）ことがあるので 1 回訳して確かめる。
        あわせて、長さの違う文を何件か流して GPU の準備（シェーダーの用意）を先に済ませておく。"""
        from concurrent.futures import ThreadPoolExecutor

        from .translate import make_translator
        tr = make_translator(self.url, self.kind)
        try:
            out = tr.translate(["Open settings"], [])[0]
            if not re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", out):
                raise RuntimeError(f"GPU の訳がおかしい: {out!r}")
            words = ("Sign in to like videos, comment, and subscribe to channels you enjoy watching every "
                     "single day of the week with friends").split()
            screens = [[" ".join(words[:n]) + f" {k}" for n in (1, 4, 9, 20)] for k in range(3)]
            with ThreadPoolExecutor(2) as ex:
                list(ex.map(lambda t: make_translator(self.url, self.kind).translate(t, t), screens))
        except Exception:
            self.stop()
            raise

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(5)

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.stop()
