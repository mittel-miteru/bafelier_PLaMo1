"""GPU サーバーの設定違いで、1 件あたりの翻訳時間を比べる。"""
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ot.server import GPU_DIR, SERVER, default_model  # noqa: E402
from ot.translate import LocalLLMTranslator, build_prompt  # noqa: E402

TEXTS = ["Subscribe to get notified when new videos are released.", "Settings", "2 months ago",
         "War Thunder's new update adds the Arjun Mk1 main battle tank.", "Sign in to like videos, comment, and subscribe.",
         "Use warmer colors to help block blue light.", "Return to the village elder to claim your reward.",
         "Show more", "This video is unavailable in your country.", "Up next"] * 2
m = str(default_model())
base = ["-m", m, "--port", "8096", "-np", "2", "-c", "2048", "--no-webui", "--log-disable", "-t", "6"]
VARIANTS = {
    "cpu (now)": [str(SERVER), *base, "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-b", "512", "-ub", "128"],
    "gpu (now)": [str(GPU_DIR / "llama-server.exe"), *base, "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-b", "512",
                  "-ub", "128", "-dev", "Vulkan0", "-ngl", "99"],
    "gpu f16 kv": [str(GPU_DIR / "llama-server.exe"), *base, "-dev", "Vulkan0", "-ngl", "99"],
    "gpu fa f16": [str(GPU_DIR / "llama-server.exe"), *base, "-fa", "on", "-dev", "Vulkan0", "-ngl", "99"],
}
for name in sys.argv[1:] or VARIANTS:
    p = subprocess.Popen(VARIANTS[name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                if requests.get("http://127.0.0.1:8096/health", timeout=1).status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(0.3)
        tr = LocalLLMTranslator("http://127.0.0.1:8096")
        prompts = [build_prompt([], s, []) for s in TEXTS]
        tr._one(prompts[0], TEXTS[0])                       # 準備運転
        t = time.perf_counter()
        for pr, s in zip(prompts, TEXTS):
            tr._one(pr, s)
        seq = (time.perf_counter() - t) / len(TEXTS)
        t = time.perf_counter()
        with ThreadPoolExecutor(2) as ex:
            list(ex.map(lambda a: tr._one(*a), zip(prompts, TEXTS)))
        par = (time.perf_counter() - t) / len(TEXTS)
        print(f"{name:12s} 1件ずつ {seq:.3f}s/件  2並列 {par:.3f}s/件", flush=True)
    finally:
        p.kill()
        p.wait()
