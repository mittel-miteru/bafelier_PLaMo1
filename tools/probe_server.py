"""llama-server に学習時と同じ書式のプロンプトを 1 つ送り、生の出力を見る。"""
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ot.translate import LocalLLMTranslator, build_prompt  # noqa: E402

model = Path(sys.argv[1])
p = subprocess.Popen([str(ROOT / "runtime/llama.cpp/llama-server.exe"), "-m", str(model), "--port", "8093", "-t", "4",
                      "-c", "2048"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(120):
        try:
            if requests.get("http://127.0.0.1:8093/health", timeout=1).status_code == 200:
                break
        except requests.RequestException:
            time.sleep(0.5)
    for before, src, after in [([], "Apply changes", []),
                               (["Settings", "Display"], "Adjust brightness and color for your built-in display.", ["Night light"]),
                               (["QUEST COMPLETE"], "Return to the village elder to claim your reward.", ["Press E to continue"])]:
        prompt = LocalLLMTranslator.TEMPLATE.format(p=build_prompt(before, src, after))
        t = time.perf_counter()
        r = requests.post("http://127.0.0.1:8093/completion", json={
            "prompt": prompt, "temperature": 0, "n_predict": 128, "stop": ["<|im_end|>"]}).json()
        if "content" not in r:
            print(r)
            break
        print(repr(src), "->", repr(r["content"]), f"{time.perf_counter() - t:.2f}s",
              "tokens:", r.get("tokens_evaluated"), r.get("tokens_predicted"))
finally:
    p.kill()
