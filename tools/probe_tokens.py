"""llama-server がプロンプトをどうトークンに分けているかを見る（特殊トークンが 1 個ずつになっているか）。"""
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ot.translate import LocalLLMTranslator, build_prompt  # noqa: E402

p = subprocess.Popen([str(ROOT / "runtime/llama.cpp/llama-server.exe"), "-m", sys.argv[1], "--port", "8094", "-t", "4"],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(120):
        try:
            if requests.get("http://127.0.0.1:8094/health", timeout=1).status_code == 200:
                break
        except requests.RequestException:
            pass
        time.sleep(0.5)
    prompt = LocalLLMTranslator.TEMPLATE.format(p=build_prompt(["Settings"], "Apply changes", ["Cancel"]))
    toks = requests.post("http://127.0.0.1:8094/tokenize", json={"content": prompt, "with_pieces": True}).json()["tokens"]
    print(len(toks))
    print([(t["id"], t["piece"]) for t in toks])
    props = requests.get("http://127.0.0.1:8094/props").json()
    print("chat_template head:", props.get("chat_template", "")[:200].replace("\n", "\\n"))
finally:
    p.kill()
