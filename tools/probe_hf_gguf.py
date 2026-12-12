"""GGUF を transformers で読み込んで（llama.cpp を使わずに）同じプロンプトを訳させる。
llama.cpp の出力と同じなら GGUF の中身が問題、違うなら llama.cpp 側の問題。"""
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ot.translate import LocalLLMTranslator, build_prompt  # noqa: E402

path = Path(sys.argv[1])
tok = AutoTokenizer.from_pretrained(str(path.parent), gguf_file=path.name)
model = AutoModelForCausalLM.from_pretrained(str(path.parent), gguf_file=path.name, dtype=torch.float32)
model.eval()
for before, src, after in [([], "Apply changes", []),
                           (["Settings", "Display"], "Adjust brightness and color for your built-in display.", ["Night light"]),
                           (["QUEST COMPLETE"], "Return to the village elder to claim your reward.", ["Press E to continue"])]:
    prompt = LocalLLMTranslator.TEMPLATE.format(p=build_prompt(before, src, after))
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=60, do_sample=False)
    print(repr(src), "->", repr(tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)))
