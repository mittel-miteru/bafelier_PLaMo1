"""GGUF の重みで、先生の訳に対する損失を測る。学習済みなら学習の終わりごろの値（約 0.37）に近いはず、
学習前の重みなら 1.8 前後になる。"""
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ot.translate import LocalLLMTranslator, build_prompt  # noqa: E402

path = Path(sys.argv[1])
tok = AutoTokenizer.from_pretrained(str(path.parent), gguf_file=path.name)
model = AutoModelForCausalLM.from_pretrained(str(path.parent), gguf_file=path.name, dtype=torch.float32).eval()
rows = [json.loads(l) for l in open(ROOT / "data/smoke/c30_pairs.jsonl", encoding="utf-8")][:12]
tot, n = 0.0, 0
for r in rows:
    en, ja = r["blocks"], r["ja"]
    for i in range(len(en)):
        p = LocalLLMTranslator.TEMPLATE.format(p=build_prompt([b[:200] for b in en[max(0, i - 2):i]], en[i],
                                                              [b[:200] for b in en[i + 1:i + 2]]))
        p_ids = tok(p, add_special_tokens=False)["input_ids"]
        t_ids = tok(ja[i] + "<|im_end|>", add_special_tokens=False)["input_ids"]
        ids = torch.tensor([p_ids + t_ids])
        labels = torch.tensor([[-100] * len(p_ids) + t_ids])
        with torch.no_grad():
            loss = model(input_ids=ids, labels=labels).loss.item()
        tot += loss * len(t_ids)
        n += len(t_ids)
print(f"mean loss over {n} target tokens: {tot / n:.3f}")
