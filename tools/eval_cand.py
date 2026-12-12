"""翻訳モデル候補（PLaMo 3 Translate 0.8B / CAT-Translate 0.8B / LFM2-350M-ENJP-MT / FuguMT）を、
sft2 と同じ評価データ（data/smoke/c30_pairs.jsonl、学習に使っていない画面 30 枚・330 ブロック）で訳させ、
先生モデルの訳との chrF・1 件あたりの時間を測る。訳は out/cand_<名前>.jsonl に残す。

各モデルは開発元の推奨どおりの使い方で動かす:
- PLaMo: llama-server --jinja のチャット API。target_lang=ja、前後のブロックを参考文脈として渡す（PLaMo の機能）
- LFM2: システムプロンプト "Translate to Japanese."
- CAT: ユーザー文 "Translate the following English text into Japanese.\n\n{原文}"
- FuguMT: transformers の Marian（CPU）
CPU 4 スレッド・同時 2 件（sft2 の計測と同じ条件）。使い方: python tools/eval_cand.py [plamo cat lfm2 fugumt sft2]
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import sacrebleu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ot.server import SERVER  # noqa: E402
from ot.translate import LocalLLMTranslator, worth_translating  # noqa: E402

CAND = ROOT / "runtime" / "cand"
URL = "http://127.0.0.1:8093"
THREADS, PARALLEL = 4, 2


def context(texts, i):
    return texts[max(0, i - 2):i], texts[i + 1:i + 2]


def chat_job(name):
    def plamo(texts, i):
        b, a = context(texts, i)
        ctx = "\n".join(b + a)
        msgs = [{"role": "user", "content": texts[i]}]
        if ctx.strip():
            msgs.insert(0, {"role": "system", "content": "[plamo-translate]\ntarget_lang=ja\n---\n" + ctx})
        return {"messages": msgs, "chat_template_kwargs": {"target_lang": "ja"}}

    def lfm2(texts, i):
        return {"messages": [{"role": "system", "content": "Translate to Japanese."},
                             {"role": "user", "content": texts[i]}]}

    def cat(texts, i):
        return {"messages": [{"role": "user", "content":
                              f"Translate the following English text into Japanese.\n\n{texts[i]}"}]}
    return {"plamo": plamo, "lfm2": lfm2, "cat": cat}[name]


MODELS = {"plamo": CAND / "plamo" / "plamo-3-translate-0.8b-Q4_K_M.gguf",
          "lfm2": CAND / "lfm2" / "LFM2-350M-ENJP-MT-Q4_K_M.gguf",
          "cat": CAND / "cat" / "CAT-Translate-0.8b-Q8_0.gguf"}   # Q4 は訳さず英語を返すことが多い（量子化で壊れる）


def run_chat(name, rows):
    cmd = [str(SERVER), "-m", str(MODELS[name]), "--port", URL.rsplit(":", 1)[1], "-t", str(THREADS),
           "-np", str(PARALLEL), "-c", str(2048 * PARALLEL), "--jinja", "--no-webui"]
    if name == "plamo":
        cmd.append("--no-prefill-assistant")
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(200):
            try:
                if requests.get(URL + "/health", timeout=1).status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(0.3)
        make = chat_job(name)
        sess = requests.Session()

        def one(texts, i):
            src = texts[i]
            if not worth_translating(src):           # sft2 と同じく、訳す価値のない文字はそのまま
                return src
            if name == "cat":                         # 公式の書式（tokenizer_config の chat_template）で直接送る
                prompt = ("<s><|user|>Translate the following English text into Japanese.\n\n" + src
                          + "</s><|assistant|>")
                r = sess.post(URL + "/completion", json={"prompt": prompt, "temperature": 0, "stop": ["</s>"],
                                                         "n_predict": min(256, 24 + len(src))}, timeout=120)
                r.raise_for_status()
                return r.json()["content"].strip()
            body = make(texts, i) | {"temperature": 0, "max_tokens": min(256, 24 + len(src))}
            r = sess.post(URL + "/v1/chat/completions", json=body, timeout=120)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
        one(["Settings"], 0)                          # 準備運転
        return translate_rows(rows, one)
    finally:
        p.kill()
        p.wait()


def run_fugumt(rows):
    import torch
    from transformers import MarianMTModel, MarianTokenizer
    torch.set_num_threads(THREADS)
    d = CAND / "fugumt"
    tok = MarianTokenizer.from_pretrained(d)
    model = MarianMTModel.from_pretrained(d).eval()

    def one(texts, i):
        src = texts[i]
        if not worth_translating(src):
            return src
        with torch.inference_mode():
            x = tok([src], return_tensors="pt", truncation=True, max_length=256)
            y = model.generate(**x, num_beams=1, max_new_tokens=256)
        return tok.decode(y[0], skip_special_tokens=True)
    one(["Settings"], 0)
    return translate_rows(rows, one, parallel=1)


def run_sft2(rows):
    from ot.server import LlamaServer
    with LlamaServer(port=8093, threads=THREADS, parallel=PARALLEL, device="cpu") as s:
        tr = LocalLLMTranslator(s.url, parallel=PARALLEL)
        return translate_rows(rows, None, whole=lambda texts: tr.translate(texts, texts))


def translate_rows(rows, one, parallel=PARALLEL, whole=None):
    hyp, t0 = [], time.perf_counter()
    with ThreadPoolExecutor(parallel) as ex:
        for r in rows:
            texts = r["blocks"]
            hyp += whole(texts) if whole else list(ex.map(lambda i: one(texts, i), range(len(texts))))
    return hyp, time.perf_counter() - t0


def main():
    rows = [json.loads(l) for l in open(ROOT / "data/smoke/c30_pairs.jsonl", encoding="utf-8")]
    src = [b for r in rows for b in r["blocks"]]
    ref = [j for r in rows for j in r["ja"]]
    for name in sys.argv[1:] or ["sft2", "plamo", "cat", "lfm2", "fugumt"]:
        if name == "fugumt":
            hyp, dt = run_fugumt(rows)
        elif name == "sft2":
            hyp, dt = run_sft2(rows)
        else:
            hyp, dt = run_chat(name, rows)
        n_model = sum(worth_translating(s) for s in src)
        chrf = sacrebleu.corpus_chrf(hyp, [ref]).score
        print(f"{name:7s} chrF {chrf:5.2f}  {dt / n_model:.3f}s/件（モデルに通した {n_model} 件）", flush=True)
        with open(ROOT / "out" / f"cand_{name}.jsonl", "w", encoding="utf-8") as f:
            for s, h, r_ in zip(src, hyp, ref):
                f.write(json.dumps({"en": s, "model": h, "teacher": r_}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
