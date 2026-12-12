"""手元の CPU で GGUF モデルを llama-server で動かし、訳の質（先生との chrF）・速さ・メモリを測る。

評価データは学習に使っていないお試し分（data/smoke/c30_pairs.jsonl、先生の訳つき）。
使い方: python tools/eval_local.py runtime/models/sft1-Q4_K_M.gguf [...] [--threads 4] [--parallel 2]
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import psutil
import sacrebleu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ot.server import LlamaServer  # noqa: E402
from ot.translate import LocalLLMTranslator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--n", type=int, default=0, help="先頭の画面だけで測る（0 = 全部）")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(ROOT / "data/smoke/c30_pairs.jsonl", encoding="utf-8")][: a.n or None]
    for m in map(Path, a.models):
        with LlamaServer(m, port=8091, threads=a.threads, parallel=a.parallel) as srv:
            peak = [0]
            done = threading.Event()

            def watch():
                proc = psutil.Process(srv.proc.pid)
                while not done.is_set():
                    peak[0] = max(peak[0], proc.memory_info().rss)
                    time.sleep(0.2)
            threading.Thread(target=watch, daemon=True).start()
            tr = LocalLLMTranslator(srv.url, parallel=a.parallel)
            hyp, ref, src = [], [], []
            t = time.perf_counter()
            for r in rows:
                hyp += tr.translate(r["blocks"], r["blocks"])
                ref += r["ja"]
                src += r["blocks"]
            dt = time.perf_counter() - t
            done.set()
        chrf = sacrebleu.corpus_chrf(hyp, [ref]).score
        res = {"chrF": round(chrf, 2), "blocks": len(hyp), "sec": round(dt, 1), "sec_per_block": round(dt / len(hyp), 3),
               "server_peak_MB": round(peak[0] / 2**20), "threads": a.threads, "parallel": a.parallel}
        print(m.name, res, flush=True)
        out = ROOT / "out" / f"eval_{m.stem}.jsonl"
        out.parent.mkdir(exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            for s, h, r_ in zip(src, hyp, ref):
                f.write(json.dumps({"en": s, "model": h, "teacher": r_}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
