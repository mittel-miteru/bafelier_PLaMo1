"""翻訳の差し替え口。本番は Colab で鍛えた極小 LLM を手元で動かす（OpenAI 互換サーバー経由など）。"""
from __future__ import annotations

import difflib
import json
import re
import sys
from pathlib import Path
from typing import Protocol

import requests


class Translator(Protocol):
    def translate(self, texts: list[str], context: list[str]) -> list[str]: ...


class StubTranslator:
    """試作用: 用意した対訳表から一番近い文を引く（OCR の読み違いもある程度吸収する）。"""

    def __init__(self, table_path: str | Path):
        self.table: dict[str, str] = json.loads(Path(table_path).read_text(encoding="utf-8"))
        self.keys = list(self.table)

    def translate(self, texts, context):
        out = []
        for t in texts:
            m = difflib.get_close_matches(t, self.keys, n=1, cutoff=0.6)
            out.append(self.table[m[0]] if m else t)
        return out


def build_prompt(ctx_before: list[str], src: str, ctx_after: list[str]) -> str:
    """学習時（colab/train_sft.py の build_prompt）と完全に同じ形。片方を変えたらもう片方も変える。"""
    parts = []
    if ctx_before or ctx_after:
        parts.append("文脈:\n" + "\n".join(ctx_before + ["＊"] + ctx_after))
    parts.append("訳:\n" + src)
    return "\n".join(parts)


_LOOP = re.compile(r"(.{1,8}?)\1{3,}")
_URLISH = re.compile(r"https?://|www\.|\.(com|net|org|jp|io)\b|@\w|^[\w.-]+/[\w./-]+$")


def _looping(s: str) -> bool:
    """「当社の当社の当社の…」のように同じ短い並びが 4 回以上続く出力は暴走とみなす。"""
    m = _LOOP.search(s)
    return bool(m) and len(m.group(0)) >= 8 and len(m.group(1).strip()) > 0


def worth_translating(s: str) -> bool:
    """訳す価値がある行か。数字・記号だけ、URL、OCR のゴミ（辞書にない語ばかり）は訳さない。"""
    from .ocr import _plausibility, _word_score
    if sum(c.isascii() and c.isalpha() for c in s) < 2 or _URLISH.search(s):
        return False
    real = sum(1 for w in s.split() if _word_score(w) >= 1.0 and sum(c.isalpha() for c in w) >= 2)
    if real == 0:
        return False             # 辞書にある英単語が 1 つもない（固有名詞だけ・ゴミ）
    return _plausibility(s) >= 0.5


def normalize_case(s: str) -> str:
    """全部大文字の語（見出し・サムネ風の文）を普通の書き方にしてからモデルに渡す。
    辞書にない語（略語・固有名詞）と、文中の短い大文字語はそのまま。"""
    from .ocr import _vocab
    letters = [c for c in s if c.isalpha()]
    # 文として扱うのは英字の語が 2 つ以上ある時だけ（「HP 120 / 150」の HP などは略語として残す）
    all_caps = (bool(letters) and all(c.isupper() for c in letters)
                and sum(1 for w in s.split() if sum(c.isalpha() for c in w) >= 2) >= 2)
    out = []
    for w in s.split(" "):
        core = re.sub(r"[^A-Za-z]", "", w)
        if core.isupper() and core.lower() in _vocab() and (len(core) >= 4 or (all_caps and len(core) >= 2)):
            w = w.lower()
        out.append(w)
    t = " ".join(out)
    if all_caps and t[:1].islower():
        t = t[0].upper() + t[1:]
    return t


_CONTRACTIONS = {w.replace("'", ""): w for w in (
    "don't", "doesn't", "didn't", "isn't", "wasn't", "aren't", "weren't", "hasn't", "haven't", "hadn't", "can't",
    "couldn't", "wouldn't", "shouldn't", "won't", "there's", "that's", "what's", "it's", "he's", "she's", "you're",
    "they're", "we're", "i'm", "i've", "you've", "we've", "they've", "i'll", "you'll", "i'd", "let's", "who's")}
# 単語として普通にある形（cant・wont・its・lets・shes・hell・well・were）は直さない
for _w in ("cant", "wont", "its", "lets", "shes", "hell", "well", "were", "id", "ill", "whos", "hes"):
    _CONTRACTIONS.pop(_w, None)


_SHORT = set("""you the for and are not but can all our get has his her she him was who why how its new now one out
see way day man may any too use two did own off old big end few let put run say set try ask yes yet ago war air""".split())
# 分けるときに使ってよい 2 文字の語（RULEROF → RULER OF、BACKTO → BACK TO）。前置詞・代名詞など、よく使う語だけ
_TWO = set("of to in on at by is it an as be do go he me my no or so up us we if am".split())


def _glue_ok(p: str) -> bool:
    """分けた切れ端の 1 文字・2 文字・3 文字の語として認めるか（a・i、_TWO、_SHORT）"""
    return p in ("a", "i") or p in _TWO or p in _SHORT


def _split_glued(low: str, in_vocab) -> list[str] | None:
    """空白が抜けてくっついた語を、辞書の語の並びに分ける（IWANTYOU → i want you、BEHOLDASUNRISE → behold a sunrise）。
    分け方は、語の数が一番少なく、その中で一番短い語が一番長いもの。1 文字の語は a と i だけ、2 文字の語は _TWO だけ（先頭には置かない）、
    3 文字の語はよく使う語（_SHORT）だけ、ほかは 4 文字以上（名前などの知らない語を、短い語の切れ端に刻まない）。
    2 語に分けるときは、どちらも 4 文字以上（a・i と _TWO の語は除く: RULEROF → ruler of）。分けられなければ None"""
    n = len(low)
    best: list = [None] * (n + 1)          # best[i] = (語の数, -一番短い語の長さ, 分け方) で low[:i] を分けたもの
    best[0] = (0, 0, [])
    for i in range(1, n + 1):
        for j in range(max(0, i - 20), i):
            if best[j] is None:
                continue
            p = low[j:i]
            if not ((len(p) <= 3 and _glue_ok(p)) or (len(p) >= 4 and in_vocab(p))):
                continue
            if j == 0 and len(p) == 2:     # 2 文字の語で始まる形は合成語や名前が多い（UPVOTES・BYLINE・MYSPACE・HEIAN）
                continue
            k, mn, parts = best[j]
            short = min(-mn if parts else 99, len(p)) if len(p) > 1 else (-mn if parts else 99)
            cand = (k + 1, -short, parts + [p])
            if best[i] is None or cand[:2] < best[i][:2]:
                best[i] = cand
    if best[n] is None or best[n][0] < 2:
        return None
    parts = best[n][2]
    if len(parts) == 2 and any(len(p) < 4 and p not in ("a", "i") and p not in _TWO for p in parts):
        return None
    return parts


def _split_case(w: str, in_vocab) -> str:
    """大文字の語と小文字の語がくっついたもの: SUBMARINESMight → SUBMARINES Might、NOTconserved → NOT conserved。
    大文字の続きの最後の字が次の語の頭か、大文字の語の終わりかは、両側とも辞書の語になる方で決める"""
    k = len(w) - len(w.lstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
    for i in (k - 1, k):
        a, b = w[:i], w[i:]
        if len(a) >= 2 and len(b) >= 2 and in_vocab(a.lower()) and in_vocab(b.lower()):
            return a + " " + b
    return w


def fix_words(s: str) -> str:
    """OCR やミームによくある英語の崩れを直してから訳す。
    - アポストロフィのない短縮形: HASNT → HASN'T、THERES → THERE'S（大文字・小文字はそのまま）
    - 空白が抜けてくっついた語: BEHOLDA → BEHOLD A（辞書にない語が、辞書にある 2 語にちょうど分けられるとき）
    くっついたまま訳すと、翻訳モデルが知らない語として英語のまま返すことがある。"""
    from .ocr import _in_vocab, _vocab

    def one(m: re.Match) -> str:
        w = m.group(0)
        low = w.lower()
        if low in _CONTRACTIONS:
            fixed = _CONTRACTIONS[low]
            return fixed.upper() if w.isupper() else (fixed.capitalize() if w[0].isupper() else fixed)
        # 大文字だけか小文字だけの語だけ（RiverV のような名前は分けない）。ドメイン名（imgflip.com）も分けない
        if len(w) < 5 or not (w.isupper() or w.islower()) or _in_vocab(low) or not _vocab():
            return w
        if m.end() < len(m.string) and m.string[m.end()] == "." and m.string[m.end() + 1:m.end() + 2].isalpha():
            return w
        # 1 文字だけの読み違い（HADPENS → HAPPENS、galage → garage）: 1 文字替えると辞書の語になり、
        # その候補がちょうど 1 つのときだけ直す（候補が複数なら、どれか分からないので触らない）
        v = _vocab()
        cands = {low[:i] + c + low[i + 1:] for i in range(len(low)) for c in "abcdefghijklmnopqrstuvwxyz"
                 if c != low[i] and low[:i] + c + low[i + 1:] in v}
        if len(cands) == 1:
            fixed = cands.pop()
            return fixed.upper() if w.isupper() else fixed
        parts = _split_glued(low, _in_vocab)
        if parts is None:
            return w
        out, i = [], 0
        for p_ in parts:
            out.append(w[i:i + len(p_)])
            i += len(p_)
        return " ".join(out)

    s = re.sub(r"(?<=[A-Za-z])&(?=[A-Za-z])", " & ", s)       # SERVICE&REPAIR → SERVICE & REPAIR
    s = re.sub(r"\b[A-Z]{3,}[a-z]{2,}\b", lambda m: _split_case(m.group(0), _in_vocab), s)
    return re.sub(r"[A-Za-z]+", one, s)


def screen_gist(texts: list[str], limit: int = 500) -> str:
    """画面の文のうち、3 語以上あるもの（見出し・タイトル・文）を、画面の順に重ならないように並べたもの（limit 文字まで）。
    ボタン名など 1〜2 語のものは、何の画面かの手がかりにならないので入れない。"""
    out, seen, n = [], set(), 0
    for t in texts:
        t = " ".join(t.split())
        if len(t.split()) < 3 or t in seen:
            continue
        if n + len(t) > limit:
            break
        seen.add(t)
        out.append(t)
        n += len(t) + 1
    return "\n".join(out)


class LocalLLMTranslator:
    """鍛えた極小 LLM（Qwen3-0.6B）を OpenAI 互換サーバー（llama.cpp の llama-server など）で動かして使う。
    1 ブロックずつ、前 2・後 1 ブロックを文脈として渡す。訳した文はキャッシュする。"""

    # 学習時に tokenizer.apply_chat_template(..., enable_thinking=False) が作る文字列と完全に同じ形。
    # サーバー側の会話テンプレートに任せると空の思考欄が付かず、学習前のような出力になる
    TEMPLATE = "<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, url: str = "http://127.0.0.1:8090", model: str = "ot", timeout: float = 60, parallel: int = 2,
                 memory=None):
        self.url = url.rstrip("/") + "/completion"
        self.model = model
        self.timeout = timeout
        self.parallel = parallel      # サーバーの -np と合わせる（同時に訳すブロック数）
        self.cache: dict[tuple, str] = {}
        # 文脈なしで同じ文を引くための控え。スクロールで前後の文が変わっても、同じ文なら前の訳をすぐ出す
        self.by_src: dict[str, str] = {}
        self.memory = memory          # ot.memory.TranslationMemory（ファイルに残す訳の記憶）。なくてもよい
        # 画面全体の主な文（screen_gist で作る）。PLaMo に参考文脈として渡す。何の画面か（ゲームの話か等）が分かり、
        # 「TANK → 戦車」「PENETRATION → 貫通」のように訳語が合う（2026-12-12 の比較: 水槽・トランク・浸透 が直った）
        self.screen_context = ""
        self._session = requests.Session()

    def _one(self, prompt: str, src: str) -> str:
        # 訳文は原文より極端に長くならない。上限を決めておくと、同じ語を繰り返し続ける暴走が早く止まる
        r = self._session.post(self.url, timeout=self.timeout, json={
            "prompt": self.TEMPLATE.format(p=prompt), "temperature": 0, "n_predict": min(256, 24 + len(src)),
            "stop": ["<|im_end|>"], "cache_prompt": True,
        })
        r.raise_for_status()
        out = r.json()["content"].strip()
        return src if _looping(out) else out

    def _run(self, k) -> str:
        """k = (前の文脈, 原文, 後の文脈) を 1 件訳す。"""
        return self._one(build_prompt(list(k[0]), k[1], list(k[2])), k[1])

    @staticmethod
    def _key(texts, i):
        before = [normalize_case(b[:200]) for b in texts[max(0, i - 2):i]]
        after = [normalize_case(b[:200]) for b in texts[i + 1:i + 2]]
        return tuple(before), normalize_case(texts[i]), tuple(after)

    def _needs_model(self, s: str) -> bool:
        return worth_translating(s)

    def lookup(self, texts, i):
        """(鍵, すぐ出せる訳 または None)。None ならモデルで訳す必要がある。"""
        s = texts[i]
        k = self._key(texts, i)
        if k in self.cache:
            return k, self.cache[k]
        if k[1] in self.by_src:
            return k, self.by_src[k[1]]
        if self.memory is not None and worth_translating(s) and (m := self.memory.get(*k)) is not None:
            self.cache[k] = m
            self.by_src[k[1]] = m
            return k, m
        if not self._needs_model(s):
            return k, s
        return k, None

    def store(self, k, tr):
        self.cache[k] = tr
        self.by_src[k[1]] = tr
        if self.memory is not None:
            self.memory.put(*k, tr)
        if len(self.cache) > 20000:
            self.cache.clear()
            self.by_src.clear()

    def incremental(self) -> "Incremental":
        return Incremental(self)

    def translate_stream(self, texts):
        """訳せた順に (番号, 訳) を返す。上のブロックから順にサーバーへ送り、parallel 個ずつ同時に訳す。
        途中で止められたら（呼び出し側が抜けたら）まだ始まっていない分は取り消す。"""
        inc = Incremental(self)
        inc.add(texts)
        inc.close()
        yield from inc.results()
    def translate(self, texts, context):
        out = list(texts)
        for i, tr in self.translate_stream(texts):
            out[i] = tr
        return out


class Incremental:
    """ブロックが上から少しずつ届くときの翻訳。届いた分から訳し始める。
    1 件訳すには後ろの 1 ブロック（文脈）が要るので、最後に届いたブロックは次が届くか close() まで待つ
    （全部まとめて訳すときと同じ文脈になり、訳も同じになる）。"""

    def __init__(self, tr: LocalLLMTranslator):
        from concurrent.futures import ThreadPoolExecutor
        self.tr = tr
        self.texts: list[str] = []
        self.sent = 0
        self.closed = False
        self.pool = ThreadPoolExecutor(tr.parallel)
        self.ready: list = []        # (番号, 訳) すぐ出せるもの
        self.futs: dict = {}         # future → (番号, 鍵)

    def add(self, texts):
        self.texts.extend(texts)
        self._dispatch(len(self.texts) - 1)

    def close(self):
        self.closed = True
        self._dispatch(len(self.texts))

    def _dispatch(self, upto: int):
        while self.sent < upto:
            i = self.sent
            self.sent += 1
            k, tr = self.tr.lookup(self.texts, i)
            if tr is not None:
                self.ready.append((i, tr))
            else:
                self.futs[self.pool.submit(self.tr._run, k)] = (i, k)

    def poll(self):
        """今出せる訳を全部返す（待たない）。"""
        out, self.ready = self.ready, []
        for f in [f for f in self.futs if f.done()]:
            out.append(self._finish(f))
        return out

    def _finish(self, f):
        i, k = self.futs.pop(f)
        try:
            tr = f.result() or self.texts[i]
            self.tr.store(k, tr)
        except Exception as e:      # 長すぎる・サーバーが一時的に応答しない等。この文だけ原文のまま
            print("翻訳エラー:", type(e).__name__, e, file=sys.stderr)
            tr = self.texts[i]
        return i, tr

    def results(self):
        """close() の後に呼ぶ。残りの訳を、訳せた順に返す。"""
        from concurrent.futures import as_completed
        try:
            yield from self.ready
            self.ready = []
            for f in as_completed(list(self.futs)):
                yield self._finish(f)
        finally:
            self.cancel()

    def cancel(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


_JA_CHAR = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")


class PlamoTranslator(LocalLLMTranslator):
    """PLaMo 3 Translate（Preferred Networks、翻訳専用モデル）を llama-server --jinja で使う。
    前後のブロックは「参考文脈」として渡す（PLaMo の機能。文脈は訳さず、訳す文だけ訳す）。
    PLaMo コミュニティライセンス: 配布時は「Built with PLaMo」の表示とライセンス同梱が必要（runtime/licenses）。"""

    def __init__(self, url: str = "http://127.0.0.1:8090", **kw):
        super().__init__(url, **kw)
        self.url = url.rstrip("/") + "/v1/chat/completions"

    def _run(self, k) -> str:
        before, src, after = k
        local = "\n".join(list(before) + list(after)).strip()
        # 画面全体の主な文（screen_context）を先に置く。同じ画面の間は文頭が同じなので、サーバーが読み込みを使い回せる
        ctx = "\n".join(x for x in (self.screen_context, local) if x).strip()
        out = self._ask(src, ctx)
        if ctx and not _JA_CHAR.search(out):
            out = self._ask(src, "")             # 参考文脈があると英語のまま返すことがある。文脈なしで訳し直す
        return out

    def _ask(self, src: str, ctx: str) -> str:
        msgs = [{"role": "user", "content": src}]
        if ctx:
            msgs.insert(0, {"role": "system", "content": "[plamo-translate]\ntarget_lang=ja\n---\n" + ctx})
        r = self._session.post(self.url, timeout=self.timeout, json={
            "messages": msgs, "chat_template_kwargs": {"target_lang": "ja"}, "temperature": 0,
            "max_tokens": min(256, 24 + len(src)), "cache_prompt": True,
        })
        r.raise_for_status()
        out = r.json()["choices"][0]["message"]["content"].strip()
        return src if _looping(out) else out


def make_translator(url: str, kind: str, **kw) -> LocalLLMTranslator:
    """モデルの種類（ot.server.model_kind）に合った翻訳クラス。"""
    return PlamoTranslator(url, **kw) if kind == "plamo" else LocalLLMTranslator(url, **kw)


class ChatTranslator:
    """OpenAI 互換の chat/completions（llama.cpp server、Ollama、Colab 上のサーバーなど）。
    画面の全ブロックを番号つきで 1 回に送り、前後の文脈も一緒に渡す。"""

    SYSTEM = ("You translate on-screen English text into natural Japanese for a screen overlay. "
              "Return JSON: {\"t\": [translations in the same order]}. Keep UI labels short.")

    def __init__(self, url: str, model: str, timeout: float = 60):
        self.url = url.rstrip("/") + "/v1/chat/completions"
        self.model = model
        self.timeout = timeout

    def translate(self, texts, context):
        user = json.dumps({"context": context, "texts": texts}, ensure_ascii=False)
        r = requests.post(self.url, timeout=self.timeout, json={
            "model": self.model, "temperature": 0,
            "messages": [{"role": "system", "content": self.SYSTEM}, {"role": "user", "content": user}],
            "response_format": {"type": "json_object"},
        })
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"]
        result = json.loads(content).get("t", [])
        return [result[i] if i < len(result) and result[i] else t for i, t in enumerate(texts)]
