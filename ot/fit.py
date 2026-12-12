"""訳文を、元の文字があった枠の中に必ず収める（大きさと行数と改行位置を選ぶ）。

- 改行は文節の切れ目でだけ入れる。文節は BudouX（Google、Apache-2.0、日本語の文節の切れ目を見つける軽いモデル）で切る。
  文節の切れ目だけでは収まらないとき（1 つの文節が枠より長い）だけ、文字単位でも切る（行頭禁則は守る）
- 元の大きさ（px_max）以下で、幅と高さの両方が枠に収まる一番大きい大きさを選ぶ（同じ大きさなら行の少ない方）。
  枠からは出さない
"""
from __future__ import annotations

NO_HEAD = set("、。，．・：；？！ー）」』】〕〉》’”ぁぃぅぇぉっゃゅょァィゥェォッャュョ")
_parser = None


def _units(s: str) -> list[str]:
    """英単語・数字のまとまりと 1 文字ずつ。"""
    out, buf = [], ""
    for ch in s:
        if ch.isascii() and not ch.isspace():
            buf += ch
            continue
        if buf:
            out.append(buf)
            buf = ""
        out.append(ch)
    if buf:
        out.append(buf)
    return out


def _glue(parts: list[str]) -> list[str]:
    """行頭に来てはいけない文字で始まるものは、前にくっつける。"""
    merged: list[str] = []
    for p in parts:
        if merged and (p[0] in NO_HEAD or p.isspace()):
            merged[-1] += p
        else:
            merged.append(p)
    return merged


def phrases(text: str) -> list[str]:
    """文節に分ける（BudouX がなければ、英単語・数字のまとまりと 1 文字ずつ）。"""
    global _parser
    text = " ".join(text.split())
    try:
        if _parser is None:
            import budoux
            _parser = budoux.load_default_japanese_parser()
        out = [p for p in _parser.parse(text) if p]
    except Exception:
        out = _units(text)
    return _glue(out) or [text]


def _partition(units: list[str], k: int, width_of) -> tuple[list[str], float] | None:
    """units を順に k 行に分け、一番長い行の幅が最小になる分け方（動的計画法）。"""
    n = len(units)
    if n < k:
        return None
    seg = {}

    def w(i, j):
        if (i, j) not in seg:
            seg[(i, j)] = width_of("".join(units[i:j]).strip())
        return seg[(i, j)]

    INF = float("inf")
    best = [[INF] * (n + 1) for _ in range(k + 1)]
    back = [[0] * (n + 1) for _ in range(k + 1)]
    best[0][0] = 0.0
    for kk in range(1, k + 1):
        for j in range(kk, n + 1):
            for i in range(kk - 1, j):
                if best[kk - 1][i] == INF:
                    continue
                v = max(best[kk - 1][i], w(i, j))
                if v < best[kk][j]:
                    best[kk][j], back[kk][j] = v, i
    if best[k][n] == INF:
        return None
    cuts, j = [], n
    for kk in range(k, 0, -1):
        i = back[kk][j]
        cuts.append((i, j))
        j = i
    return ["".join(units[i:j]).strip() for i, j in reversed(cuts)], best[k][n]


def split_lines(text: str, k: int, width_of, max_w: float) -> list[str] | None:
    """text を k 行に分ける。まず文節の切れ目だけで。収まらなければ文字単位でも切る。"""
    ph = phrases(text)
    r = _partition(ph, k, width_of)
    if r is not None and r[1] <= max_w + 0.5:
        return r[0]
    fine = _glue([u for p in ph for u in _units(p)])
    r2 = _partition(fine, k, width_of)
    if r2 is not None:
        return r2[0]
    return r[0] if r is not None else None


def fit(text: str, box_w: float, box_h: float, font_at, px_max: int, px_min: int = 8, gap: float = 1.12,
        ink: float = 0.92, extra_w=lambda px: 0.0, extra_h=lambda px: 0.0, max_lines: int = 6):
    """枠（box_w × box_h）に収まる (フォント, px, 行のリスト, 行の間隔, 収まったか)。
    font_at(px) はその大きさのフォント。ink は字の高さ ÷ px（和文は 0.9 くらい）。
    extra_w / extra_h は縁取り・太らせ・斜体ではみ出す分。px_min でも収まらなければ、収まったか = False で
    一番小さい大きさの 1 行を返す（呼ぶ側は描かずに元の文字を残す）。"""
    px_max = max(px_min, int(px_max))

    def attempt(px):
        f = font_at(px)
        avail_w = box_w - extra_w(px)
        for k in range(1, max_lines + 1):
            pitch = px * gap
            if (k - 1) * pitch + px * ink + extra_h(px) > box_h + 1:
                break
            lines = split_lines(text, k, f.getlength, avail_w)
            if lines and max(f.getlength(s) for s in lines) <= avail_w + 0.5:
                return f, px, lines, pitch, True
        return None

    # 収まるかどうかは大きさについてほぼ単調なので、二分探索で一番大きいものを探す
    lo, hi, found = px_min, px_max, None
    r = attempt(hi)
    if r is not None:
        return r
    while lo <= hi:
        mid = (lo + hi) // 2
        r = attempt(mid)
        if r is not None:
            found, lo = r, mid + 1
        else:
            hi = mid - 1
    if found is not None:
        return found
    f = font_at(px_min)
    lines = split_lines(text, 1, f.getlength, box_w) or [text]
    return f, px_min, lines, px_min * gap, False
