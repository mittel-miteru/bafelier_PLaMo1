"""Windows 標準 OCR（Windows.Media.Ocr）で画面画像から単語と行の位置を取る。"""
from __future__ import annotations

import asyncio
import hashlib
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageOps
from winrt.windows.globalization import Language
from winrt.windows.graphics.imaging import BitmapAlphaMode, BitmapPixelFormat, SoftwareBitmap
from winrt.windows.media.ocr import OcrEngine
from winrt.windows.storage.streams import DataWriter


@dataclass
class Word:
    text: str
    x: int
    y: int
    w: int
    h: int
    conf: float = 1.0        # 読みの確からしさ（単語の中で一番低い文字の値。Windows OCR は 1.0）


@dataclass
class Line:
    text: str
    words: list[Word] = field(default_factory=list)
    angle: float = 0.0          # 傾いた行を傾きを戻して読んだとき、その傾き（度）。水平な行は 0
    rot: tuple | None = None    # 傾いた行の四角 ((中心 x, y), (長さ, 高さ), 傾き)。ppocr の検出と同じ形
    tilt: float = 0.0           # 検出した文字の塊の傾き（度）。短い語・少しの傾きでも記録する（段落にまとめるかの判断に使う）

    @property
    def box(self) -> tuple[int, int, int, int]:
        x0 = min(w.x for w in self.words)
        y0 = min(w.y for w in self.words)
        x1 = max(w.x + w.w for w in self.words)
        y1 = max(w.y + w.h for w in self.words)
        return x0, y0, x1, y1


_engines: dict = {}


def _get_engine(lang: str = "en-US"):
    if lang not in _engines:
        e = OcrEngine.try_create_from_language(Language(lang))
        if e is None and lang != "en-US":
            return None                      # 日本語 OCR がない環境では日本語の除外をしない
        if e is None:
            raise RuntimeError(f"OCR 言語 {lang} が Windows に入っていません")
        _engines[lang] = e
    return _engines[lang]


def _to_bitmap(img: Image.Image) -> SoftwareBitmap:
    rgba = np.asarray(img.convert("RGBA"))
    bgra = rgba[:, :, [2, 1, 0, 3]].copy()
    h, w = bgra.shape[:2]
    writer = DataWriter()
    writer.write_bytes(bgra.tobytes())
    bmp = SoftwareBitmap(BitmapPixelFormat.BGRA8, w, h, BitmapAlphaMode.PREMULTIPLIED)
    bmp.copy_from_buffer(writer.detach_buffer())
    return bmp


async def _recognize(img: Image.Image, lang: str = "en-US"):
    return await _get_engine(lang).recognize_async(_to_bitmap(img))


_ODD = re.compile(r"[a-z][A-Z]|[A-Za-z][0-9]|[0-9][A-Za-z]|[|@\\{}~^]|[!/][a-z]")


_WORDS: set[str] | None = None


def _vocab() -> set[str]:
    """英単語リスト（翻訳モデルの語彙のうち、1 語で 1 トークンになる英単語 約 3 万語）。"""
    global _WORDS
    if _WORDS is None:
        from pathlib import Path
        p = Path(__file__).with_name("words.txt")
        _WORDS = set(p.read_text(encoding="utf-8").split()) if p.exists() else set()
    return _WORDS


def _in_vocab(p: str) -> bool:
    """辞書にあるか。活用形（conserved・tested・cities・running など）は語尾を外した形でも引く。"""
    v = _vocab()
    if p in v:
        return True
    for suf, rep in (("ied", "y"), ("ies", "y"), ("ier", "y"), ("iest", "y"), ("ily", "y"), ("ed", ""), ("ed", "e"),
                     ("es", ""), ("s", ""), ("ing", ""), ("ing", "e"), ("er", ""), ("er", "e"), ("est", ""),
                     ("est", "e"), ("ly", ""), ("ness", ""), ("ment", "")):
        if p.endswith(suf) and len(p) - len(suf) >= 3:
            base = p[:-len(suf)] + rep
            if base in v or (len(base) >= 4 and base[-1] == base[-2] and base[:-1] in v):  # stopped → stop
                return True
    return False


def _word_score(w: str) -> float:
    if re.search(r"[A-Za-z]/$", w):
        return -0.5                                   # 「you/」のような読み違い
    core = w.strip(".,!?:;()[]\"'‘’“”…-–—•*")
    if not core:
        return 0.3                                    # 記号だけ
    if re.fullmatch(r"[0-9.,/%:+\-$#x×]+[A-Za-z]{0,3}", core):
        return 1.0                                    # 数字・時刻・単位
    if re.fullmatch(r"[A-Z][A-Za-z]?-?[0-9]{1,4}[A-Za-z]?", core):
        return 0.8                                    # 型番（M82、Mk1、T-34）
    if _ODD.search(core) and not re.fullmatch(r"[A-Z][a-z]+[A-Z][A-Za-z]*|[A-Z]+s?|[A-Z][a-z]*", core):
        return -1.0                                   # 単語の中の不自然な大小文字・記号
    parts = re.split(r"[-'’/]", core.lower())
    if all(_in_vocab(p) or len(p) <= 1 for p in parts if p):
        return 1.0
    if re.fullmatch(r"[A-Z][a-z]{1,8}|[A-Z][a-z]+[A-Z][A-Za-z]*|[A-Z]{2,6}[0-9]*s?", core):
        return 0.4                                    # 辞書にない固有名詞・略語っぽいもの
    return -0.5


def _plausibility(text: str) -> float:
    """英文らしさ。辞書にある語・数字は加点、辞書にない語や不自然な大小文字の混在は減点。"""
    words = text.split()
    if not words:
        return 0.0
    return sum(_word_score(w) for w in words) / len(words) + 0.01 * len(words)

def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def recognize_multi(img: Image.Image) -> list[Line]:
    """元画像・最大チャンネル・自動コントラストの 3 通りで読み、同じ場所の行は一番英文らしいものを採る。
    縁取り文字やカラフルな背景の上の文字は、1 通りだけだと読み違い・読み飛ばしが多いため。"""
    rgb = img.convert("RGB")
    a = np.asarray(rgb)
    variants = [rgb,
                Image.fromarray(a.max(axis=2)).convert("RGB"),
                ImageOps.autocontrast(ImageOps.grayscale(rgb), cutoff=2).convert("RGB")]
    groups: list[list[Line]] = []
    for v in variants:
        for ln in recognize(v):
            for g in groups:
                if _iou(g[0].box, ln.box) > 0.4:
                    g.append(ln)
                    break
            else:
                groups.append([ln])
    return [max(g, key=lambda l: (_plausibility(l.text), len(g))) for g in groups]


def recognize(img: Image.Image, scale: float = 2.0, lang: str = "en-US") -> list[Line]:
    """画像を OCR して行のリストを返す。小さい文字のため拡大してから読み、座標は元の画像に戻す。"""
    limit = OcrEngine.max_image_dimension
    scale = min(scale, limit / max(img.size))
    src = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS) if scale != 1 else img
    result = asyncio.run(_recognize(src, lang))
    lines: list[Line] = []
    for ln in result.lines:
        words = []
        for wd in ln.words:
            r = wd.bounding_rect
            words.append(Word(wd.text, round(r.x / scale), round(r.y / scale),
                              max(1, round(r.width / scale)), max(1, round(r.height / scale))))
        if words:
            lines.append(Line(ln.text, words))
    return lines


_NON_ASCII_LETTER = re.compile(r"[^\x00-\x7f\u2018\u2019\u201c\u201d\u2014\u2013\u2026\u2022\u00a9\u00ae\u2122\u00b0\u00d7\u2192\u00e9]")
_GOOD_WORD = re.compile(r"[A-Za-z]+(['\u2019][A-Za-z]+)?[.,!?:;)…]*|\(?[A-Za-z]+|[0-9.,/%:+\-()$#]+[A-Za-z]{0,3}|[&+\-/|•—–]|\.\.\.")


def _needs_reread(text: str) -> bool:
    """辞書にない・不自然な語が 1 つでもあれば、読み違いを疑って読み直す。"""
    return any(_word_score(w) < 0.4 for w in text.split()) or _plausibility(text) < 0.8


_JA = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uff66-\uff9f々〆ヵヶ]")


def japanese_boxes(img: Image.Image) -> list[tuple[int, int, int, int]]:
    """日本語 OCR で、日本語の文字がある場所（単語単位）を返す。英語 OCR がそこを英字として読んだ結果を捨てるため。"""
    if _get_engine("ja") is None:
        return []
    out = []
    for ln in recognize(img, 1.0, "ja"):           # 場所がわかれば十分なので等倍（2 倍の 4 割の時間）
        for w in ln.words:
            if _JA.search(w.text):
                out.append((w.x, w.y, w.x + w.w, w.y + w.h))
    return out


def _overlap(a, b) -> float:
    """a の面積のうち b と重なる割合。"""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    return ix * iy / area


def _split_on_drop(ln: Line, keep: list[bool]) -> list[Line]:
    """捨てた単語のところで行を分ける（日本語に挟まれた英語を、つながった 1 文にしない）。"""
    parts, cur = [], []
    for w, k in zip(ln.words, keep):
        if k:
            cur.append(w)
        elif cur:
            parts.append(cur)
            cur = []
    if cur:
        parts.append(cur)
    return [Line(" ".join(w.text for w in p), p) for p in parts]


def recognize_screen(img: Image.Image) -> list[Line]:
    """実際の画面向け。PP-OCRv6（runtime/ocr にあれば）で読み、なければ Windows OCR。"""
    from . import ppocr
    if ppocr.available() and not USE_WINDOWS_OCR:
        return recognize_screen_pp(img)
    return recognize_screen_windows(img)


USE_WINDOWS_OCR = False


def recognize_screen_pp(img: Image.Image) -> list[Line]:
    """PP-OCRv6 は英語も日本語も 1 回で読む。日本語の部分（日本語の字・英語にない字を含む単語）は捨て、
    捨てたところで行を分ける。"""
    from . import ppocr
    return _english_only(ppocr.shared().read(img))


def _english_only(lines: list[Line]) -> list[Line]:
    out = []
    for ln in lines:
        keep = [not _JA.search(w.text) and not _NON_ASCII_LETTER.search(w.text) for w in ln.words]
        out.extend(ln_ for ln_ in (_split_on_drop(ln, keep) if not all(keep) else [ln])
                   if sum(c.isalpha() for c in ln_.text) >= 1)
    return out


def recognize_screen_chunks(img: Image.Image):
    """recognize_screen と同じ行を、上から区切りごとに返す（PP-OCR のとき。Windows OCR は 1 回で全部）。"""
    from . import ppocr
    if ppocr.available() and not USE_WINDOWS_OCR:
        for lines in ppocr.shared().read_chunks(img):
            yield _english_only(lines)
    else:
        yield recognize_screen_windows(img)


def recognize_screen_windows(img: Image.Image) -> list[Line]:
    """Windows OCR 版: 英語 OCR は 1 回。日本語の場所に重なる読みは捨て、英文らしくない行だけ 3 通りで読み直す。"""
    rgb = img.convert("RGB")
    ja = _POOL.submit(japanese_boxes, rgb)          # 日本語と英語の OCR を同時に走らせる
    en = recognize(rgb)
    jam = np.zeros((rgb.height, rgb.width), bool)
    for x0, y0, x1, y1 in ja.result():
        jam[y0:y1, x0:x1] = True
    lines: list[Line] = []
    for ln in en:
        keep = []
        for w in ln.words:
            covered = jam[w.y:w.y + w.h, w.x:w.x + w.w].mean() if w.w and w.h else 0
            # 日本語の上にある読み・英語では出ない文字（ä や æ など）を含む読みは、日本語の読み違い
            keep.append(covered < 0.3 and not _NON_ASCII_LETTER.search(w.text))
        lines.extend(_split_on_drop(ln, keep) if not all(keep) else [ln])
    arr = np.asarray(rgb)
    out: list[Line | None] = list(lines)
    todo = []
    for i, ln in enumerate(lines):
        x0, y0, x1, y1 = ln.box
        ring = np.concatenate([arr[max(0, y0 - 3):y0, x0:x1].reshape(-1, 3), arr[y1:y1 + 3, x0:x1].reshape(-1, 3)])
        busy = len(ring) > 0 and ring.std(axis=0).mean() > 12      # 文字の上下が単色でない（画像・グラデーションの上）
        if (_needs_reread(ln.text) or busy) and sum(c.isalpha() for c in ln.text) >= 3:
            todo.append(i)
    # 読み直しは時間を食うので、長い行（本文らしいもの）から順に、持ち時間の範囲で
    todo.sort(key=lambda i: -len(lines[i].text))
    # 一度読み直した行は、見た目（切り出した画素）が同じなら結果を使い回す（スクロールで同じ行がまた出たとき）
    t_end = time.perf_counter() + REREAD_BUDGET
    for i in todo:
        x0, y0, x1, y1 = lines[i].box
        key = hashlib.blake2b(arr[y0:y1, x0:x1].tobytes(), digest_size=12).digest() + bytes(lines[i].text, "utf-8")
        hit = _REREAD_CACHE.get(key)
        if hit is not None:
            out[i] = _shift(hit, x0, y0)
            continue
        if time.perf_counter() > t_end:
            continue
        r = _reread(rgb, lines[i])
        out[i] = r
        if len(_REREAD_CACHE) > 5000:
            _REREAD_CACHE.clear()
        _REREAD_CACHE[key] = _shift(r, -x0, -y0)
    return [ln for ln in out if ln is not None]


REREAD_BUDGET = 0.8   # 秒
_REREAD_CACHE: dict[bytes, Line] = {}
_POOL = ThreadPoolExecutor(1)


def _shift(ln: Line, dx: int, dy: int) -> Line:
    """行の座標をずらした写しを返す（読み直しの結果を、行の左上からの相対位置で控えるため）。"""
    return Line(ln.text, [Word(w.text, w.x + dx, w.y + dy, w.w, w.h, w.conf) for w in ln.words])


def _reread(rgb: Image.Image, ln: Line) -> Line:
    """その行の周りを、余白を変えて切り出して 3 通りで読み、一番英文らしいものを採る。
    （縁取り文字・色つき背景では、切り出し方で読み違いが大きく変わる）"""
    x0, y0, x1, y1 = ln.box
    best = ln
    h = y1 - y0
    for k in (1.0, 4.0, 10.0):
        pad = max(4, int(h * k))
        bx = (max(0, x0 - pad), max(0, y0 - pad), min(rgb.width, x1 + pad), min(rgb.height, y1 + pad))
        for c in recognize_multi(rgb.crop(bx)):
            cb = c.box
            if not (cb[0] + bx[0] < x1 and cb[2] + bx[0] > x0 and cb[1] + bx[1] < y1 and cb[3] + bx[1] > y0):
                continue                          # 周りの別の行
            if _plausibility(c.text) > _plausibility(best.text):
                for w in c.words:
                    w.x += bx[0]
                    w.y += bx[1]
                best = c
        if not _needs_reread(best.text):
            break
    return best