"""スクショ 1 枚 → 置き換えた画像。"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import analyze, erase, ocr, render
from .translate import Translator, fix_words


@dataclass
class Result:
    image: Image.Image
    debug: Image.Image
    blocks: list
    translations: list[str]
    timings: dict
    shown: list | None = None      # 実際に置き換えて描いた所の枠（写真の上の文字は描いた範囲まで広げたもの）


_JA = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")


SKIP_PICTURE_TEXT = True     # 写真の上の文字を新しい方法（ot/picture.py）で描けないときは訳さない
USE_PICTURE = True           # 写真の上の文字を、Hi-SAM＋見た目の測定＋補完（ot/picture.py）で置き換える
# 写真の上の文字の塗り分け（Hi-SAM）を翻訳と同時に進めるか。GPU が 1 枚で GPU メモリが少ないと、翻訳（llama-server）と
# 取り合って両方とも遅くなる（GTX 1650 4GB で翻訳 2 秒 → 30 秒）ので、既定は翻訳が終わってから
PICTURE_DURING_TRANSLATE = False


def _is_picture(b) -> bool:
    # 傾いた行も、向きを合わせて描ける写真の上の文字の方法で描く
    return any((li.bg_std > 25 and li.size >= 30) or li.line.rot is not None for li in b.lines)


def _picture_ok() -> bool:
    if not USE_PICTURE:
        return False
    from . import picture
    return picture.available()


def _on_picture(b) -> bool:
    """訳さない写真の上の文字か（新しい方法が使えないときだけ）。"""
    return SKIP_PICTURE_TEXT and _is_picture(b) and not _picture_ok()


UNSURE = 0.6            # 単語の中にこれより自信のない文字がある文は訳さない（隠れて一部しか読めない文字など）


def _unsure(b, rgb: np.ndarray | None = None) -> bool:
    """自信のない語が残っているか。rgb を渡すと、自信のない語を確かめ直してから判定する:
    - 辞書にある英単語として読めている（disappeared... の「...」で自信が下がっただけ、など）→ 読めているとみなす
    - 拡大して読み直し、自信が上がれば、その読みに置き換える
    それでも自信がない語（隠れて一部しか見えない文字など）が残る文は訳さない。"""
    still = False
    for li in b.lines:
        changed = False
        for w in li.line.words:
            if w.conf >= UNSURE or not any(c.isalpha() for c in w.text):
                continue
            if rgb is not None and _recheck_word(w, rgb):
                changed = True
                continue
            still = True
        if changed:
            li.line.text = " ".join(w.text for w in li.line.words)
    return still


def _recheck_word(w, rgb: np.ndarray) -> bool:
    """自信のない語 w を確かめ直す。読めたとみなせれば True（w の読みと自信を書き換える）。"""
    core = re.sub(r"[^A-Za-z]", "", w.text)
    # 辞書の語として読めている: 語の前後に記号（... ! ? など）が付いただけの形で、自信もそこそこあるとき。
    # 中に記号・数字が混ざった形（RIDED?.0 のように、隠れた文字を無理に読んだもの）は認めない
    if (len(core) >= 3 and w.conf >= 0.45 and re.fullmatch(r"[^\w]*[A-Za-z]+[^\w]*", w.text)
            and ocr._in_vocab(core.lower())):
        w.conf = max(w.conf, UNSURE)
        return True
    # 枠を少し広げて 2.5 倍に拡大し、読み取りの認識部分にだけ通す
    H, W = rgb.shape[:2]
    p = max(2, int(w.h * 0.25))
    x0, y0, x1, y1 = max(0, w.x - p), max(0, w.y - p), min(W, w.x + w.w + p), min(H, w.y + w.h + p)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return False
    try:
        from . import ppocr
        if not ppocr.available():
            return False
        crop = cv2.resize(rgb[y0:y1, x0:x1], None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        bgr = np.ascontiguousarray(crop[:, :, ::-1])
        text, _, chars = ppocr.shared().recognize_boxes(bgr, [(0, 0, bgr.shape[1], bgr.shape[0])])[0]
    except Exception:
        return False
    conf = min((c[1] for c in chars), default=0.0)
    text = text.strip()
    if conf >= UNSURE and text and " " not in text and abs(len(text) - len(w.text)) <= 2:
        w.text, w.conf = text, conf
        return True
    return False


def _restore_front(arr: np.ndarray, out: Image.Image, done_blocks: list, others: list) -> Image.Image:
    """置き換えたブロックに重なっている、置き換えない文字（手前に重なった名前・ロゴなど）を元の画素で上に戻す。
    消す・描くの後に重ねるので、手前の文字は消えず、訳文はその後ろに回る。"""
    if not others or not done_blocks:
        return out
    o = None
    for li in (li for b in others for li in b.lines):
        if not any(_hit(li.box, b.box) for b in done_blocks):
            continue
        if o is None:
            o = np.asarray(out).copy()
        rx0, ry0, rx1, ry1 = li.region
        m = li.erase_mask if li.erase_mask is not None else li.mask
        m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        o[ry0:ry1, rx0:rx1][m] = arr[ry0:ry1, rx0:rx1][m]
    return out if o is None else Image.fromarray(o)


def _hit(a, b) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _compose(arr: np.ndarray, pairs: list, t: dict | None = None, others: list | None = None) -> Image.Image:
    """訳せたブロックだけ消して描く。訳しても変わらない文（数値だけ・固有名詞だけ等）は元の文字を残す。"""
    # 訳に日本語が 1 文字もない（英語のまま返ってきた）ものも、元の文字を残す
    todo = [(b, tr) for b, tr in pairs if _replaceable(b, tr)]
    s = time.perf_counter()
    out = Image.fromarray(erase.erase(arr, [li for b, _ in todo for li in b.lines]))
    if t is not None:
        t["erase"] = time.perf_counter() - s
    s = time.perf_counter()
    for b, tr in todo:
        render.draw_block(out, b, tr, b.font_kind)
    if others is not None:
        done = {id(b) for b, _ in todo}
        out = _restore_front(arr, out, [b for b, _ in todo], [b for b in others if id(b) not in done])
    if t is not None:
        t["render"] = time.perf_counter() - s
    return out


def shown_boxes(blocks, translations) -> list:
    """実際に置き換えて描いたブロックの枠（_compose と同じ条件）。"""
    return [b.box for b, tr in zip(blocks, translations) if _replaceable(b, tr)]


def _replaceable(b, tr) -> bool:
    """置き換えて描くか: 訳が原文と違い、日本語を含み、読める大きさで元の枠に収まるもの
    （収まらないもの（小さな枠に長い訳）は、枠からはみ出したり読めない大きさになったりするので、元の文字を残す）。"""
    return (" ".join(tr.split()) != " ".join(b.text.split()) and bool(_JA.search(tr))
            and render.can_fit(b, tr, b.font_kind))


def process(img: Image.Image, translator: Translator, on_partial=None, partial_every: float = 0.15) -> Result:
    """on_partial(image, 枠のリスト) を渡すと、訳せたブロックから順に途中の絵と、置き換え済みの枠を渡す。
    on_partial の中で例外を投げれば処理を打ち切れる（画面が変わったときなど）。"""
    t = {"ocr": 0.0, "analyze": 0.0}
    rgb = img.convert("RGB")
    arr = np.asarray(rgb)
    inc = translator.incremental() if hasattr(translator, "incremental") else None
    blocks: list = []
    texts: list[str] = []
    translations: list[str] = []
    done: set[int] = set()
    last = time.perf_counter()

    def take(pairs):
        for i, tr in pairs:
            translations[i] = tr if texts[i] else blocks[i].text
            done.add(i)

    pic_ok = _picture_ok()
    pic_idx: list[int] = []
    mask_job = None

    def maybe_partial():
        nonlocal last
        if on_partial and done and len(done) < len(texts) and time.perf_counter() - last >= partial_every:
            # 写真の上の文字は最後にまとめて描く（途中の絵には出さない）
            pairs = [(blocks[j], translations[j]) for j in sorted(done) if not (pic_ok and _is_picture(blocks[j]))]
            if pairs:
                on_partial(_compose(arr, pairs, others=blocks), shown_boxes(*zip(*pairs)))
            last = time.perf_counter()

    try:
        # 先に画面を全部読む（GPU なら 1 秒弱）。画面全体の主な文を、どの文を訳すときにも参考文脈として渡すため
        # （読みながら訳し始めると、最初の方の文は何の画面か分からないまま訳すことになる）
        chunks = ocr.recognize_screen_chunks(rgb)
        while True:
            s = time.perf_counter()
            lines = next(chunks, None)
            t["ocr"] += time.perf_counter() - s
            if lines is None:
                break
            s = time.perf_counter()
            new = analyze.group_blocks([analyze.analyze_line_cached(arr, ln) for ln in lines])
            t["analyze"] += time.perf_counter() - s
            blocks += new
            # 写真・イラストの上の大きな飾り文字（サムネイルなど）は訳さない。消し跡がきれいに埋まらず、OCR も外れやすいため
            new_texts = ["" if _on_picture(b) or _unsure(b, arr) else fix_words(b.text) for b in new]
            texts += new_texts
            translations += new_texts

        if hasattr(translator, "screen_context"):
            from .translate import screen_gist
            translator.screen_context = screen_gist([b.text for b in blocks])
        if inc is not None:
            inc.add(texts)
            take(inc.poll())

        pic_idx = [i for i, b in enumerate(blocks) if pic_ok and texts[i] and _is_picture(b)]
        if pic_idx and PICTURE_DURING_TRANSLATE:
            from concurrent.futures import ThreadPoolExecutor
            from . import picture
            _ex = ThreadPoolExecutor(1)
            mask_job = _ex.submit(picture.text_mask, arr, [blocks[i] for i in pic_idx])
            _ex.shutdown(wait=False)
        s = time.perf_counter()
        if inc is None:
            translations = translator.translate(texts, texts)
        else:
            inc.close()
            for pair in inc.results():
                take([pair])
                maybe_partial()
        t["translate"] = time.perf_counter() - s           # 読み終えてから、訳が全部そろうまで
    finally:
        if inc is not None:
            inc.cancel()
    translations = [tr if src else b.text for b, src, tr in zip(blocks, texts, translations)]
    pic_set = set(pic_idx)
    flat = [(b, tr) for i, (b, tr) in enumerate(zip(blocks, translations)) if i not in pic_set]
    out = _compose(arr, flat, t, others=blocks)
    shown = shown_boxes(*zip(*flat)) if flat else []
    if pic_set:
        from . import picture
        try:
            s = time.perf_counter()
            mask = mask_job.result() if mask_job is not None else picture.text_mask(arr, [blocks[i] for i in sorted(pic_set)])
            t["textseg"] = time.perf_counter() - s           # 翻訳を待った後に、さらに待った分
            pairs = [(blocks[i], translations[i]) for i in sorted(pic_set)
                     if " ".join(translations[i].split()) != " ".join(blocks[i].text.split()) and _JA.search(translations[i])]
            s = time.perf_counter()
            img, boxes = picture.apply(np.asarray(out), arr, pairs, mask)
            t["picture"] = time.perf_counter() - s
            out = Image.fromarray(img)
            shown += boxes
        except Exception as e:
            # 写真の上の文字で失敗しても、ほかの文字の訳は出す（写真の上の文字は英語のまま）
            import traceback
            print("写真の上の文字の置き換えに失敗しました:", type(e).__name__, e)
            traceback.print_exc()

    dbg = rgb.copy()
    d = ImageDraw.Draw(dbg)
    for b in blocks:
        d.rectangle(b.box, outline=(255, 0, 255), width=2)
        for li in b.lines:
            d.rectangle(li.box, outline=(0, 200, 0))
            info = f"{li.size:.0f}px sw{li.stroke_ratio:.2f}{' B' if li.bold else ''}{' O' if li.outline is not None else ''} s{li.serif:.2f}"
            d.text((li.box[0], li.box[3] + 1), info + f" {b.align}", fill=(255, 0, 0))
    return Result(out, dbg, blocks, translations, t, shown)
