"""手前のウィンドウを見張って訳し、重ねる絵を作る（常駐アプリの中身）。

止まるのを待たない。2 つのスレッドで動く:

- 表示（速い、約 0.06 秒おき）: 画面を撮り、出している訳の「切れ端」（ブロックごとの絵）が
  まだ元の文字の上に乗っているかを確かめる。スクロールしたら、ずれた量を測って切れ端を一緒に動かす。
  下の文字が変わった切れ端だけ消す。だからスクロール中も、見えていた部分の訳は付いてくる。
- 処理（休まない）: 画面が前に処理した時から変わっていれば（スクロールで説明できる分は除く）、
  一番新しい画面をすぐに OCR → 翻訳する。訳せたブロックから順に切れ端を渡す。
  一度読んだ行・訳した文は使い回すので、スクロール後は新しく見えた所の分だけ時間がかかる。

変わり続ける場所（動画・点滅するカーソル・アニメーション）は「変化」として数えず、そこに重なる切れ端は出さない。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .pipeline import process, shown_boxes

user32 = ctypes.windll.user32
dwmapi = ctypes.windll.dwmapi
DWMWA_EXTENDED_FRAME_BOUNDS = 9
IGNORE_CLASSES = {"Shell_TrayWnd", "Shell_SecondaryTrayWnd", "Progman", "WorkerW", "NotifyIconOverflowWindow",
                  "Windows.UI.Core.CoreWindow", "XamlExplorerHostIslandWindow", "TopLevelWindowForOverflowXamlIsland"}
TILE = 16
PIX_DIFF = 18        # 縮小した灰色の画素がこれ以上違えば「変わった」
MATCH = 6.0          # 切れ端の下の文字が同じとみなす、灰色の差の平均
PAD = 6              # 切れ端は枠より少し大きく切る（字の縁のにじみ・縁取りまで覆う）


def overlay_rgba(orig: np.ndarray, out: np.ndarray) -> np.ndarray:
    """置き換え後の絵のうち、元と違うところだけを不透明にした RGBA。"""
    diff = np.abs(out.astype(np.int16) - orig.astype(np.int16)).max(axis=2) > 2
    diff = cv2.dilate(diff.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return np.dstack([out, (diff * 255).astype(np.uint8)])


def foreground_rect(monitors: list[dict]):
    """(hwnd, モニター番号, (left, top, right, bottom)) か None。座標は物理ピクセル。"""
    hwnd = user32.GetForegroundWindow()
    if not hwnd or user32.IsIconic(hwnd):
        return None
    pid = wt.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if pid.value == os.getpid():
        return "self"
    buf = ctypes.create_unicode_buffer(256)
    user32.GetClassNameW(hwnd, buf, 256)
    if buf.value in IGNORE_CLASSES:
        return None
    r = wt.RECT()
    if dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(r), ctypes.sizeof(r)) != 0:
        user32.GetWindowRect(hwnd, ctypes.byref(r))
    cx, cy = (r.left + r.right) // 2, (r.top + r.bottom) // 2
    k = next((i for i, m in enumerate(monitors)
              if m["left"] <= cx < m["left"] + m["width"] and m["top"] <= cy < m["top"] + m["height"]), 0)
    m = monitors[k]
    left, top = max(r.left, m["left"]), max(r.top, m["top"])
    right, bottom = min(r.right, m["left"] + m["width"]), min(r.bottom, m["top"] + m["height"])
    if right - left < 60 or bottom - top < 30:
        return None
    return hwnd, k, (left, top, right, bottom)


def gray(arr: np.ndarray) -> np.ndarray:
    return arr.astype(np.int16).sum(axis=2) // 3


def row_profile(g: np.ndarray) -> np.ndarray:
    """各行の明るさの平均（スクロール量を測る用）。"""
    return g[:, ::4].mean(axis=1).astype(np.float32)


def vertical_shift(a: np.ndarray, b: np.ndarray, max_d: int | None = None) -> int:
    """前の画面の行の並び a が、今の画面 b で何ピクセル下にずれたか（上にスクロールすると負）。
    重なる部分の差の中央値が一番小さいずれを選ぶ（固定の見出し・サイドバーがあっても外れにくい）。"""
    h = len(a)
    max_d = max_d or min(h // 2, 400)            # 0.06 秒で 400px 以上は動かない
    best, best_err = 0, float(np.median(np.abs(a - b)))
    if best_err < 0.05:
        return 0
    for d in range(-max_d, max_d + 1):
        if d == 0:
            continue
        if d > 0:
            x, y = a[:h - d], b[d:]
        else:
            x, y = a[-d:], b[:h + d]
        if len(x) < h // 3:
            continue
        err = float(np.median(np.abs(x - y)))
        if err < best_err - 0.3:
            best, best_err = d, err
    return best


@dataclass
class Piece:
    """訳を描いた切れ端 1 つ。box は今の画面での位置（切れ端の左上・右下）。"""
    box: tuple[int, int, int, int]
    rgba: np.ndarray
    sig: np.ndarray            # 元の画面の、この位置の灰色（2 ピクセルおき）。下の文字が同じかを見る

    def moved(self, dy: int) -> "Piece":
        x0, y0, x1, y1 = self.box
        return Piece((x0, y0 + dy, x1, y1 + dy), self.rgba, self.sig)


def _sig(g: np.ndarray, box) -> np.ndarray:
    x0, y0, x1, y1 = box
    return g[y0:y1:2, x0:x1:2]


def _matches(g: np.ndarray, p: Piece, dyn: np.ndarray | None) -> bool:
    x0, y0, x1, y1 = p.box
    h, w = g.shape
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return False
    if dyn is not None and dyn[y0 // TILE:(y1 - 1) // TILE + 1, x0 // TILE:(x1 - 1) // TILE + 1].any():
        return False                                   # 動画などの上には出さない
    now = g[y0:y1:2, x0:x1:2]
    return now.shape == p.sig.shape and float(np.abs(now - p.sig).mean()) < MATCH


def make_pieces(shot: np.ndarray, out: np.ndarray, boxes) -> list[Piece]:
    h, w = shot.shape[:2]
    rgba = overlay_rgba(shot, out)
    g = gray(shot)
    pieces = []
    for x0, y0, x1, y1 in boxes:
        b = (max(0, x0 - PAD), max(0, y0 - PAD), min(w, x1 + PAD), min(h, y1 + PAD))
        patch = rgba[b[1]:b[3], b[0]:b[2]].copy()
        if patch[:, :, 3].any():
            pieces.append(Piece(b, patch, _sig(g, b)))
    return pieces


class WindowWatcher:
    """emit(モニター番号, (RGBA の ndarray, x, y) または None) で重ねる絵を渡す。x, y はモニター内の物理ピクセル。"""

    def __init__(self, translator, monitors: list[dict], emit, log=None, dump_dir=None):
        self.translator = translator
        self.dump_dir = dump_dir         # 確認用: 重ねた絵と画面を合成して保存する（重ねた絵はスクショに映らないため）
        self._last_dump = 0.0
        self._cur_shot = None
        self.monitors = monitors
        self.emit = emit
        self.log = log or (lambda *a: None)
        self.enabled = True
        self.stop = False
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.gen = 0                     # ウィンドウが替わるたびに増える（古い処理結果を捨てる）
        self._reset_all()

    def _reset_all(self):
        with getattr(self, "lock", threading.Lock()):
            self.key = None              # (hwnd, rect)
            self.mon = None
            self.region = None
            self.prev_g = None           # 前回の灰色の画面
            self.events: deque = deque()   # (時刻, 変わったマス目)。スクロールしていない時の変化だけ
            self.dyn = None              # 変わり続けるマス目
            self.pending = None          # 前に処理してから変わったマス目
            self.pieces: list[Piece] = []
            self.dirty = True            # 前に処理してから、スクロール以外の変化があった
            self.latest = None           # (画面, 灰色)
            self.inbox: list = []        # 処理スレッドから届いた (画面の灰色, 切れ端, 最終か)
            self.shown_any = False

    def clear(self):
        with self.lock:
            self.pieces = []
            self.dirty = True
        if self.mon is not None:
            self.emit(self.mon, None)
            self.shown_any = False

    # ---- 表示スレッド ----
    def _compose(self, shape):
        if not self.pieces:
            if self.shown_any:
                self.emit(self.mon, None)
                self.shown_any = False
            return
        canvas = np.zeros((shape[0], shape[1], 4), np.uint8)
        for p in self.pieces:
            x0, y0, x1, y1 = p.box
            a = p.rgba[:, :, 3:] > 0
            np.copyto(canvas[y0:y1, x0:x1], p.rgba, where=a)
        m = self.monitors[self.mon]
        self.emit(self.mon, (canvas, self.key[1][0] - m["left"], self.key[1][1] - m["top"]))
        self.shown_any = True
        if self.dump_dir and self._cur_shot is not None and time.perf_counter() - self._last_dump > 0.2:
            self._last_dump = time.perf_counter()
            a = canvas[:, :, 3:] > 0
            img = np.where(a, canvas[:, :, :3], self._cur_shot)
            Image.fromarray(img.astype(np.uint8)).save(f"{self.dump_dir}/dump_{time.time():.2f}.png")

    def _place(self, pieces, src_g, g) -> list[Piece]:
        """別の時点の画面（src_g）で作った切れ端を、今の画面 g の上に置き直す。合わないものは捨てる。"""
        if not pieces:
            return []
        dy = 0 if src_g is None or src_g.shape != g.shape else vertical_shift(row_profile(src_g), row_profile(g))
        out = []
        for p in pieces:
            if _matches(g, p, self.dyn):
                out.append(p)
            elif dy and _matches(g, q := p.moved(dy), self.dyn):
                out.append(q)
        return out

    def display_step(self, grab):
        tgt = foreground_rect(self.monitors)
        if tgt == "self":
            return                                     # このアプリのメニューを開いている間などは何もしない
        if tgt is None:
            if self.key is not None:
                self.clear()
                self._reset_all()
            return
        hwnd, k, rect = tgt
        if (hwnd, rect) != self.key:                   # 別のウィンドウに切り替わった・動かした・大きさを変えた
            self.clear()
            self._reset_all()
            with self.lock:
                self.key, self.mon = (hwnd, rect), k
                self.region = {"left": rect[0], "top": rect[1], "width": rect[2] - rect[0], "height": rect[3] - rect[1]}
                self.gen += 1
        shot = grab(self.region)
        self._cur_shot = shot
        g = gray(shot)
        changed = False
        with self.lock:
            inbox, self.inbox = self.inbox, []
        for gen, src_g, pieces, final in inbox:        # 処理スレッドの結果を、今の画面に合わせて置く
            if gen != self.gen:
                continue
            new = self._place(pieces, src_g, g)
            boxes = [p.box for p in new]
            # 新しい切れ端と重なる古い切れ端は差し替え。最終結果なら、新しい結果に含まれない古い切れ端も消す
            old = [] if final else [p for p in self.pieces if not any(_overlap(p.box, b) for b in boxes)]
            self.pieces = old + new
            changed = True
        now = time.perf_counter()
        if self.prev_g is not None and self.prev_g.shape == g.shape:
            raw = np.abs(g[::4, ::4] - self.prev_g[::4, ::4]) > PIX_DIFF
            if raw.any():
                dy = vertical_shift(row_profile(self.prev_g), row_profile(g))
                # スクロールで説明できる変化を除いた、本当の変化
                shifted = np.roll(self.prev_g, dy, axis=0) if dy else self.prev_g
                res = np.abs(g[::4, ::4] - shifted[::4, ::4]) > PIX_DIFF
                if dy > 0:
                    res[:(dy + 3) // 4] = True        # 新しく見えてきた部分
                elif dy < 0:
                    res[res.shape[0] + dy // 4 - 1:] = True
                tiles = _to_tiles(res, g.shape)
                if dy == 0:                            # 動画などは、スクロールしていない時の変化で見分ける
                    self.events.append((now, tiles))
                self.pending = tiles if self.pending is None else (self.pending | tiles)
                # 切れ端を付いていかせる・下が変わったものは消す
                before = len(self.pieces)
                kept = []
                for p in self.pieces:
                    if dy and _matches(g, q := p.moved(dy), self.dyn):
                        kept.append(q)
                    elif _matches(g, p, self.dyn):
                        kept.append(p)
                self.pieces = kept
                if dy or len(kept) != before:
                    self.log(f"move dy={dy} pieces {before}->{len(kept)}")
                changed = changed or dy != 0 or len(kept) != before
        # 変わり続ける場所: 直近 2 秒で 3 回以上変わり、0.6 秒以内にも変わったマス目
        while self.events and now - self.events[0][0] > 2.0:
            self.events.popleft()
        if len(self.events) >= 3:
            recent = [t for ts, t in self.events if now - ts < 0.6]
            self.dyn = (np.sum([t for _, t in self.events], axis=0) >= 3) & np.any(recent, axis=0) if recent else None
        else:
            self.dyn = None
        if self.pending is not None and (self.pending & ~self.dyn if self.dyn is not None else self.pending).any():
            with self.lock:
                self.dirty = True
        self.prev_g = g
        with self.lock:
            self.latest = (shot, g, self.gen)
        if self.dirty:
            self.wake.set()
        if changed:
            self._compose(g.shape)

    # ---- 処理スレッド ----
    def work_loop(self):
        while not self.stop:
            self.wake.wait(0.5)
            self.wake.clear()
            if self.stop or not self.enabled:
                continue
            with self.lock:
                if not self.dirty or self.latest is None:
                    continue
                shot, g, gen = self.latest
                self.dirty = False
                self.pending = None
            self._process(shot, g, gen)

    def _process(self, shot, g, gen):
        t0 = time.perf_counter()

        def partial(img, boxes):
            if self.stop or not self.enabled:
                raise RuntimeError("止めた")
            self._deliver(gen, g, make_pieces(shot, np.asarray(img), boxes), False)

        try:
            res = process(Image.fromarray(shot), self.translator, on_partial=partial)
        except Exception as e:                         # 翻訳サーバーが落ちている等
            print("処理エラー:", type(e).__name__, e, file=sys.stderr)
            return
        pieces = make_pieces(shot, np.asarray(res.image), shown_boxes(res.blocks, res.translations))
        self._deliver(gen, g, pieces, True)
        self.log(f"{time.perf_counter() - t0:.2f}s blocks={len(res.blocks)} shown={len(pieces)} "
                 + " ".join(f"{k}={v:.2f}" for k, v in res.timings.items()))

    def _deliver(self, gen, g, pieces, final):
        with self.lock:
            self.inbox.append((gen, g, pieces, final))

    def run(self, interval: float = 0.06):
        import mss
        threading.Thread(target=self.work_loop, daemon=True).start()
        with mss.mss() as sct:
            grab = lambda r: np.asarray(sct.grab(r))[:, :, :3][:, :, ::-1]  # noqa: E731
            while not self.stop:
                t = time.perf_counter()
                if self.enabled:
                    try:
                        self.display_step(grab)
                    except Exception as e:             # 見張りが止まらないように
                        print("見張りエラー:", type(e).__name__, e, file=sys.stderr)
                time.sleep(max(0.0, interval - (time.perf_counter() - t)))


def _overlap(a, b) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _to_tiles(m: np.ndarray, shape) -> np.ndarray:
    """4 ピクセルおきの変化マップを 16px のマス目にまとめる。"""
    th, tw = shape[0] // TILE, shape[1] // TILE
    m = m[:th * 4, :tw * 4]
    if m.shape != (th * 4, tw * 4):
        m = np.pad(m, ((0, th * 4 - m.shape[0]), (0, tw * 4 - m.shape[1])))
    return m.reshape(th, 4, tw, 4).any(axis=(1, 3))
