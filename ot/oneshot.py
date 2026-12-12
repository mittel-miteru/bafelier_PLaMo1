"""キーを押したときだけ、手前のウィンドウを 1 回訳して重ねる（常駐アプリの中身）。

- trigger(): 何も出ていなければ、手前のウィンドウを撮って訳し始める。訳せたブロックから順に重ねる。
  訳している途中か、訳を出している最中なら、止めて全部消す（もう一度押すと消える）。
- 訳はブロックごとの「切れ端」で持つ。出している間は画面を見張り、切れ端ごとに、その下の画面が
  元の画面から 40% 以上変わったら、その切れ端だけ消す（ほかの訳は残る）。全部消えたら終わり。
- 手前のウィンドウが切り替わった・動いた・大きさが変わったときは全部消す。
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import mss
import numpy as np
from PIL import Image

from .pipeline import process, shown_boxes
from .watch import foreground_rect, overlay_rgba

CHECK_EVERY = 0.12      # 画面が変わったかを見る間隔（秒）
PIX_DIFF = 18           # 灰色の画素がこれ以上違えば「変わった画素」
PIECE_CHANGED = 0.40    # 切れ端の下の画素のこの割合以上が変わったら、その切れ端を消す
PAD = 6                 # 切れ端はブロックの枠より少し大きく切る（字の縁・縁取りまで覆う）


class Cancelled(Exception):
    pass


@dataclass
class Piece:
    box: tuple[int, int, int, int]     # ウィンドウ内の位置
    rgba: np.ndarray


def _gray(arr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.int16)


def make_pieces(shot: np.ndarray, out: np.ndarray, boxes) -> list[Piece]:
    h, w = shot.shape[:2]
    rgba = overlay_rgba(shot, out)
    pieces = []
    for x0, y0, x1, y1 in boxes:
        b = (max(0, int(x0) - PAD), max(0, int(y0) - PAD), min(w, int(x1) + PAD), min(h, int(y1) + PAD))
        patch = rgba[b[1]:b[3], b[0]:b[2]]
        if b[2] > b[0] and b[3] > b[1] and patch[:, :, 3].any():
            pieces.append(Piece(b, patch.copy()))
    return pieces


def compose(pieces: list[Piece], shape) -> np.ndarray:
    out = np.zeros((shape[0], shape[1], 4), np.uint8)
    for p in pieces:
        x0, y0, x1, y1 = p.box
        a = p.rgba[:, :, 3:] > 0
        out[y0:y1, x0:x1] = np.where(a, p.rgba, out[y0:y1, x0:x1])
    return out


def _ink(g: np.ndarray) -> np.ndarray:
    """枠の中の文字らしい画素（背景＝一番多い明るさから離れた画素）。"""
    bg = np.median(g)
    return cv2.dilate((np.abs(g - bg) > PIX_DIFF).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def still_there(pieces: list[Piece], base: np.ndarray, now: np.ndarray) -> list[Piece]:
    """下の文字が 40% 以上変わった切れ端を除く。
    数えるのは、元か今のどちらかで文字がある画素だけ（枠の中の何もない背景は数えない。
    背景を数えると、スクロールして別の文字が来ても「6 割は同じ」になって消えないため）。"""
    keep = []
    for p in pieces:
        x0, y0, x1, y1 = p.box
        b, n = base[y0:y1, x0:x1], now[y0:y1, x0:x1]
        look = _ink(b) | _ink(n)
        if not look.any():
            look = np.ones_like(look)
        d = (np.abs(n - b) > PIX_DIFF)[look]
        if float(d.mean()) < PIECE_CHANGED:
            keep.append(p)
    return keep


class OneShot:
    """emit(モニター番号, (RGBA, x, y) または None)。x, y はモニター内の物理ピクセル。"""

    def __init__(self, translator, monitors: list[dict], emit, log=None, dump_dir=None):
        self.translator = translator
        self.monitors = monitors
        self.emit = emit
        self.log = log or (lambda *a: None)
        self.dump_dir = dump_dir
        self.lock = threading.Lock()
        self.run_id = 0            # 押すたびに増える。古い処理は自分の番号が古くなったら止まる
        self.active = False        # 訳している途中、または訳を出している最中
        self.shown_k = None

    # ---- キーが押された ----
    def trigger(self):
        with self.lock:
            self.run_id += 1
            if self.active:
                self.active = False
                self._clear()
                self.log("消しました")
                return
            self.active = True
            rid = self.run_id
        threading.Thread(target=self._run, args=(rid,), daemon=True).start()

    def clear(self):
        with self.lock:
            self.run_id += 1
            self.active = False
            self._clear()

    def _clear(self):
        if self.shown_k is not None:
            self.emit(self.shown_k, None)
            self.shown_k = None

    def _alive(self, rid) -> bool:
        return self.run_id == rid and self.active

    # ---- 1 回分 ----
    def _run(self, rid):
        try:
            self._run1(rid)
        except Cancelled:
            pass
        except Exception as e:                    # 何があってもアプリは落とさない
            import traceback
            self.log("翻訳エラー:", type(e).__name__, e)
            traceback.print_exc()
        finally:
            with self.lock:
                if self.run_id == rid and self.active:
                    self.active = False
                    self._clear()

    def _grab(self, sct, box) -> np.ndarray:
        return np.asarray(sct.grab(box))[:, :, :3][:, :, ::-1].copy()

    def _run1(self, rid):
        fg = foreground_rect(self.monitors)
        if not fg or fg == "self":
            self.log("訳せるウィンドウがありません")
            return
        hwnd, k, (l, t, r, b) = fg
        mon = self.monitors[k]
        box = {"left": l, "top": t, "width": r - l, "height": b - t}
        ox, oy = l - mon["left"], t - mon["top"]
        with mss.mss() as sct:
            shot = self._grab(sct, box)
            base = _gray(shot)
            state = {"pieces": [], "last": time.perf_counter()}

            def now_gray():
                if foreground_rect(self.monitors) != fg:
                    self.log("ウィンドウが切り替わった・動いたので消しました")
                    raise Cancelled
                g = _gray(self._grab(sct, box))
                if g.shape != base.shape:
                    raise Cancelled
                return g

            def show(pieces: list[Piece]):
                with self.lock:
                    if not self._alive(rid):
                        raise Cancelled
                    if pieces:
                        self.emit(k, (compose(pieces, shot.shape), ox, oy))
                        self.shown_k = k
                    else:
                        self._clear()
                state["pieces"] = pieces

            def refresh(out: np.ndarray, boxes):
                """作り直した切れ端のうち、下の画面が変わっていないものだけを出す。"""
                pieces = make_pieces(shot, out, boxes)
                show(still_there(pieces, base, now_gray()))

            def on_partial(img, boxes):
                if not self._alive(rid):
                    raise Cancelled
                if time.perf_counter() - state["last"] > CHECK_EVERY:
                    state["last"] = time.perf_counter()
                    refresh(np.asarray(img), boxes)

            s = time.perf_counter()
            res = process(Image.fromarray(shot), self.translator, on_partial=on_partial)
            if not self._alive(rid):
                raise Cancelled
            refresh(np.asarray(res.image), res.shown if res.shown is not None else shown_boxes(res.blocks, res.translations))
            self.log(f"訳しました {time.perf_counter() - s:.2f}秒 / ブロック {len(res.blocks)} / 出した訳 {len(state['pieces'])}",
                     res.timings)
            if self.dump_dir:
                from pathlib import Path
                Path(self.dump_dir).mkdir(parents=True, exist_ok=True)
                stamp = int(time.time())
                res.image.save(Path(self.dump_dir) / f"oneshot_{stamp}.png")
                Image.fromarray(shot).save(Path(self.dump_dir) / f"oneshot_{stamp}_src.png")   # 撮った元の画面

            # 出している間、切れ端ごとに下の画面を見て、変わったものだけ消す
            while self._alive(rid) and state["pieces"]:
                time.sleep(CHECK_EVERY)
                if not self._alive(rid):
                    break
                keep = still_there(state["pieces"], base, now_gray())
                if len(keep) != len(state["pieces"]):
                    self.log(f"下が変わった訳を {len(state['pieces']) - len(keep)} 個消しました（残り {len(keep)}）")
                    show(keep)
            if not state["pieces"]:
                self.log("訳が全部消えました")
