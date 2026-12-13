"""初回の準備（モデルなどの取得・装置の速さの測定）のあいだだけ出す、進み具合の小さな窓。

exe は黒い画面（コンソール）を出さないので、初回の数分のあいだ何も見えないと、動いていないように見える。
準備は別のスレッドで回し、その間に print された行と、ダウンロードの進み具合をこの窓に出す。
失敗したときは、理由を窓に出して「閉じる」を待つ。"""
from __future__ import annotations

import sys
import threading
import traceback

from PySide6.QtCore import QEventLoop, QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import QLabel, QProgressBar, QPushButton, QVBoxLayout, QWidget

TITLE = "bafelier_PLaMo1 — 初回の準備"
INTRO = ("初回の準備をしています。終わるまで数分かかります。\n"
         "翻訳モデルなど（約 1.4GB）をそれぞれの公開元から取ってきて、このパソコンで速く動く装置を測ります。\n"
         "この窓は閉じずにお待ちください。")


class _Bridge(QObject):
    line = Signal(str)
    percent = Signal(int)           # 0〜100。-1 は「進み具合の分からない作業中」
    finished = Signal()


class _Tee:
    """print をこれまでの出力先（コンソールがあれば）に書きつつ、1 行ずつ窓へ送る。"""

    def __init__(self, orig, bridge: _Bridge):
        self.orig, self.bridge, self.buf = orig, bridge, ""

    def write(self, s: str) -> int:
        if self.orig is not None:
            try:
                self.orig.write(s)
            except Exception:
                pass
        self.buf += s
        while "\n" in self.buf:
            ln, self.buf = self.buf.split("\n", 1)
            if ln.strip():
                self.bridge.line.emit(ln.strip())
        return len(s)

    def flush(self):
        if self.orig is not None:
            try:
                self.orig.flush()
            except Exception:
                pass


class ProgressWindow(QWidget):
    def __init__(self):
        super().__init__(None, Qt.Window | Qt.WindowTitleHint | Qt.CustomizeWindowHint)   # ×ボタンなし
        self.setWindowTitle(TITLE)
        self.setMinimumWidth(560)
        lay = QVBoxLayout(self)
        self.intro = QLabel(INTRO)
        self.intro.setWordWrap(True)
        lay.addWidget(self.intro)
        self.status = QLabel("準備を始めます…")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        lay.addWidget(self.bar)
        self.close_btn = QPushButton("閉じる")
        self.close_btn.hide()
        self.close_btn.clicked.connect(self.close)
        lay.addWidget(self.close_btn)
        self.closed = False

    def on_line(self, s: str):
        if s.lstrip().endswith("MB）") and "%" in s:
            return                                   # ダウンロードの「NN%」の行は進み具合の棒で見せる
        self.status.setText(s)
        if self.bar.maximum() != 0 and not s.startswith("取得中"):
            self.bar.setRange(0, 0)                  # ダウンロード以外の作業中は、動き続ける棒にする

    def on_percent(self, p: int):
        if p < 0:
            self.bar.setRange(0, 0)
        else:
            self.bar.setRange(0, 100)
            self.bar.setValue(p)

    def fail(self, msg: str):
        self.setWindowTitle("bafelier_PLaMo1 — 準備できませんでした")
        self.status.setText(msg)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.intro.hide()
        self.bar.hide()
        self.close_btn.show()
        self.adjustSize()

    def closeEvent(self, e):
        self.closed = True
        super().closeEvent(e)


def run(fn, show: bool):
    """fn() を別のスレッドで回し、終わるまで窓を動かし続ける（show のときだけ窓を出す）。
    fn の戻り値を返す。失敗したら窓に理由を出して閉じられるのを待ち、例外をそのまま上げる。"""
    from . import assets
    bridge = _Bridge()
    win = ProgressWindow() if show else None
    old_out, old_err, old_hook = sys.stdout, sys.stderr, assets.PROGRESS
    if win is not None:
        bridge.line.connect(win.on_line)
        bridge.percent.connect(win.on_percent)
        sys.stdout, sys.stderr = _Tee(old_out, bridge), _Tee(old_err, bridge)
        last = [-2]

        def hook(label, got, total):
            p = got * 100 // total if total else -1
            if p != last[0]:
                last[0] = p
                bridge.percent.emit(p)
        assets.PROGRESS = hook
        win.show()

    box: dict = {}
    loop = QEventLoop()
    bridge.finished.connect(loop.quit)

    def work():
        try:
            box["result"] = fn()
        except BaseException as e:            # noqa: BLE001  窓に出してから上げ直す
            box["error"] = e
            box["trace"] = traceback.format_exc()
        finally:
            bridge.finished.emit()

    threading.Thread(target=work, daemon=True).start()
    loop.exec()
    sys.stdout, sys.stderr, assets.PROGRESS = old_out, old_err, old_hook

    if "error" in box:
        e = box["error"]
        msg = str(e) if isinstance(e, SetupError) else f"思わぬエラーで止まりました。\n\n{box['trace']}"
        show_error(msg, win)
        raise e
    if win is not None:
        win.status.setText("準備ができました。Ctrl+Alt+T で、手前のウィンドウを翻訳します。")
        win.bar.setRange(0, 100)
        win.bar.setValue(100)
        QTimer.singleShot(4000, win.close)
        run.window = win                         # 消えるまで持っておく
    return box.get("result")


class SetupError(RuntimeError):
    """使う人に見せる理由つきの失敗（ネットにつながらない など）。"""


def show_error(msg: str, win: ProgressWindow | None = None) -> None:
    """失敗の理由を見せて、閉じられるまで待つ。"""
    if sys.stderr is not None:
        print(msg, file=sys.stderr)
    if win is None:
        win = ProgressWindow()
    win.fail(msg)
    win.show()
    loop = QEventLoop()
    win.close_btn.clicked.connect(loop.quit)
    loop.exec()
