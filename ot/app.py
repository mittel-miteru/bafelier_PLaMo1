"""常駐アプリ: キーを押すと、手前のウィンドウの英語を日本語に置き換えた絵を、画面の上に透明なウィンドウで重ねる。

- Ctrl+Alt+T で翻訳。もう一度押すか、下の画面が動いたら（スクロール・ウィンドウの切り替えなど）消える
- 重ねるウィンドウは「キャプチャに映らない」設定にして、画面が動いたかを見るときに自分の訳が映らないようにする
- クリックは下のアプリに素通し（WS_EX_TRANSPARENT）
- トレイアイコンから終了
使い方: python -m ot.app（翻訳サーバーを自動で起動）/ --url で既存サーバー / --stub で試作用の対訳表
- モニターが複数あれば、それぞれに重ねる
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import sys
import threading
import time
from pathlib import Path

import mss
import numpy as np
from PIL import Image
from PySide6.QtCore import QObject, QRect, Qt, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon, QWidget

from .pipeline import process
from .memory import TranslationMemory
from .server import RES
from .server import ROOT as APP_ROOT
from .server import LlamaServer
from .translate import LocalLLMTranslator, StubTranslator, make_translator
from .oneshot import OneShot
from .watch import overlay_rgba

user32 = ctypes.windll.user32
WDA_EXCLUDEFROMCAPTURE = 0x11
GWL_EXSTYLE = -20
WS_EX_LAYERED, WS_EX_TRANSPARENT, WS_EX_TOOLWINDOW, WS_EX_NOACTIVATE = 0x80000, 0x20, 0x80, 0x08000000
HOTKEY_ID, MOD_CONTROL, MOD_ALT, VK_T, WM_HOTKEY = 1, 0x2, 0x1, 0x54, 0x0312
ROOT = RES          # 一緒に配る読み取り専用のもの（licenses・testdata）の場所


class Overlay(QWidget):
    def __init__(self, geo: QRect, exclude: bool = True):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool | Qt.WindowTransparentForInput)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setGeometry(geo)
        self.pix: QPixmap | None = None
        self.pos_xy = (0.0, 0.0)
        self.show()
        hwnd = int(self.winId())
        ex = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        user32.SetWindowLongW(hwnd, GWL_EXSTYLE, ex | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE)
        if exclude and not user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE):
            print("警告: キャプチャ除外を設定できませんでした（Windows 10 2004 以降が必要）", file=sys.stderr)

    def set_image(self, item):
        """item = (QImage, x, y)（モニター内の物理ピクセル位置）または None（消す）。"""
        if item is None:
            self.pix = None
        else:
            img, x, y = item
            self.pix = QPixmap.fromImage(img)
            dpr = self.devicePixelRatioF()
            self.pix.setDevicePixelRatio(dpr)
            self.pos_xy = (x / dpr, y / dpr)
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setCompositionMode(QPainter.CompositionMode_Source)
        p.fillRect(self.rect(), QColor(0, 0, 0, 0))
        if self.pix is not None:
            p.drawPixmap(int(round(self.pos_xy[0])), int(round(self.pos_xy[1])), self.pix)


class Bridge(QObject):
    toggle = Signal()           # ホットキーのスレッドから GUI スレッドへ


class Worker(QObject):
    """キーを押したときの 1 回の翻訳（ot/oneshot.py）を動かし、重ねる絵を GUI スレッドへ渡す。"""
    ready = Signal(int, object)  # (モニター番号, (QImage, x, y) または None)

    def __init__(self, translator, monitors: list[dict], verbose: bool = False, dump_dir=None):
        super().__init__()
        self.monitors = monitors
        self.shot = OneShot(translator, monitors, self._emit, log=print if verbose else None, dump_dir=dump_dir)
        self.translator = translator

    def _emit(self, k, item):
        if item is None:
            self.ready.emit(k, None)
        else:
            rgba, x, y = item
            self.ready.emit(k, (to_qimage(rgba), x, y))

    def trigger(self):
        self.shot.trigger()

    def clear(self):
        self.shot.clear()
        for k in range(len(self.monitors)):
            self.ready.emit(k, None)


def to_qimage(rgba: np.ndarray) -> QImage:
    rgba = np.ascontiguousarray(rgba)
    h, w = rgba.shape[:2]
    return QImage(rgba.tobytes(), w, h, 4 * w, QImage.Format_RGBA8888).copy()

def _warm_ocr(device: str = "auto"):
    """OCR モデルを先に読み込んでおく（最初の画面で 0.6 秒ほど待たされないように）。"""
    from . import ocr as _ocr
    from . import ppocr
    if ppocr.available() and not _ocr.USE_WINDOWS_OCR:
        ppocr.shared(device).read(Image.new("RGB", (320, 64), "white"))
        print("OCR の装置:", ppocr.gpu_label())
        print("OCR: PP-OCRv6（検出 small・認識 medium）")
    else:
        print("OCR: Windows OCR")


ABOUT = """bafelier_PLaMo1（画面置き換え翻訳）
このアプリのコード: MIT ライセンス

Built with PLaMo
翻訳モデル: {model}
（PLaMo 3 Translate は Preferred Networks のモデルで、PLaMo コミュニティライセンスに従って使っています）

ほかに使っている主なもの:
・文字の読み取り: PP-OCRv6（PaddlePaddle、Apache-2.0）
・文字の塗り分け: Hi-SAM（Apache-2.0）／ Segment Anything（Meta、Apache-2.0）
・消し跡の補完: LaMa（Samsung Research、Apache-2.0）／ MI-GAN（Picsart AI Research、MIT）
・改行の位置: BudouX（Google、Apache-2.0）
・フォント: Noto Sans JP・Noto Serif JP・Dela Gothic One・M PLUS Rounded 1c・Klee One・Yusei Magic（SIL OFL 1.1）
・翻訳サーバー: llama.cpp（MIT）

ライセンスの一覧と全文: {notices}"""


def consent_dialog(text: str) -> bool:
    """PLaMo コミュニティライセンスの全文を見せて、同意してもらう画面。同意すれば True。"""
    from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QTextBrowser, QVBoxLayout
    from . import assets
    d = QDialog()
    d.setWindowTitle("bafelier_PLaMo1 — PLaMo コミュニティライセンスへの同意")
    d.resize(760, 640)
    lay = QVBoxLayout(d)
    note = QLabel(assets.CONSENT_NOTE.replace(assets.PLAMO_REGISTER,
                                              f'<a href="{assets.PLAMO_REGISTER}">{assets.PLAMO_REGISTER}</a>')
                  .replace("\n", "<br>"))
    note.setWordWrap(True)
    note.setOpenExternalLinks(True)
    lay.addWidget(note)
    body = QTextBrowser()
    body.setPlainText(text)
    lay.addWidget(body)
    btn = QDialogButtonBox()
    agree = btn.addButton("同意する", QDialogButtonBox.AcceptRole)
    btn.addButton("同意しない", QDialogButtonBox.RejectRole)
    btn.accepted.connect(d.accept)
    btn.rejected.connect(d.reject)
    lay.addWidget(btn)
    agree.setDefault(False)
    return d.exec() == QDialog.Accepted


def show_about(server):
    from PySide6.QtWidgets import QMessageBox
    if server is not None and "plamo" in server.model.name.lower():
        model = "PLaMo 3 Translate 0.8B（" + server.model.name + "）"
    else:
        model = server.model.name if server is not None else "（翻訳サーバーなし）"
    QMessageBox.information(None, "このアプリについて",
                            ABOUT.format(model=model, notices=ROOT / "licenses" / "THIRD_PARTY_NOTICES.md"))


def match_screens(app, monitors: list[dict]):
    """mss のモニター（物理ピクセル）と Qt の画面を、左上の位置で対応づける。
    Qt は各画面の左上を物理座標のまま持つので、ここが一致する。"""
    screens = app.screens()
    out = []
    for i, mon in enumerate(monitors):
        hit = [s for s in screens if (s.geometry().x(), s.geometry().y()) == (mon["left"], mon["top"])]
        out.append(hit[0] if hit else screens[min(i, len(screens) - 1)])
    return out

def hotkey_thread(on_toggle):
    if not user32.RegisterHotKey(None, HOTKEY_ID, MOD_CONTROL | MOD_ALT, VK_T):
        print("Ctrl+Alt+T を登録できませんでした（他のアプリが使用中）", file=sys.stderr)
        return
    msg = wt.MSG()
    while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) != 0:
        if msg.message == WM_HOTKEY and msg.wParam == HOTKEY_ID:
            on_toggle()


def selftest(app, overlay, worker, out_path, region):
    """指定範囲だけ 1 回処理 → 重ねる → その範囲を撮って保存（範囲の外には触れない）。"""
    from PySide6.QtCore import QTimer
    x, y, w, h = region
    box = {"left": x, "top": y, "width": w, "height": h}
    mon = worker.monitors[0]
    with mss.mss() as sct:
        shot = np.asarray(sct.grab(box))[:, :, :3][:, :, ::-1].copy()
    t = time.perf_counter()
    first = []
    res = process(Image.fromarray(shot), worker.translator,
                  on_partial=lambda img, boxes: first.append(time.perf_counter() - t))
    print(f"process {time.perf_counter() - t:.2f}s, first partial {first[0] if first else None}, "
          f"partials={len(first)}, blocks={len(res.blocks)}", res.timings)
    overlay.set_image((to_qimage(overlay_rgba(shot, np.asarray(res.image))), x - mon["left"], y - mon["top"]))

    def grab():
        with mss.mss() as sct:
            Image.fromarray(np.asarray(sct.grab(box))[:, :, :3][:, :, ::-1]).save(out_path)
        app.quit()
    QTimer.singleShot(1500, grab)
    app.exec()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", help="自前で動かしている翻訳サーバーの URL（なければモデルを読んで自動で起動）")
    ap.add_argument("--model", help="使う GGUF（省略時は runtime/models の一番新しい 4bit）")
    ap.add_argument("--threads", type=int, default=0, help="翻訳に使う CPU スレッド数（0 = 自動）")
    ap.add_argument("--low-memory", action="store_true", help="省メモリ設定を強制（RAM 6GB 以下なら自動でオン）")
    ap.add_argument("--verbose", action="store_true", help="訳すたびに時間をコンソールに出す")
    ap.add_argument("--dump", help="確認用: 重ねた絵を画面と合成してこのフォルダに保存する")
    ap.add_argument("--capturable", action="store_true", help="確認用: 重ねた絵をスクショに映るようにする")
    ap.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto",
                    help="翻訳と OCR に使う装置。auto は CPU と GPU を一度測って速い方（結果は cache/device.json・ocr_device.json）")
    ap.add_argument("--windows-ocr", action="store_true", help="PP-OCRv6 ではなく Windows 標準の OCR を使う")
    ap.add_argument("--memory-gb", type=float, default=1.0, help="訳の記憶（cache/translations.sqlite）の上限 GB")
    ap.add_argument("--no-memory", action="store_true", help="訳の記憶をファイルに残さない")
    ap.add_argument("--stub", action="store_true", help="試作用の対訳表で動かす（モデル不要）")
    ap.add_argument("--no-picture", action="store_true",
                    help="写真の上の文字（サムネイルなど）を訳さない（Hi-SAM・LaMa を使わない。GPU がないときなど）")
    ap.add_argument("--selftest", help="確認用: 1 回だけ処理して重ねた画面をこのファイルに保存して終わる")
    ap.add_argument("--region", default="0,0,1000,700", help="selftest で処理する範囲 x,y,w,h")
    a = ap.parse_args()
    if a.windows_ocr:
        from . import ocr as _ocr
        _ocr.USE_WINDOWS_OCR = True
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
    app = QApplication(sys.argv)
    app.setWindowIcon(QIcon(str(Path(__file__).with_name("icon.png"))))
    app.setQuitOnLastWindowClosed(False)

    # 初回だけ: モデル・翻訳サーバー・フォントを、それぞれの公開元から取ってくる（ot/assets.py）。
    # 同意の画面はここ（画面のスレッド）で出し、取得と装置の測定は ot/startup.py が別のスレッドで回す。
    # 初回（取得や測定が要るとき）だけ、進み具合の小さな窓を出す
    from . import assets, startup
    groups = {"core", "gpu"} | (set() if a.no_picture else {"picture"})
    done_mark = APP_ROOT / "cache" / "setup_done.json"       # 初回の準備（取得・装置の測定）を最後まで済ませた印
    first = assets.needs_setup(groups) or not done_mark.exists()
    if not assets.consented():
        try:
            text = assets.plamo_license()
        except Exception as e:
            startup.show_error("PLaMo コミュニティライセンスの文を取ってこられませんでした。"
                               f"ネットにつながっているか確かめて、もう一度起動してください。\n\n{e}")
            return
        if not consent_dialog(text):
            print("PLaMo コミュニティライセンスに同意しなかったので、翻訳モデルを使いません")
            return
        assets.record_consent(text)

    def prepare():
        try:
            ok = assets.ensure(groups)
        except Exception as e:
            raise startup.SetupError("必要なファイルを取ってこられませんでした。ネットにつながっているか確かめて、"
                                     f"もう一度起動してください（途中まで取ったものは残ります）。\n\n{e}") from e
        if not ok:
            raise startup.SetupError("必要なファイルがそろいませんでした。ネットにつながっているか確かめて、"
                                     "もう一度起動してください。")
        server = None
        if a.stub:
            return None, StubTranslator(ROOT / "testdata" / "stub_ja.json")
        if a.url:
            return None, LocalLLMTranslator(a.url)
        try:
            server = LlamaServer(a.model, threads=a.threads or None, low_memory=True if a.low_memory else None,
                                 device=a.device).start()
            print("翻訳モデル:", ("PLaMo 3 Translate 0.8B / " if server.kind == "plamo" else "") + server.model.name, "/",
                  server.device_label)
            if server.kind == "plamo":
                print("Built with PLaMo（PLaMo コミュニティライセンス）")
            ocr_device = a.device
            if a.device == "auto" and not a.no_picture:
                from . import picture
                if picture.available() and picture.gpu_tight():
                    ocr_device = "cpu"        # GPU メモリが少ないので、GPU は写真の上の文字と翻訳に使う
            _warm_ocr(ocr_device)
            memory = None if a.no_memory else TranslationMemory(APP_ROOT / "cache" / "translations.sqlite",
                                                                 server.model.stem, int(a.memory_gb * (1 << 30)))
            if memory is not None:
                print(f"訳の記憶: {memory.count()} 件")
            if first and not a.no_picture:
                from . import picture
                print("文字の塗り分けの装置を確かめています…")
                picture.warm()                # 初回は装置の測定（数分）があるので、窓を出している間に済ませる
            tr = make_translator(server.url, server.kind, memory=memory, parallel=server.parallel)
            if first:
                done_mark.parent.mkdir(parents=True, exist_ok=True)
                done_mark.write_text(time.strftime('{"done": "%Y-%m-%d %H:%M:%S"}'), encoding="utf-8")
            return server, tr
        except Exception:
            if server:
                server.stop()
            raise

    try:
        server, tr = startup.run(prepare, show=first)
    except Exception:
        return
    try:
        with mss.mss() as sct:
            monitors = [dict(m) for m in sct.monitors[1:]]
        screens = match_screens(app, monitors)
        overlays = [Overlay(s.geometry(), exclude=not (a.selftest or a.capturable)) for s in screens]
        worker = Worker(tr, monitors, verbose=a.verbose, dump_dir=a.dump)
        if not a.no_picture:
            # 写真の上の文字用のモデル（Hi-SAM・LaMa）を裏で読んでおく（初回は準備の窓の間に済ませてある）
            from . import picture
            if not first:
                threading.Thread(target=picture.warm, daemon=True).start()
        else:
            from . import pipeline as _pl
            _pl.USE_PICTURE = False
        worker.ready.connect(lambda k, img: overlays[k].set_image(img))
        if a.selftest:
            return selftest(app, overlays[0], worker, a.selftest, [int(v) for v in a.region.split(",")])

        tray = QSystemTrayIcon(QIcon(str(Path(__file__).with_name("icon.png"))))
        menu = QMenu()
        about_act = QAction("このアプリについて（Built with PLaMo）")
        about_act.triggered.connect(lambda: show_about(server))
        quit_act = QAction("終了")
        quit_act.triggered.connect(app.quit)
        menu.addAction(about_act)
        menu.addSeparator()
        menu.addAction(quit_act)
        tray.setContextMenu(menu)
        tray.setToolTip("bafelier_PLaMo1 — 画面置き換え翻訳（Ctrl+Alt+T で翻訳、もう一度押すか画面が動くと消える）\nBuilt with PLaMo")
        tray.show()

        bridge = Bridge()
        bridge.toggle.connect(worker.trigger)
        threading.Thread(target=hotkey_thread, args=(bridge.toggle.emit,), daemon=True).start()
        print("Ctrl+Alt+T で手前のウィンドウを翻訳します（もう一度押すか、画面が動くと消えます）")
        rc = app.exec()
        worker.clear()
    finally:
        if server:
            server.stop()
        if getattr(tr, "memory", None) is not None:
            tr.memory.close()
    sys.exit(rc)


if __name__ == "__main__":
    main()