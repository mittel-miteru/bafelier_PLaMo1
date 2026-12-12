"""確認用: 縦長の画像の一部を枠なしウィンドウに表示し、決まった時刻にスクロールする。
python tools/scroll_image.py 画像 x y 幅 高さ 秒 [時刻:量 ...]   例: 6:130 9:-60（6 秒後に 130px 下へ）
1 回のスクロールは 0.3 秒かけて少しずつ動かす（本物のスクロールに近づけるため）。"""
import ctypes
import sys

from PySide6.QtCore import QRect, Qt, QTimer
from PySide6.QtGui import QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QWidget

ctypes.windll.shcore.SetProcessDpiAwareness(2)
app = QApplication(sys.argv)
dpr = app.primaryScreen().devicePixelRatio()
pix = QPixmap(sys.argv[1])
x, y, w, h = map(int, sys.argv[2:6])
sec = float(sys.argv[6])
plan = [(float(a), int(b)) for a, b in (s.split(":") for s in sys.argv[7:])]


class View(QWidget):
    def __init__(self):
        super().__init__()
        self.off = 0
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setGeometry(int(x / dpr), int(y / dpr), int(w / dpr), int(h / dpr))

    def paintEvent(self, _):
        p = QPainter(self)
        p.drawPixmap(self.rect(), pix, QRect(0, self.off, w, h))


v = View()
v.show()
for t, amount in plan:
    steps = 6
    for i in range(steps):
        part = amount // steps + (amount % steps if i == steps - 1 else 0)
        QTimer.singleShot(int((t + i * 0.05) * 1000), lambda d=part: (setattr(v, "off", v.off + d), v.update()))
QTimer.singleShot(int(sec * 1000), app.quit)
app.exec()
