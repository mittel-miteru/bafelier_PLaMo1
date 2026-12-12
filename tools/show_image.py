"""確認用: 画像を枠なしウィンドウで画面の左上 (x, y) に表示する。 python tools/show_image.py 画像 x y 秒"""
import ctypes
import sys

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication, QLabel

ctypes.windll.shcore.SetProcessDpiAwareness(2)
app = QApplication(sys.argv)
lab = QLabel()
pix = QPixmap(sys.argv[1])
pix.setDevicePixelRatio(app.primaryScreen().devicePixelRatio())
lab.setPixmap(pix)
lab.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
dpr = app.primaryScreen().devicePixelRatio()
lab.move(int(int(sys.argv[2]) / dpr), int(int(sys.argv[3]) / dpr))
lab.show()
QTimer.singleShot(int(float(sys.argv[4]) * 1000), app.quit)
app.exec()
