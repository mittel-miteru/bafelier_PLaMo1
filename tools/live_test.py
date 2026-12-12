"""常駐アプリを実際に動かして、見張りの動きを記録で確かめる。
テスト画像を手前に出す → 起動 → 8 秒後に画像の一部を変える（別のウィンドウを上に重ねる）→ 記録を表示。"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
py = sys.executable
show = subprocess.Popen([py, str(ROOT / "tools/show_image.py"), str(ROOT / "testdata/settings.png"), "200", "150", "60"])
time.sleep(2)
app = subprocess.Popen([py, "-W", "ignore", "-u", "-m", "ot.app", "--verbose", *sys.argv[1:]], cwd=ROOT,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
time.sleep(10)
print("--- 10s: 小さな画像を上に重ねる（手前のウィンドウが変わる）")
small = subprocess.Popen([py, str(ROOT / "tools/show_image.py"), str(ROOT / "testdata/game.png"), "260", "300", "8"])
time.sleep(8)
print("--- 18s: 小さな画像が消えて、元のウィンドウに戻る")
time.sleep(8)
app.terminate()
try:
    out, _ = app.communicate(timeout=10)
except subprocess.TimeoutExpired:
    app.kill()
    out, _ = app.communicate()
show.kill()
small.kill()
print(out)
