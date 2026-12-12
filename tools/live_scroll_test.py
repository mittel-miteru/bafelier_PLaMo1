"""常駐アプリを実際に動かし、スクロールしたときの動きを撮って確かめる。
YouTube のスクショを 1400x700 の窓に出し、起動 → 訳が出たら 130px 下へスクロール → 少しして撮る。
撮った絵は out/live_scroll_*.png、アプリの記録は画面に出す。"""
import subprocess
import sys
import time
from pathlib import Path

import mss
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
py = sys.executable
X, Y, W, H = 100, 80, 1400, 700
view = subprocess.Popen([py, str(ROOT / "tools/scroll_image.py"), str(ROOT / "testdata/real_youtube.png"),
                         str(X), str(Y), str(W), str(H), "40", "14:130", "20:200"])
time.sleep(1.5)
t0 = time.time()
app = subprocess.Popen([py, "-W", "ignore", "-u", "-m", "ot.app", "--verbose", "--dump", str(ROOT / "out" / "dump"), *sys.argv[1:]], cwd=ROOT,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
(ROOT / "out" / "dump").mkdir(exist_ok=True)
for f in (ROOT / "out" / "dump").glob("*.png"):
    f.unlink()
box = {"left": X, "top": Y, "width": W, "height": H}
try:
    with mss.mss() as sct:
        for t in (10.0, 13.0, 14.15, 14.5, 15.0, 16.5, 20.4, 22.0, 26.0):
            time.sleep(max(0, t0 - 1.5 + t - time.time()))
            Image.fromarray(np.asarray(sct.grab(box))[:, :, :3][:, :, ::-1]).save(ROOT / f"out/live_scroll_{t:05.2f}.png")
finally:
    app.terminate()
    try:
        out, _ = app.communicate(timeout=10)
    except subprocess.TimeoutExpired:
        app.kill()
        out, _ = app.communicate()
    view.kill()
print("\n".join(l for l in out.splitlines() if not l.startswith("show ")))
