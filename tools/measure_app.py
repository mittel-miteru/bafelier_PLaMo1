"""常駐アプリを実際に動かして、アプリ本体と翻訳サーバーのメモリ（ピーク）を測る。
使い方: python tools/measure_app.py [秒数] [アプリへの追加引数...]"""
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
secs = float(sys.argv[1]) if len(sys.argv) > 1 else 25
show = subprocess.Popen([sys.executable, str(ROOT / "tools/show_image.py"), str(ROOT / "testdata/settings.png"), "100", "100",
                         str(int(secs) + 5)])
app = subprocess.Popen([sys.executable, "-W", "ignore", "-m", "ot.app", *sys.argv[2:]], cwd=ROOT)
peak = {"app_rss": 0, "app_private": 0, "srv_rss": 0, "srv_private": 0}
t = time.time()
try:
    pa = psutil.Process(app.pid)
    while time.time() - t < secs:
        # venv の python.exe は本物の python を子として起動するので、子も含めて数える
        kids = pa.children(recursive=True)
        pys = [pa] + [c for c in kids if "python" in c.name().lower()]
        mis = [p.memory_info() for p in pys]
        peak["app_rss"] = max(peak["app_rss"], sum(m.rss for m in mis))
        peak["app_private"] = max(peak["app_private"], sum(m.private for m in mis))
        for c in kids:
            if "llama-server" in c.name():
                m = c.memory_info()
                peak["srv_rss"] = max(peak["srv_rss"], m.rss)
                peak["srv_private"] = max(peak["srv_private"], m.private)
        time.sleep(0.3)
finally:
    for c in psutil.Process(app.pid).children(recursive=True):
        c.kill()
    psutil.wait_procs(psutil.Process(app.pid).children(recursive=True), timeout=5)
    app.kill()
    show.kill()
print({k: f"{v / 2**20:.0f} MB" for k, v in peak.items()})
print(f"合計（実メモリ）: {(peak['app_private'] + peak['srv_private']) / 2**20:.0f} MB / 作業セット: "
      f"{(peak['app_rss'] + peak['srv_rss']) / 2**20:.0f} MB")
