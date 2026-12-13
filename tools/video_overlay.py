"""録画にあとから訳を重ねる（アプリの訳は録画に映らないので、同じ動きをあとから再現する）。

  python tools/video_overlay.py 入力.mp4 出力.mp4 32 2:58 ...
指定した時刻にキーを押したのと同じに動かす: その瞬間の画面を訳し、訳し終わるまでの時間（実際に計った時間）の後に
訳を出す。出している間は、アプリと同じく切れ端ごとに下の画面を見張り、4 割変わった切れ端から消す（ot/oneshot.py）。
音はそのまま写す。ffmpeg は環境変数 FFMPEG か PATH のものを使う。
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from ot import picture, ppocr  # noqa: E402
from ot.oneshot import CHECK_EVERY, _gray, compose, make_pieces, still_there  # noqa: E402
from ot.pipeline import process  # noqa: E402
from ot.server import LlamaServer  # noqa: E402
from ot.translate import make_translator  # noqa: E402

FPS = 60


def secs(s: str) -> float:
    p = [float(v) for v in s.split(":")]
    return p[0] * 60 + p[1] if len(p) == 2 else p[0]


def frame_at(ff: str, src: str, t: float, w: int, h: int) -> np.ndarray:
    raw = subprocess.run([ff, "-v", "error", "-i", src, "-ss", f"{t:.3f}", "-frames:v", "1", "-vf", f"fps={FPS}",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw[:w * h * 3], np.uint8).reshape(h, w, 3).copy()


def main():
    src, dst, *times = sys.argv[1:]
    ff = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    probe = subprocess.run([ff, "-hide_banner", "-i", src], capture_output=True, text=True).stderr
    import re
    w, h = map(int, re.search(r"Video:.*?(\d{3,5})x(\d{3,5})", probe).groups())

    ppocr.shared("cpu")
    picture.warm()
    srv = LlamaServer(port=8091).start()
    events = []
    try:
        tr = make_translator(srv.url, srv.kind, parallel=srv.parallel)
        process(Image.fromarray(frame_at(ff, src, secs(times[0]), w, h)), tr)     # 読み込みを温める（時間に入れない）
        for s in times:
            t0 = secs(s)
            shot = frame_at(ff, src, t0, w, h)
            t = time.perf_counter()
            res = process(Image.fromarray(shot), tr)
            dt = time.perf_counter() - t
            pieces = make_pieces(shot, np.asarray(res.image), res.shown or [])
            print(f"{s}: 訳すのに {dt:.1f} 秒、訳の切れ端 {len(pieces)} 個")
            for b, x in zip(res.blocks, res.translations):
                if x != b.text:
                    print(f"    {b.text[:50]!r} → {x[:40]!r}")
            events.append({"start": t0 + dt, "base": _gray(shot), "pieces": pieces})
    finally:
        srv.stop()

    dec = subprocess.Popen([ff, "-v", "error", "-i", src, "-vf", f"fps={FPS}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                           stdout=subprocess.PIPE)
    enc = subprocess.Popen([ff, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS),
                            "-i", "-", "-i", src, "-map", "0:v", "-map", "1:a?", "-c:v", "h264_nvenc", "-preset", "p5",
                            "-cq", "20", "-pix_fmt", "yuv420p", "-c:a", "copy", "-shortest", dst], stdin=subprocess.PIPE)
    n, every = 0, max(1, round(CHECK_EVERY * FPS))
    size = w * h * 3
    while True:
        raw = dec.stdout.read(size)
        if len(raw) < size:
            break
        t = n / FPS
        live = [e for e in events if e["pieces"] and e["start"] <= t]
        if live:
            frame = np.frombuffer(raw, np.uint8).reshape(h, w, 3).copy()
            g = None
            for e in live:
                if (n - int(e["start"] * FPS)) % every == 0:
                    g = _gray(frame) if g is None else g
                    before = len(e["pieces"])
                    e["pieces"] = still_there(e["pieces"], e["base"], g)
                    if len(e["pieces"]) < before:
                        print(f"  {t:6.2f}s 下が変わった訳を {before - len(e['pieces'])} 個消した（残り {len(e['pieces'])}）")
                if e["pieces"]:
                    o = compose(e["pieces"], frame.shape).astype(np.float32)
                    a = o[:, :, 3:] / 255.0
                    frame = (frame * (1 - a) + o[:, :, :3] * a).astype(np.uint8)
            raw = frame.tobytes()
        enc.stdin.write(raw)
        n += 1
    enc.stdin.close()
    enc.wait()
    dec.wait()
    print(f"できました: {dst}（{n} コマ）")


if __name__ == "__main__":
    main()
