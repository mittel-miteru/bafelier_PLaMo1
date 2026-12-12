"""文字の線マスクを消す。単色背景は背景色で塗り、複雑な背景は補完で埋める。

補完は今は OpenCV の Telea 法（仮）。あとで MI-GAN（軽量な学習済み補完）に差し替える。
"""
from __future__ import annotations

import cv2
import numpy as np

from .analyze import LineInfo

FLAT_STD = 10.0


def erase(img: np.ndarray, infos: list[LineInfo]) -> np.ndarray:
    out = img.copy()
    full = np.zeros(img.shape[:2], np.uint8)
    for inf in infos:
        rx0, ry0, rx1, ry1 = inf.region
        h = inf.box[3] - inf.box[1]
        grow = max(1, int(round(h * 0.08)))
        if inf.size >= 24 and inf.bg_std >= FLAT_STD:
            # 写真の上の大きな文字は縁取り・影・光彩が付いていることが多い。文字の大きさに合わせて広めに消す
            grow = max(grow, int(round(inf.size * 0.12)))
        m = cv2.dilate((inf.erase_mask if inf.erase_mask is not None else inf.mask).astype(np.uint8), np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
        if inf.bg_std < FLAT_STD:
            sub = out[ry0:ry1, rx0:rx1]
            sub[m > 0] = inf.bg.astype(np.uint8)
        else:
            full[ry0:ry1, rx0:rx1] |= m
    if full.any():
        out = cv2.inpaint(out, full, 5, cv2.INPAINT_TELEA)
    return out
