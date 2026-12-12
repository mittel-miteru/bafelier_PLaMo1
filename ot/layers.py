"""画面の画素を「文字」と「文字以外」に分ける（前後関係は見ない）。

行（OCR の枠）ごとに、まわりを色のまとまりに区切って決める:
- 色を数色に分け、同じ色でつながった所を 1 つのまとまりとする
- 枠の外にも多く広がっている色は「背景の色」。その色のまとまりは文字ではない
  （文字の穴（o の中など）や、文字の隙間に見える背景はこれで外れる）
- 残りの色のまとまりのうち、枠の中にほぼ収まり、行より大きくないものを文字とする
  （グラデーションで色が分かれた文字や、縁取り・影も文字に入る。文字の色を推定しなくてよい）

結果は Layers（文字の画素・文字を取り除いた背景）。どう描き直して重ねるかは別。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .analyze import LineInfo

K = 8                 # 色の数
RARE_OUTSIDE = 0.05   # まとまりの色が、枠のまわりの画素のこの割合未満にしか無ければ文字の色
INSIDE_COLOR = 0.5    # 行のまわりで、この割合以上が枠の中にある色だけ文字の色の候補
INSIDE_PIECE = 0.85   # まとまりの画素のこの割合以上が枠の中にあれば文字


@dataclass
class Layers:
    text: np.ndarray        # bool (H, W) 文字の画素
    background: np.ndarray  # uint8 (H, W, 3) 文字を取り除いた背景


def text_mask(img: np.ndarray, info: LineInfo) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """(見た範囲, その範囲の文字の画素)。見る範囲は行の枠を高さの 0.6 倍ずつ広げたもの。"""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = info.box
    h = max(1, y1 - y0)
    pad = max(4, int(round(h * 0.6)))
    rx0, ry0, rx1, ry1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    crop = img[ry0:ry1, rx0:rx1]
    rh, rw = crop.shape[:2]
    # 枠は縁取り・影・はみ出し（g の下など）の分だけ少し広げて見る
    g = max(2, int(round(h * 0.15)))
    inside = np.zeros((rh, rw), bool)
    inside[max(0, y0 - ry0 - g):y1 - ry0 + g, max(0, x0 - rx0 - g):x1 - rx0 + g] = True

    smooth = cv2.bilateralFilter(crop, 5, 25, 5)
    px = smooth.reshape(-1, 3).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 2.0)
    _, lab, _ = cv2.kmeans(px, K, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    lab = lab.reshape(rh, rw)

    # 枠のまわり（枠の外）の色。ここに多い色は背景の色
    ring = smooth[~inside].astype(np.float32)
    ring = ring[:: max(1, len(ring) // 4000)]
    text = np.zeros((rh, rw), bool)
    for c in range(K):
        m = lab == c
        n_all = int(m.sum())
        if n_all == 0:
            continue
        color_inside = (m & inside).sum() / n_all >= INSIDE_COLOR
        n, cc, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        for i in range(1, n):
            bx, by, bw, bh, area = stats[i]
            if area < 3 or bh > 1.4 * h:
                continue                               # 行より大きい物は文字ではない
            piece = cc == i
            if (piece & inside).sum() / area < INSIDE_PIECE:
                continue                               # 枠からはみ出す物は文字ではない
            if color_inside:
                text |= piece
                continue
            # 色としては枠の外にも広がっている（写真の白い所など）。このまとまりの色がまわりに少なければ文字
            mean = smooth[piece].astype(np.float32).mean(axis=0)
            if len(ring) and (np.linalg.norm(ring - mean, axis=1) < 30).mean() < RARE_OUTSIDE:
                text |= piece
    return (rx0, ry0, rx1, ry1), text


def split(img: np.ndarray, infos: list[LineInfo]) -> Layers:
    H, W = img.shape[:2]
    text = np.zeros((H, W), bool)
    for inf in infos:
        (rx0, ry0, rx1, ry1), t = text_mask(img, inf)
        text[ry0:ry1, rx0:rx1] |= t
    hole = cv2.dilate(text.astype(np.uint8), np.ones((5, 5), np.uint8))   # 縁のにじみの分だけ広げて埋める
    background = cv2.inpaint(img, hole, 5, cv2.INPAINT_TELEA) if hole.any() else img.copy()
    return Layers(text, background)
