"""英字の書体の系統（セリフ体か、そうでないか）を見分ける。セリフ体なら訳文を明朝体で描く。

行の画像を高さ 32px にそろえ、32x32 の窓ごとに HOG（線の向きの分布）を取り、小さなニューラルネットで判定して平均する。
重みは tools/train_fontclass.py で、Windows に入っている英字フォントで描いた文字から学習したもの（ot/fontclass.npz）。
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

H = 32
_W = None
WEIGHTS = Path(__file__).with_name("fontclass.npz")


def intensity(crop: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """文字らしさ 0〜1 の濃淡画像（背景色からの距離を正規化）。"""
    d = np.linalg.norm(crop.astype(np.float32) - bg.astype(np.float32), axis=2)
    return np.clip(d / max(float(d.max()), 1.0), 0, 1)


def _hog(win: np.ndarray) -> np.ndarray:
    """32x32 の窓の HOG: 8x8 のセルごとに 9 方向の勾配の強さ、2x2 セルの塊ごとに正規化（324 次元）。"""
    g = win.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) % 180) / 20.0
    b0 = np.floor(ang).astype(int) % 9
    frac = ang - np.floor(ang)
    hist = np.zeros((4, 4, 9), np.float32)
    cy, cx = np.mgrid[0:32, 0:32] // 8
    np.add.at(hist, (cy, cx, b0), mag * (1 - frac))
    np.add.at(hist, (cy, cx, (b0 + 1) % 9), mag * frac)
    out = []
    for by in range(3):
        for bx in range(3):
            v = hist[by:by + 2, bx:bx + 2].ravel()
            v = v / np.sqrt((v * v).sum() + 1e-6)
            v = np.minimum(v, 0.2)
            out.append(v / np.sqrt((v * v).sum() + 1e-6))
    return np.concatenate(out)


def features(inten: np.ndarray) -> np.ndarray:
    """濃淡画像（行 1 本分）→ 窓ごとの特徴量 (n, 324)。"""
    h, w = inten.shape
    if h < 4 or w < 8:
        return np.zeros((0, 324), np.float32)
    nw = max(H, int(round(w * H / h)))
    img = cv2.resize(inten, (nw, H), interpolation=cv2.INTER_AREA)
    img = (img * 255).astype(np.uint8)
    feats = []
    for x in range(0, nw - H + 1, 16):
        win = img[:, x:x + H]
        if win.mean() < 8:          # ほぼ空白の窓は使わない
            continue
        feats.append(_hog(win))
    return np.array(feats, np.float32).reshape(-1, 324)


def _load():
    global _W
    if _W is None:
        z = np.load(WEIGHTS)
        _W = {k: z[k] for k in z.files}
    return _W


def predict_windows(f: np.ndarray) -> np.ndarray:
    w = _load()
    x = (f - w["mu"]) / w["sd"]
    h = np.maximum(x @ w["w1"] + w["b1"], 0)
    z = (h @ w["w2"] + w["b2"]).ravel()
    return 1 / (1 + np.exp(-z))


WEIGHTS4 = Path(__file__).with_name("fontclass4.npz")
STYLES = ["sans", "serif", "script", "rounded"]      # ゴシック・明朝・筆記体/手書き・丸ゴシック
_W4 = None


def predict_style(f: np.ndarray) -> np.ndarray:
    """窓ごとの 4 系統の確率 (n, 4)。重みは tools/train_fontclass4.py で学習したもの。"""
    global _W4
    if _W4 is None:
        z = np.load(WEIGHTS4)
        _W4 = {k: z[k] for k in z.files}
    w = _W4
    x = (f - w["mu"]) / w["sd"]
    h = np.maximum(x @ w["w1"] + w["b1"], 0)
    z = h @ w["w2"] + w["b2"]
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def style_probs(inten: np.ndarray) -> tuple[np.ndarray, int]:
    """(4 系統の確率, 使った窓の数)。重みがない・窓がないときは (ゴシック 1.0, 0)。"""
    f = features(inten)
    if not WEIGHTS4.exists() or len(f) == 0:
        return np.array([1.0, 0, 0, 0], np.float32), 0
    return predict_style(f).mean(0), len(f)


def serif_prob(inten: np.ndarray) -> tuple[float, int]:
    """(セリフ体らしさ 0〜1, 使った窓の数)。窓がなければ (0.0, 0)。"""
    if not WEIGHTS.exists():
        return 0.0, 0
    f = features(inten)
    if len(f) == 0:
        return 0.0, 0
    return float(predict_windows(f).mean()), len(f)
