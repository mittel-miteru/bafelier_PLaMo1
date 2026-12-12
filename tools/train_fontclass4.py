"""書体の系統の判定（4 種類）の学習: ゴシック（sans）・明朝（serif）・筆記体/手書き（script）・丸ゴシック（rounded）。
英字フォントでランダムな英文を描き、ot/fontclass.py と同じ特徴量（32×32 の窓の HOG）で小さなニューラルネットを学ぶ。
一部のフォントは学習に使わず、知らないフォントでも当たるかの確認に回す。結果は ot/fontclass4.npz。

学習に使うフォント: Windows の英字フォント＋ runtime/fonts/train の Google Fonts（OFL。学習にだけ使い、配布物には入れない）
使い方: python tools/train_fontclass4.py
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from ot import fontclass  # noqa: E402
from train_fontclass import SANS, SERIF, WORDS  # noqa: E402

WIN = "C:/Windows/Fonts/"
TRAIN = ROOT / "runtime" / "fonts" / "train"
FONTS = ROOT / "runtime" / "fonts"
CLASSES = ["sans", "serif", "script", "rounded"]

GROUPS = {
    "sans": [WIN + f for f in SANS + ["impact.ttf", "framd.ttf", "ebrima.ttf"]],
    "serif": [WIN + f for f in SERIF],
    "script": [WIN + f for f in ["segoesc.ttf", "segoescb.ttf", "segoepr.ttf", "segoeprb.ttf", "Inkfree.ttf",
                                  "gabriola.ttf", "comic.ttf", "comicbd.ttf"]]
              + [str(TRAIN / f) for f in ["Pacifico-Regular.ttf", "DancingScript[wght].ttf", "GreatVibes-Regular.ttf",
                                          "Lobster-Regular.ttf", "KaushanScript-Regular.ttf", "Caveat[wght].ttf",
                                          "IndieFlower-Regular.ttf", "ShadowsIntoLight.ttf", "Cookie-Regular.ttf",
                                          "Sacramento-Regular.ttf", "Allura-Regular.ttf", "Courgette-Regular.ttf",
                                          "Arizonia-Regular.ttf"]],
    "rounded": [str(TRAIN / f) for f in ["Nunito[wght].ttf", "VarelaRound-Regular.ttf", "Quicksand[wght].ttf",
                                         "Comfortaa[wght].ttf", "Fredoka[wdth,wght].ttf", "Baloo2[wght].ttf"]]
               + [str(FONTS / f) for f in ["MPLUSRounded1c-Medium.ttf", "MPLUSRounded1c-Bold.ttf",
                                           "MPLUSRounded1c-ExtraBold.ttf"]],
}
HOLDOUT = {WIN + f for f in ["georgia.ttf", "georgiab.ttf", "verdana.ttf", "Inter-Bold-slnt=0.ttf", "gabriola.ttf"]} | {
    str(TRAIN / f) for f in ["Lobster-Regular.ttf", "Caveat[wght].ttf", "Comfortaa[wght].ttf", "Baloo2[wght].ttf"]}


def _font(path: str, px: int, rng: random.Random):
    f = ImageFont.truetype(path, px)
    try:
        axes = f.get_variation_axes()
        f.set_variation_by_axes([rng.uniform(a["minimum"], a["maximum"]) for a in axes])
    except Exception:
        pass
    return f


def sample(path: str, rng: random.Random) -> np.ndarray:
    px = rng.randint(14, 64)
    font = _font(path, px, rng)
    text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(2, 6)))
    r = rng.random()
    if r < 0.25:
        text = text.upper()
    elif r < 0.45:
        text = text.title()
    bg = np.array([rng.randint(0, 255) for _ in range(3)])
    fg = np.array([rng.randint(0, 255) for _ in range(3)])
    while np.linalg.norm(fg - bg) < 120:
        fg = np.array([rng.randint(0, 255) for _ in range(3)])
    w = int(font.getlength(text)) + 16
    im = Image.new("RGB", (w, int(px * 2.0)), tuple(bg))
    ImageDraw.Draw(im).text((8, px), text, font=font, fill=tuple(fg), anchor="lm")
    if rng.random() < 0.3:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.9)))
    if rng.random() < 0.3:                        # 少し傾ける（ポスターの文字）
        im = im.rotate(rng.uniform(-6, 6), resample=Image.BILINEAR, expand=True, fillcolor=tuple(bg))
    arr = np.asarray(im)
    inten = fontclass.intensity(arr, bg)
    ys, xs = np.nonzero(inten > 0.3)
    if len(ys) == 0:
        return np.zeros((0, 324), np.float32)
    m = rng.randint(0, 3)
    crop = inten[max(0, ys.min() - m):ys.max() + 1 + m, max(0, xs.min() - m):xs.max() + 1 + m]
    return fontclass.features(crop)


def build(rng, n_per_class=3000):
    X, Y = [], []
    for ci, c in enumerate(CLASSES):
        fonts = [f for f in GROUPS[c] if f not in HOLDOUT and Path(f).exists()]
        print(c, "学習フォント", len(fonts))
        for i in range(n_per_class):
            f = sample(fonts[i % len(fonts)], rng)
            if len(f):
                X.append(f)
                Y.append(np.full(len(f), ci))
    return np.concatenate(X), np.concatenate(Y)


def line_acc(path, ci, rng, n=40):
    ok = tot = 0
    for _ in range(n):
        f = sample(path, rng)
        if len(f) == 0:
            continue
        p = fontclass.predict_style(f).mean(0)
        ok += int(np.argmax(p) == ci)
        tot += 1
    return ok / max(tot, 1)


def main():
    rng = random.Random(0)
    X, y = build(rng)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(324, 96), torch.nn.ReLU(), torch.nn.Linear(96, len(CLASSES)))
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-3)
    for ep in range(40):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 512):
            idx = perm[i:i + 512]
            loss = torch.nn.functional.cross_entropy(net(Xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    print("窓の数", len(X), "最後の損失", round(loss.item(), 4))
    w1, b1 = net[0].weight.detach().numpy().T, net[0].bias.detach().numpy()
    w2, b2 = net[2].weight.detach().numpy().T, net[2].bias.detach().numpy()
    np.savez(fontclass.WEIGHTS4, mu=mu.astype(np.float32), sd=sd.astype(np.float32), w1=w1, b1=b1, w2=w2, b2=b2)
    fontclass._W4 = None
    rng = random.Random(1)
    print("--- 知らないフォント（学習に使っていない）での当たり")
    for ci, c in enumerate(CLASSES):
        for f in GROUPS[c]:
            if f in HOLDOUT and Path(f).exists():
                print(f"  {c:8s} {Path(f).name:28s} {line_acc(f, ci, rng):.2f}")
    print("--- 学習に使ったフォント（各 5 本ずつ）")
    for ci, c in enumerate(CLASSES):
        fonts = [f for f in GROUPS[c] if f not in HOLDOUT and Path(f).exists()]
        print(f"  {c:8s} {np.mean([line_acc(f, ci, rng, 10) for f in fonts[:5]]):.2f}")


if __name__ == "__main__":
    main()
