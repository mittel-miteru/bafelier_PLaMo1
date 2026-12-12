"""書体判定（セリフ体か）の学習。Windows の英字フォントでランダムな英文を描き、ot/fontclass.py と同じ特徴量で学ぶ。
一部のフォントは学習に使わず、知らないフォントでも当たるかの確認に回す。
使い方: python tools/train_fontclass.py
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
from ot import fontclass  # noqa: E402

F = "C:/Windows/Fonts/"
SERIF = ["times.ttf", "timesbd.ttf", "timesi.ttf", "cambria.ttc", "cambriab.ttf", "constan.ttf", "constanb.ttf",
         "pala.ttf", "palab.ttf", "SortsMillGoudy-Regular.ttf", "sylfaen.ttf", "SitkaVF.ttf", "NotoSerifJP-VF.ttf",
         "yumin.ttf", "BIZ-UDMinchoM.ttc", "georgia.ttf", "georgiab.ttf", "georgiai.ttf"]
SANS = ["arial.ttf", "arialbd.ttf", "calibri.ttf", "calibrib.ttf", "segoeui.ttf", "segoeuib.ttf", "seguisb.ttf",
        "segoeuil.ttf", "tahoma.ttf", "tahomabd.ttf", "trebuc.ttf", "trebucbd.ttf", "corbel.ttf", "Candara.ttf",
        "NotoSans-Regular.ttf", "NotoSans-Bold.ttf", "Roboto-Regular.ttf", "Roboto-Medium.ttf", "bahnschrift.ttf",
        "YuGothM.ttc", "YuGothB.ttc", "meiryo.ttc", "micross.ttf", "consola.ttf", "CascadiaMono.ttf", "lucon.ttf",
        "verdana.ttf", "verdanab.ttf", "Inter-Regular-slnt=0.ttf", "Inter-Bold-slnt=0.ttf", "BIZ-UDGothicR.ttc"]
HOLDOUT = {"georgia.ttf", "georgiab.ttf", "georgiai.ttf", "verdana.ttf", "verdanab.ttf", "Inter-Regular-slnt=0.ttf",
           "Inter-Bold-slnt=0.ttf", "BIZ-UDMinchoM.ttc", "BIZ-UDGothicR.ttc"}
WORDS = ("settings display adjust brightness color your built in night light use warmer colors help block blue scale "
         "change size text apps other items cancel apply changes some managed organization questions contact system "
         "administrator before options quest complete found ancient key return village elder claim reward press "
         "continue file edit view window help open save export print undo redo search account sign profile privacy "
         "security update download install network wireless battery power sound volume language region keyboard "
         "mouse storage memory processor graphics performance notifications calendar mail message reply forward "
         "delete archive inventory health level experience gold equipment weapon armor skill map journal quest "
         "The Quick Brown Fox Jumps Over Lazy Dog 2024 12:30 PM Next Back Done OK Yes No Learn more").split()


def sample(font_file: str, rng: random.Random) -> np.ndarray:
    px = rng.randint(11, 42)
    font = ImageFont.truetype(F + font_file, px)
    text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(2, 7)))
    if rng.random() < 0.3:
        text = text.upper()
    bg = np.array([rng.randint(0, 255) for _ in range(3)])
    fg = np.array([rng.randint(0, 255) for _ in range(3)])
    while np.linalg.norm(fg - bg) < 120:
        fg = np.array([rng.randint(0, 255) for _ in range(3)])
    w = int(font.getlength(text)) + 8
    im = Image.new("RGB", (w, int(px * 1.6)), tuple(bg))
    ImageDraw.Draw(im).text((4, px * 0.8), text, font=font, fill=tuple(fg), anchor="lm")
    if rng.random() < 0.3:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.8)))
    arr = np.asarray(im)
    inten = fontclass.intensity(arr, bg)
    ys, xs = np.nonzero(inten > 0.3)
    if len(ys) == 0:
        return np.zeros((0, 324), np.float32)
    # アプリでは OCR の行枠で切り出すので、それに近づける（上下左右を少しだけ残す）
    m = rng.randint(0, 2)
    crop = inten[max(0, ys.min() - m):ys.max() + 1 + m, max(0, xs.min() - m):xs.max() + 1 + m]
    return fontclass.features(crop)


def build(fonts, label, n, rng):
    X = []
    for i in range(n):
        f = sample(fonts[i % len(fonts)], rng)
        X.append(f)
    X = np.concatenate([x for x in X if len(x)])
    return X, np.full(len(X), label, np.float32)


def line_acc(fonts, label, model, rng, n=60):
    ok = tot = 0
    for f in fonts:
        for _ in range(n):
            feats = sample(f, rng)
            if len(feats) == 0:
                continue
            p = model(feats).mean()
            ok += (p > 0.5) == bool(label)
            tot += 1
    return ok / max(tot, 1)


def main():
    rng = random.Random(0)
    tr_s = [f for f in SERIF if f not in HOLDOUT]
    tr_n = [f for f in SANS if f not in HOLDOUT]
    Xs, ys = build(tr_s, 1, 2500, rng)
    Xn, yn = build(tr_n, 0, 2500, rng)
    X = np.concatenate([Xs, Xn])
    y = np.concatenate([ys, yn])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd)
    yt = torch.tensor(y)
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(324, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-3)
    for ep in range(40):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            idx = perm[i:i + 256]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(Xt[idx]).squeeze(1), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    print("windows", len(X), "last loss", round(loss.item(), 4))
    w1, b1 = net[0].weight.detach().numpy().T, net[0].bias.detach().numpy()
    w2, b2 = net[2].weight.detach().numpy().T, net[2].bias.detach().numpy()
    np.savez(fontclass.WEIGHTS, mu=mu.astype(np.float32), sd=sd.astype(np.float32), w1=w1, b1=b1, w2=w2, b2=b2)
    fontclass._W = None
    model = fontclass.predict_windows
    rng = random.Random(1)
    print("train fonts: serif acc", round(line_acc(tr_s, 1, model, rng, 20), 3), "sans acc",
          round(line_acc(tr_n, 0, model, rng, 20), 3))
    for f in sorted(HOLDOUT):
        lab = 1 if f in SERIF else 0
        print(f"holdout {f:28s} {'serif' if lab else 'sans '} acc {line_acc([f], lab, model, rng):.3f}")


if __name__ == "__main__":
    main()
