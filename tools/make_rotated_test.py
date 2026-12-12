"""傾いた文字・縦に置いた英字・円弧に沿った文字の試験画像を作る（testdata/rotated.png）。
写真風の背景（なめらかな色の変化＋ノイズ）に、いろいろな角度で英文を置く。正解は testdata/rotated.json。"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
W, H = 1280, 820
ITEMS = [  # (文, 中心 x, y, 角度（反時計回り）, 大きさ, 書体)
    ("SUMMER SALE", 260, 150, 15, 56, "C:/Windows/Fonts/arialbd.ttf"),
    ("Grand Opening Today", 800, 140, -12, 44, "C:/Windows/Fonts/georgiab.ttf"),
    ("LIMITED EDITION", 1080, 420, 90, 46, "C:/Windows/Fonts/impact.ttf"),
    ("Best Coffee in Town", 330, 420, 25, 40, "C:/Windows/Fonts/segoeuib.ttf"),
    ("FREE SHIPPING", 720, 430, -30, 48, "C:/Windows/Fonts/arialbd.ttf"),
    ("New Arrivals", 120, 600, -90, 40, "C:/Windows/Fonts/segoeuib.ttf"),
]
ARC = ("WORLD FAMOUS PIZZA", 760, 860, 300, 44)   # 円弧（中心 x, y, 半径, 大きさ）


def background(rng):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    c = np.stack([120 + 80 * np.sin(xx / 210), 90 + 60 * np.cos(yy / 170), 140 + 50 * np.sin((xx + yy) / 260)], 2)
    c += rng.normal(0, 12, c.shape)
    return Image.fromarray(np.clip(c, 0, 255).astype(np.uint8))


def main():
    rng = np.random.default_rng(0)
    img = background(rng)
    truth = []
    for text, cx, cy, ang, px, font in ITEMS:
        f = ImageFont.truetype(font, px)
        tw = int(f.getlength(text)) + 20
        layer = Image.new("RGBA", (tw, int(px * 1.6)), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        d.text((10, px * 0.8), text, font=f, fill=(255, 255, 255, 255), anchor="lm", stroke_width=3, stroke_fill=(20, 20, 20, 255))
        layer = layer.rotate(ang, resample=Image.BICUBIC, expand=True)
        img.paste(layer, (cx - layer.width // 2, cy - layer.height // 2), layer)
        truth.append({"text": text, "angle": ang})
    text, cx, cy, r, px = ARC
    f = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", px)
    total = sum(f.getlength(ch) for ch in text)
    a = math.pi / 2 + (total / r) / 2
    for ch in text:
        cw = f.getlength(ch)
        a -= cw / r / 2
        x, y = cx + r * math.cos(a), cy - r * math.sin(a)
        layer = Image.new("RGBA", (px * 2, px * 2), (0, 0, 0, 0))
        ImageDraw.Draw(layer).text((px, px), ch, font=f, fill=(255, 230, 80, 255), anchor="mm", stroke_width=3,
                                   stroke_fill=(60, 20, 0, 255))
        layer = layer.rotate(math.degrees(a - math.pi / 2), resample=Image.BICUBIC)
        img.paste(layer, (int(x - px), int(y - px)), layer)
        a -= cw / r / 2
    truth.append({"text": text, "angle": "arc"})
    img.save(ROOT / "testdata" / "rotated.png")
    (ROOT / "testdata" / "rotated.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved")


if __name__ == "__main__":
    main()
