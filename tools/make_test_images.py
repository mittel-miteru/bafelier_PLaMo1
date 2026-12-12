"""試作の確認用に、英語の画面っぽい画像を何種類か描く（正解のフォント・大きさ・色つき）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(__file__).resolve().parent.parent / "testdata"
F = "C:/Windows/Fonts/"


def font(name: str, size: int):
    return ImageFont.truetype(F + name, size)


def settings_dialog():
    """単色背景の UI（設定画面）。"""
    img = Image.new("RGB", (900, 560), (243, 243, 243))
    d = ImageDraw.Draw(img)
    truth = []

    def text(xy, s, fn, size, color, **kw):
        d.text(xy, s, font=font(fn, size), fill=color, **kw)
        truth.append({"text": s, "xy": xy, "font": fn, "size": size, "color": color})

    d.rectangle((0, 0, 900, 48), fill=(32, 96, 168))
    text((20, 10), "Settings", "segoeuib.ttf", 22, (255, 255, 255))
    text((40, 80), "Display", "segoeuib.ttf", 20, (30, 30, 30))
    text((40, 120), "Adjust brightness and color for your built-in display.", "segoeui.ttf", 16, (90, 90, 90))
    text((40, 170), "Night light", "segoeui.ttf", 17, (30, 30, 30))
    text((40, 196), "Use warmer colors to help block blue light.", "segoeui.ttf", 14, (110, 110, 110))
    d.rounded_rectangle((700, 175, 760, 205), radius=15, fill=(0, 103, 192))
    text((40, 250), "Scale", "segoeui.ttf", 17, (30, 30, 30))
    text((40, 276), "Change the size of text, apps, and other items.", "segoeui.ttf", 14, (110, 110, 110))
    d.rounded_rectangle((40, 330, 200, 370), radius=6, fill=(0, 103, 192))
    text((62, 339), "Apply changes", "segoeuib.ttf", 16, (255, 255, 255))
    d.rounded_rectangle((220, 330, 340, 370), radius=6, outline=(160, 160, 160), fill=(255, 255, 255))
    text((252, 339), "Cancel", "segoeui.ttf", 16, (30, 30, 30))
    body = ["Some settings are managed by your organization.",
            "If you have questions, contact your system administrator",
            "before changing these options."]
    for i, s in enumerate(body):
        text((40, 420 + i * 26), s, "times.ttf", 18, (60, 60, 60))
    return img, truth


def game_hud():
    """グラデーション＋ノイズの背景に、縁取りつきの白文字（ゲームっぽい画面）。"""
    w, h = 900, 520
    y = np.linspace(0, 1, h)[:, None]
    x = np.linspace(0, 1, w)[None, :]
    r = (40 + 120 * x + 30 * y)
    g = (70 + 60 * y + 40 * np.sin(x * 6))
    b = (120 + 80 * (1 - y))
    arr = np.stack([r * np.ones_like(x * y), g * np.ones_like(x * y), b * np.ones_like(x * y)], -1)
    arr += np.random.default_rng(1).normal(0, 9, arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))
    d = ImageDraw.Draw(img)
    truth = []

    def text(xy, s, fn, size, color, stroke=0, stroke_fill=None):
        d.text(xy, s, font=font(fn, size), fill=color, stroke_width=stroke, stroke_fill=stroke_fill)
        truth.append({"text": s, "xy": xy, "font": fn, "size": size, "color": color, "stroke": stroke,
                      "stroke_fill": stroke_fill})

    text((300, 40), "QUEST COMPLETE", "arialbd.ttf", 44, (255, 220, 90), 3, (60, 30, 0))
    text((60, 160), "You found the ancient key.", "arial.ttf", 26, (255, 255, 255), 2, (0, 0, 0))
    text((60, 205), "Return to the village elder to claim your reward.", "arial.ttf", 22, (255, 255, 255), 2, (0, 0, 0))
    text((60, 330), "Press E to continue", "comicbd.ttf", 24, (200, 255, 200), 2, (0, 40, 0))
    text((620, 460), "HP 120 / 150", "consolab.ttf", 22, (255, 120, 120), 2, (40, 0, 0))
    return img, truth


def main():
    OUT.mkdir(exist_ok=True)
    for name, fn in [("settings", settings_dialog), ("game", game_hud)]:
        img, truth = fn()
        img.save(OUT / f"{name}.png")
        (OUT / f"{name}.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf-8")
        print("wrote", name)


if __name__ == "__main__":
    sys.exit(main())
