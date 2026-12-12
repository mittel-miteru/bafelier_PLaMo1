"""文字／文字以外の分類を確かめる画像を作る（testdata/layers_*.png と、正解の文字の画素 *_text.png）。
- layers_object: 写真の上の白い文字。一部に別の写真の丸い切り抜きが重なる（隠れた所は文字ではない）
- layers_text:   写真の上の文字に、別の文字（名前）が縁取り付きで重なる（どちらも文字）
- layers_style:  模様の細かい写真の上に、縁取り・影・グラデーションの文字
正解は「見えている文字の画素」。縁取り・影も文字に含める（消して描き直す対象なので）。"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "testdata"
src = Image.open(T / "veritasium.png").convert("RGB")
yt = Image.open(T / "real_youtube.png").convert("RGB")
bg = src.crop((1300, 560, 1590, 760)).resize((840, 580))            # 火星の写真（文字の入らない所）
obj = src.crop((420, 560, 840, 784)).resize((420, 224))             # 小惑星の写真
busy = yt.crop((1052, 330, 1468, 478)).resize((840, 300))           # 戦車の写真（模様が細かい・文字の入らない所）
serif = ImageFont.truetype("C:/Windows/Fonts/georgiab.ttf", 72)
impact = ImageFont.truetype("C:/Windows/Fonts/impact.ttf", 64)


def save(name, im, text_mask):
    im.save(T / f"layers_{name}.png")
    Image.fromarray((text_mask * 255).astype(np.uint8)).save(T / f"layers_{name}_text.png")


def drawn(size, xy, s, font, **kw):
    m = Image.new("L", size, 0)
    ImageDraw.Draw(m).text(xy, s, font=font, fill=255, **kw)
    return np.asarray(m) > 127


# 1) 文字の上に物が重なる
im = bg.copy()
d = ImageDraw.Draw(im)
for xy, s in (((40, 300), "Energy is NOT"), ((40, 380), "conserved")):
    d.text(xy, s, font=serif, fill=(255, 255, 255))
text = drawn(im.size, (40, 300), "Energy is NOT", serif) | drawn(im.size, (40, 380), "conserved", serif)
circle = Image.new("L", obj.size, 0)
ImageDraw.Draw(circle).ellipse((0, 0, 150, 150), fill=255)
im.paste(obj, (505, 330), circle)
hidden = np.zeros(text.shape, bool)
cm = np.asarray(circle) > 127
hh, ww = min(cm.shape[0], hidden.shape[0] - 330), min(cm.shape[1], hidden.shape[1] - 505)
hidden[330:330 + hh, 505:505 + ww] = cm[:hh, :ww]
save("object", im, text & ~hidden)

# 2) 文字の上に別の文字が重なる
im = bg.copy()
ImageDraw.Draw(im).text((40, 300), "This feels illegal.", font=serif, fill=(255, 255, 255))
ImageDraw.Draw(im).text((430, 340), "XQZ77", font=impact, fill=(255, 220, 0), stroke_width=4, stroke_fill=(0, 0, 0))
a = drawn(im.size, (40, 300), "This feels illegal.", serif)
b = drawn(im.size, (430, 340), "XQZ77", impact, stroke_width=4)
save("text", im, a | b)

# 3) 縁取り・影・グラデーション
im = busy.copy()
d = ImageDraw.Draw(im)
d.text((44, 46), "RARE HEAVY", font=impact, fill=(0, 0, 0))                       # 影（右下にずらした黒）
d.text((40, 40), "RARE HEAVY", font=impact, fill=(255, 255, 255))
shadow = drawn(im.size, (44, 46), "RARE HEAVY", impact) | drawn(im.size, (40, 40), "RARE HEAVY", impact)
d.text((420, 40), "PREDATOR", font=impact, fill=(255, 255, 255), stroke_width=5, stroke_fill=(20, 20, 20))
outlined = drawn(im.size, (420, 40), "PREDATOR", impact, stroke_width=5)
grad_mask = Image.new("L", im.size, 0)
ImageDraw.Draw(grad_mask).text((40, 170), "best friend", font=serif, fill=255)
ramp = np.zeros((im.size[1], im.size[0], 3), np.uint8)
ramp[..., 0] = np.linspace(40, 250, im.size[0]).astype(np.uint8)[None, :]
ramp[..., 1] = np.linspace(200, 120, im.size[0]).astype(np.uint8)[None, :]
ramp[..., 2] = 40
im.paste(Image.fromarray(ramp), (0, 0), grad_mask)
save("style", im, shadow | outlined | (np.asarray(grad_mask) > 127))
print("ok")
