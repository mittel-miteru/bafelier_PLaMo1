"""アプリのアイコン（トレイと exe）を作る。角の丸い四角に「訳」の字。フォントは Noto Sans JP（OFL-1.1）。
python tools/make_icon.py  → ot/icon.png（256px）と ot/icon.ico（16〜256px）"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FONT = ROOT / "runtime" / "fonts" / "NotoSansJP[wght].ttf"
S = 1024                                         # 大きく描いて縮める


def draw() -> Image.Image:
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    pad = S // 32
    d.rounded_rectangle([pad, pad, S - pad, S - pad], radius=S // 5, fill=(32, 92, 200, 255))
    font = ImageFont.truetype(str(FONT), int(S * 0.72))
    try:
        font.set_variation_by_name("Bold")
    except Exception:
        pass
    box = d.textbbox((0, 0), "訳", font=font)
    x = (S - (box[2] - box[0])) / 2 - box[0]
    y = (S - (box[3] - box[1])) / 2 - box[1]
    d.text((x, y), "訳", font=font, fill=(255, 255, 255, 255))
    return img


if __name__ == "__main__":
    img = draw()
    img.resize((256, 256), Image.LANCZOS).save(ROOT / "ot" / "icon.png")
    img.save(ROOT / "ot" / "icon.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("ot/icon.png, ot/icon.ico")
