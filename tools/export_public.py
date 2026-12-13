"""公開用に、公開してよいファイルだけを別のフォルダに書き出す（このリポジトリの履歴は持ち出さない）。

  python tools/export_public.py [書き出し先]    （既定: このフォルダの隣の bafelier_PLaMo1）

入れないもの:
- 他人の著作物のテスト画像（YouTube の画面・ミーム・ポスターなど）。入れるのは自分で作った画像だけ（PUBLIC_TESTDATA）
- モデル・実行ファイル・フォント（runtime/。初回起動時に公開元から取ってくる。ot/assets.py）
- Colab での学習用の作業ファイル（colab/。Google Drive の場所など手元の事情が入っている）
- PCT-Net を試しただけのコード（ot/harmonize.py。学習済みモデルのライセンスが不明）
- 手元の記録・キャッシュ（data/・cache/・out/）
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PUBLIC_TESTDATA = ["settings.png", "settings.json", "game.png", "game.json", "stub_ja.json", "rotated.png",
                   "rotated.json"]
EXCLUDE_OT = {"harmonize.py"}


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "bafelier_PLaMo1"
    if out.exists() and any(out.iterdir()):
        sys.exit(f"書き出し先が空ではありません: {out}")
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for f in sorted((ROOT / "ot").iterdir()):
        if f.is_file() and f.suffix in (".py", ".npz", ".txt", ".png", ".ico") and f.name not in EXCLUDE_OT:
            files.append(f)
    files += [f for f in sorted((ROOT / "tools").glob("*.py"))]
    files += [ROOT / "testdata" / n for n in PUBLIC_TESTDATA if (ROOT / "testdata" / n).exists()]
    files += [f for f in sorted((ROOT / "licenses").rglob("*")) if f.is_file()]
    files += [ROOT / n for n in ("README.md", "README_en.md", "LICENSE", "requirements.txt", ".gitignore", "launcher.py",
                              "bafelier_PLaMo1.spec")]
    for f in files:
        dst = out / f.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)
    print(f"{len(files)} ファイルを書き出しました: {out}")


if __name__ == "__main__":
    main()
