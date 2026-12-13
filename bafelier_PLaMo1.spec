import os
from pathlib import Path

# PyInstaller の設定。作り方: .venv\Scripts\pyinstaller bafelier_PLaMo1.spec --noconfirm
# できるもの: dist\bafelier_PLaMo1\bafelier_PLaMo1.exe（フォルダごと配る）。
# モデル・翻訳サーバー・フォントは入れない（初回起動時に公開元から取ってきて、exe の隣の runtime\ に置く）。
from PyInstaller.utils.hooks import collect_all, collect_submodules

datas = [("ot/fontclass.npz", "ot"), ("ot/fontclass4.npz", "ot"), ("ot/words.txt", "ot"),
         ("ot/icon.png", "ot"), ("ot/icon.ico", "ot"),
         ("testdata/settings.png", "testdata"), ("testdata/rotated.png", "testdata"),
         ("licenses", "licenses"), ("LICENSE", "."), ("README.md", "."),
         ("tools/make_argmax_model.py", "tools"), ("tools/export_hisam_onnx.py", "tools")]
binaries = []
hidden = collect_submodules("ot") + collect_submodules("winrt") + ["einops", "onnx", "onnxruntime.transformers.float16"]
for pkg in ["budoux", "onnx2torch", "winrt"]:
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hidden += h

# torchvision の C++ の処理（nms など、Hi-SAM が使う）は自動では拾われないので、ファイルごと入れる
import torchvision, glob, os
for f in glob.glob(os.path.join(os.path.dirname(torchvision.__file__), "*.pyd")) + \
         glob.glob(os.path.join(os.path.dirname(torchvision.__file__), "*.dll")):
    binaries.append((f, "torchvision"))

a = Analysis(["launcher.py"], pathex=["."], binaries=binaries, datas=datas, hiddenimports=hidden,
             excludes=["matplotlib", "tkinter", "IPython", "pytest",
                       # アプリでは使わないのに、PyTorch などから辿られて入る大きいもの（zip を GitHub の 2GB 以内にする）
                       "transformers", "tokenizers", "kernels", "hf_xet", "huggingface_hub", "lxml", "pydantic",
                       "pydantic_core", "safetensors", "sentencepiece", "regex"], noarchive=False)
# Qt のソフトウェア OpenGL（20MB）。このアプリは OpenGL を使わない
# Qt の PDF・QML・Quick・仮想キーボードと翻訳ファイルも使わない（画像形式などのプラグインから辿られて入る）
import re as _re
_drop = _re.compile(r"(opengl32sw|qt6(pdf|qml|quick|virtualkeyboard)\w*|qpdf|qtvirtualkeyboardplugin)\.dll$", _re.I)
a.binaries = [b for b in a.binaries if not _drop.search(Path(b[0]).name)]
a.datas = [d for d in a.datas if "PySide6/translations" not in d[0].replace("\\", "/")]
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="bafelier_PLaMo1", icon="ot/icon.ico",
          console=os.environ.get("OT_CONSOLE") == "1", upx=False)   # 配る版は黒い画面なし。確認用は OT_CONSOLE=1 で作る
coll = COLLECT(exe, a.binaries, a.datas, name="bafelier_PLaMo1", upx=False)
