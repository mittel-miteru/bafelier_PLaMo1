# 使っている他者の部品とライセンス

**Built with PLaMo** — 翻訳には Preferred Networks の PLaMo 3 Translate 0.8B を、PLaMo コミュニティライセンスに従って使っている。

公開するコードには、モデル・実行ファイル・フォントを入れない。初回起動時に、それぞれの公開元から取ってくる（`ot/assets.py`）。
取ってきたものを使うときも、ここに書いたライセンスに従う。このファイルと `texts/` のライセンス文は、コードと一緒に公開する。
将来 exe などにまとめて配る場合は、「配布物に入れる」の欄が ○ のものを、ライセンス文と一緒に入れる。✕ は手元の試し専用。

最終確認: 2026-12-12（ライセンスは各配布元のページ・同梱ファイルで確認したもの。「未取得」は配布前に原文を取ってくる）

## モデル・データ

| 部品 | 用途 | ライセンス | 配布物に入れる | 原文 | 出どころ |
|---|---|---|---|---|---|
| PLaMo 3 Translate 0.8B（Preferred Networks） | 翻訳 | PLaMo コミュニティライセンス | ○ | `texts/PLaMo_LICENSE_ja.txt`・`_en.txt` | Hugging Face pfnet |
| Hi-SAM SAM-TS-B（ymy-k/Hi-SAM） | 文字の塗り分け | Apache-2.0 | ○ | `texts/Apache-2.0.txt` | github.com/ymy-k/Hi-SAM・HF GoGiants1/Hi-SAM |
| Segment Anything ViT-B（Meta） | Hi-SAM の土台の重み | Apache-2.0 | ○ | `texts/Apache-2.0.txt` | github.com/facebookresearch/segment-anything |
| LaMa big-lama（Samsung Research） | 消し跡の補完 | Apache-2.0 | ○ | `texts/Apache-2.0.txt` | github.com/advimman/lama・HF Carve/LaMa-ONNX（ONNX 版） |
| MI-GAN（Picsart AI Research） | 消し跡の補完（CUDA がないとき） | MIT（コードも重みも） | ○ | `texts/MI-GAN_MIT.txt` | github.com/Picsart-AI-Research/MI-GAN・HF andraniksargsyan/migan |
| PP-OCRv6 small 検出・medium 認識（PaddleOCR） | 文字の読み取り | Apache-2.0 | ○ | `texts/Apache-2.0.txt` | github.com/PaddlePaddle/PaddleOCR |
| BudouX（Google） | 日本語の改行位置（文節） | Apache-2.0 | ○ | `texts/Apache-2.0.txt` | github.com/google/budoux |
| PCT-Net（楽天） | なじませ（試しただけ・使っていない） | コード MPL-2.0／重みは記載なし | ✕ | — | github.com/rakutentech/pct-net-image-harmonization |

## フォント（すべて SIL Open Font License 1.1）

| フォント | 用途 | 原文 |
|---|---|---|
| Noto Sans JP（太さ 100〜900 の可変フォント） | ゴシック | `texts/NotoSansJP_OFL.txt` |
| Noto Serif JP（200〜900） | 明朝 | `texts/NotoSerifJP_OFL.txt` |
| Dela Gothic One | 極太の見出し | `texts/DelaGothicOne_OFL.txt` |
| M PLUS Rounded 1c | 丸ゴシック（英字が丸ゴシックと判定されたとき） | `texts/MPLUSRounded1c_OFL.txt` |
| Klee One（普通・やや太） | 手書き風（英字が筆記体・手書きと判定されたとき） | `texts/KleeOne_OFL.txt` |
| Yusei Magic | 手書き風の太い字 | `texts/YuseiMagic_OFL.txt` |

OFL の条件: フォントだけを単体で売らない。改変したら元の名前（Reserved Font Name）を使わない。ライセンス文を同梱する。

学習にだけ使ったフォント（runtime/fonts/train の Google Fonts、OFL）は配布物に入れない（書体の判定の重み ot/fontclass4.npz だけを入れる）。

## プログラム（Python の部品と実行ファイル）

| 部品 | ライセンス | 配布物に入れる | 原文 |
|---|---|---|---|
| llama.cpp（llama-server） | MIT | ○ | 未取得（配布前に llama.cpp の LICENSE を入れる） |
| ONNX Runtime（DirectML 版） | MIT | ○ | 未取得 |
| PyTorch（CUDA 版） | BSD-3-Clause ほか（同梱の第三者部品を含む） | ○（CUDA を使う場合） | 未取得。NVIDIA の CUDA ランタイムの再配布条件も確認する |
| onnx2torch | Apache-2.0 | ○ | `texts/Apache-2.0.txt` |
| onnx | Apache-2.0 | ○ | `texts/Apache-2.0.txt` |
| OpenCV（opencv-python-headless） | Apache-2.0 | ○ | `texts/Apache-2.0.txt` |
| PySide6（Qt） | LGPL-3.0 | ○ | 未取得。LGPL なので、利用者が Qt を差し替えられる形（DLL のまま）で入れ、ライセンス文と入手方法を書く |
| NumPy | BSD-3-Clause ほか | ○ | 未取得 |
| Pillow | MIT-CMU（HPND） | ○ | 未取得 |
| mss | MIT | ○ | 未取得 |
| requests | Apache-2.0 | ○ | `texts/Apache-2.0.txt` |
| psutil | BSD-3-Clause | ○ | 未取得 |
| PyYAML | MIT | ○ | 未取得 |
| einops | MIT | ○ | 未取得 |
| winrt-runtime（Windows OCR を使うとき） | MIT | ○ | 未取得 |
| kornia・easydict | Apache-2.0・未確認 | ✕（PCT-Net の試し専用） | — |

## 表示しなければならないもの

- **Built with PLaMo**: PLaMo コミュニティライセンスにより、アプリの画面（設定・情報画面など、利用者が見られる所）に「Built with PLaMo」と表示する。
- Apache-2.0 の部品は、元の著作権表示とライセンス文を残す。改変したファイル（Hi-SAM のコードを書き換えて使う部分など）は、改変したことが分かるようにする。
  - このアプリでは Hi-SAM のコードを書き換えず、`ot/textseg.py` で読み込んだ後に一部の計算（注意の計算を分けて行う）を差し替えている。差し替えた内容は `ot/textseg.py` の `_chunked_attention` にある。
