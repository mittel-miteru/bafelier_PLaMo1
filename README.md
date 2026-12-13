---
license: mit
language:
- ja
- en
tags:
- translation
- screen-translation
- ocr
- text-removal
- inpainting
- plamo
- windows
---

# bafelier_PLaMo1 — 画面置き換え翻訳

**日本語** | [English](README_en.md)

Windows の画面に出ている英語を、**その場で日本語に置き換えて重ねる**常駐アプリです。
元の英語を消し、同じ位置・同じくらいの大きさ・似た色や書体で日本語を描くので、画面がそのまま日本語になったように見えます。
サムネイルやポスターのような、写真の上の飾り文字も置き換えます。

**Built with PLaMo** — 翻訳には Preferred Networks の [PLaMo 3 Translate 0.8B](https://huggingface.co/pfnet/plamo-3-translate-0.8b) を使っています（PLaMo コミュニティライセンス）。

## 使い方

1. 起動する（下の「exe で使う」か「Python で動かす」）
2. 翻訳したいウィンドウを手前にして **Ctrl+Alt+T**
3. もう一度 **Ctrl+Alt+T** で消える。スクロールなどで下の文字が変わった訳も、その訳だけ消える
4. 終了はタスクバーのトレイアイコンを右クリック →「終了」（「このアプリについて」にライセンスの表示があります）

## exe で使う（Python は要りません）

1. 次のどちらかから `bafelier_PLaMo1-v1.0-win64.zip`（約 2 GB）を落とす
   - GitHub: [Releases](https://github.com/mittel-miteru/bafelier_PLaMo1/releases/latest)
   - Hugging Face: [bafelier_PLaMo1-v1.0-win64.zip](https://huggingface.co/mittel/bafelier_PLaMo1/resolve/main/exe/bafelier_PLaMo1-v1.0-win64.zip)
2. zip を好きな場所に展開して、`bafelier_PLaMo1\bafelier_PLaMo1.exe` を起動する
3. 初回は PLaMo のライセンスへの同意の画面が出たあと、モデルなど（約 1.4 GB）を取ってきて、この PC で速く動く装置を測ります（数分。進み具合を小さな窓に出します）
4. 「準備ができました」と出たら、トレイに「訳」のアイコンが出ています。あとは **Ctrl+Alt+T**

- 取ってきたモデルや設定は、exe と同じフォルダの `runtime\`・`cache\` に置きます。消すときはフォルダごと消してください
- 署名していない exe なので、初回に「Windows によって PC が保護されました」と出ることがあります。「詳細情報」→「実行」で起動できます
- exe には NVIDIA の GPU 用の PyTorch（CUDA）が入っています。NVIDIA 以外の GPU や GPU の無い PC でも動きます（遅い方の動かし方を自動で使います）
- オプション（下の「主なオプション」）は、exe のショートカットのリンク先の後ろに付けて使えます

## 動く環境

- Windows 10（2004 以降）／ 11
- Python 3.12（Python で動かすとき）
- GPU は無くても動きます（翻訳と文字の読み取りは CPU でも動く）。ただし**写真の上の文字（サムネイルなど）をきれいに置き換えるには GPU が必要**です。
  - NVIDIA の GPU（専用メモリ 3GB 以上）があれば CUDA で、それ以外の GPU は DirectML で動かします。初回に、その PC で一番速い動かし方を測って選びます。
  - GPU が無い PC では `--no-picture` を付けると、写真の上の文字は訳さずに残します。

## Python で動かす

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
# NVIDIA の GPU がある場合（写真の上の文字を CUDA で速く処理する）
.\.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python -m ot.app
```

**初回の起動**で、モデル・翻訳サーバー・フォントを、それぞれの公開元から自動で取ってきます（約 1.4 GB）。
このリポジトリにはモデルを入れていません。取ってきたファイルは、公開元のファイルと同じかを SHA-256 で確かめます。
取ってくるものと入手元・ライセンスは [ot/assets.py](ot/assets.py) と [licenses/THIRD_PARTY_NOTICES.md](licenses/THIRD_PARTY_NOTICES.md) にあります。
アプリを起動せずに取ってくるだけなら `python -m ot.assets` です。

| 取ってくるもの | 入手元 | ライセンス |
|---|---|---|
| PLaMo 3 Translate 0.8B（GGUF・Q4_K_M） | Hugging Face `pfnet/plamo-3-translate-0.8b-GGUF` | PLaMo コミュニティライセンス |
| llama.cpp（翻訳サーバー、CPU 版・Vulkan 版） | GitHub `ggml-org/llama.cpp` のリリース | MIT |
| PP-OCRv6 small（文字の検出・認識） | Hugging Face `PaddlePaddle/PP-OCRv6_small_det_onnx`・`_rec_onnx` | Apache-2.0 |
| Hi-SAM SAM-TS-B（文字の塗り分け）＋ Segment Anything ViT-B | GitHub `ymy-k/Hi-SAM`、Hugging Face `GoGiants1/Hi-SAM`、Meta | Apache-2.0 |
| LaMa（消し跡の補完、ONNX 版） | Hugging Face `Carve/LaMa-ONNX` | Apache-2.0 |
| MI-GAN（消し跡の補完） | Hugging Face `andraniksargsyan/migan` | MIT |
| Noto Sans JP・Noto Serif JP・Dela Gothic One・M PLUS Rounded 1c・Klee One・Yusei Magic | GitHub `google/fonts` | SIL OFL 1.1 |

## PLaMo のライセンスへの同意（初回だけ）

翻訳モデル PLaMo 3 Translate は、Preferred Networks の **PLaMo コミュニティライセンス**で提供されています。
初回の起動時にライセンスの全文を表示するので、同意してから使ってください（同意しないと翻訳モデルを取ってきません）。
ライセンスの文面が変わったときは、もう一度聞きます。同意の記録は `cache/plamo_consent.json` です。

使う人それぞれが守ること（詳しくはライセンスの全文）:
- **商業目的**（会社などの組織の中での利用も含む）で使う場合は、事前に [PFN の公式登録ページ](https://forms.gle/mTL8tBLrMYXKNZD56)で登録する
- 直近の事業年度の売上が 10 億円を超える会社などは、商業目的では使えない（PFN から別途ライセンスが必要）
- 翻訳した文章を公表するときは、PLaMo で生成したものだと明示する

## 主なオプション

| オプション | 意味 |
|---|---|
| `--no-picture` | 写真の上の文字を訳さない（Hi-SAM・LaMa を使わない。GPU が無いとき） |
| `--device cpu` / `gpu` / `auto` | 翻訳と読み取りに使う装置（既定は測って速い方） |
| `--verbose` | 訳した時間や、訳が消えた理由を表示する |
| `--no-memory` | 訳の記憶（`cache/translations.sqlite`）を残さない |

## できないこと・苦手なこと

- 円弧に沿って曲がった文字、一部が物に隠れた文字は読めないので、英語のまま残します
- 読める大きさ（8px 以上）で元の文字の枠に収まらない訳は描かず、英語のまま残します
- 翻訳は小さなモデルなので、文脈の取り違えが残ることがあります

## ライセンス

- このリポジトリのコード: MIT ライセンス（[LICENSE](LICENSE)）。MIT が対象にするのはこのリポジトリのコードだけで、初回に取ってくるモデル・フォント・プログラムには、それぞれのライセンスが適用されます。
- 使っているモデル・フォント・プログラムのライセンスは [licenses/THIRD_PARTY_NOTICES.md](licenses/THIRD_PARTY_NOTICES.md) と `licenses/texts/` に、PLaMo のライセンス全文は初回に `runtime/licenses/` に取ってきます。
- exe には Python と、PyTorch・PySide6（LGPL-3.0）・OpenCV・ONNX Runtime などのライブラリ（PyTorch に含まれる NVIDIA CUDA の実行ファイルを含む）が入っています。それぞれのライセンス文は exe のフォルダの `_internal\licenses\python_packages\` にあります。
- このアプリは Preferred Networks・Google・Meta・Samsung・Picsart・PaddlePaddle とは関係ありません。
