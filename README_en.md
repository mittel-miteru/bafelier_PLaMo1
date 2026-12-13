# bafelier_PLaMo1 — in-place screen translator (English → Japanese)

[日本語](README.md) | **English**

A resident Windows app that **replaces English text on your screen with Japanese, in place**.
It erases the original English and draws the Japanese translation at the same position, at a similar size, in a similar color and typeface, so the screen looks as if it had been in Japanese all along.
It also handles decorative text on top of photos and illustrations, such as video thumbnails and posters.

**Built with PLaMo** — translation uses [PLaMo 3 Translate 0.8B](https://huggingface.co/pfnet/plamo-3-translate-0.8b) by Preferred Networks, under the PLaMo Community License.

> The app translates **from English into Japanese** and its own messages (console, dialogs) are in Japanese.

## How to use

1. Start the app (see "Using the exe" or "Running with Python" below)
2. Bring the window you want to translate to the front and press **Ctrl+Alt+T**
3. Press **Ctrl+Alt+T** again to clear it. If you scroll or the text under a translation changes, only that translation disappears
4. To quit, right-click the tray icon in the taskbar → 「終了」 (Quit). 「このアプリについて」 (About) shows the license information

## Using the exe (no Python needed)

1. Download `bafelier_PLaMo1-v1.1-win64.zip` (about 2 GB) from either
   - GitHub: [Releases](https://github.com/mittel-miteru/bafelier_PLaMo1/releases/latest)
   - Hugging Face: [bafelier_PLaMo1-v1.1-win64.zip](https://huggingface.co/mittel/bafelier_PLaMo1/resolve/main/exe/bafelier_PLaMo1-v1.1-win64.zip)
2. Extract the zip anywhere and start `bafelier_PLaMo1\bafelier_PLaMo1.exe`
3. On first run, after you agree to the PLaMo license, the app downloads the models (about 1.4 GB) and measures which device runs fastest on your PC (a few minutes; a small window shows the progress)
4. When it says it is ready (準備ができました), the 「訳」 icon is in the tray. Press **Ctrl+Alt+T**

- Downloaded models and settings go into `runtime\` and `cache\` next to the exe. To remove the app, delete the whole folder
- The exe is not code-signed, so Windows may show "Windows protected your PC" on first start. Click "More info" → "Run anyway"
- The exe includes PyTorch for NVIDIA GPUs (CUDA). It also runs on other GPUs and on PCs without a GPU (it automatically uses a slower method)
- Options (see "Main options") can be added after the target of a shortcut to the exe

## Requirements

- Windows 10 (version 2004 or later) / 11
- Python 3.12 (when running with Python)
- A GPU is optional (translation and text recognition also run on the CPU). However, **a GPU is required to replace text on top of pictures (thumbnails etc.) cleanly**.
  - NVIDIA GPUs with 3 GB or more of dedicated memory run it with CUDA; other GPUs use DirectML. On first run the app measures which way is fastest on your PC and picks it.
  - On PCs without a GPU, add `--no-picture` to leave text on pictures untranslated.

## Running with Python

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
# With an NVIDIA GPU (processes text on pictures quickly with CUDA)
.\.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python -m ot.app
```

On **first run**, the models, the translation server and the fonts are downloaded automatically from their original publishers (about 1.4 GB).
This repository contains no models. Each downloaded file is checked against the publisher's file with SHA-256.
What is downloaded, from where and under which license is listed in [ot/assets.py](ot/assets.py) and [licenses/THIRD_PARTY_NOTICES.md](licenses/THIRD_PARTY_NOTICES.md).
To download without starting the app, run `python -m ot.assets`.

| Downloaded on first run | Source | License |
|---|---|---|
| PLaMo 3 Translate 0.8B (GGUF, Q4_K_M) | Hugging Face `pfnet/plamo-3-translate-0.8b-GGUF` | PLaMo Community License |
| llama.cpp (translation server, CPU and Vulkan builds) | GitHub releases of `ggml-org/llama.cpp` | MIT |
| PP-OCRv6 small (text detection) and medium (text recognition) | Hugging Face `PaddlePaddle/PP-OCRv6_small_det_onnx`, `PP-OCRv6_medium_rec_onnx` | Apache-2.0 |
| Hi-SAM SAM-TS-B (text segmentation) + Segment Anything ViT-B | GitHub `ymy-k/Hi-SAM`, Hugging Face `GoGiants1/Hi-SAM`, Meta | Apache-2.0 |
| LaMa (inpainting the erased text, ONNX) | Hugging Face `Carve/LaMa-ONNX` | Apache-2.0 |
| MI-GAN (inpainting) | Hugging Face `andraniksargsyan/migan` | MIT |
| Noto Sans JP, Noto Serif JP, Dela Gothic One, M PLUS Rounded 1c, Klee One, Yusei Magic | GitHub `google/fonts` | SIL OFL 1.1 |

## Agreeing to the PLaMo license (first run only)

The translation model PLaMo 3 Translate is provided by Preferred Networks under the **PLaMo Community License**.
On first run the app shows the full license text; please use the app only after agreeing to it (if you do not agree, the translation model is not downloaded).
If the license text changes, you will be asked again. Your consent is recorded in `cache/plamo_consent.json`.
The license itself is in Japanese and English; the English text is downloaded to `runtime/licenses/PLaMo_LICENSE_en.txt`.

Each user is responsible for the following (see the full license for details):
- For **commercial use** (including use inside a company or other organization), register in advance on [PFN's official registration page](https://forms.gle/mTL8tBLrMYXKNZD56)
- Companies and others whose revenue in the most recent fiscal year exceeds JPY 1 billion may not use it commercially (a separate license from PFN is required)
- When you publish translated text, state that it was generated with PLaMo

## Main options

| Option | Meaning |
|---|---|
| `--no-picture` | Do not translate text on pictures (does not use Hi-SAM or LaMa; for PCs without a GPU) |
| `--device cpu` / `gpu` / `auto` | Device for translation and text recognition (default: measure and pick the faster one) |
| `--verbose` | Print how long each translation took and why translations were cleared |
| `--no-memory` | Do not keep the translation memory (`cache/translations.sqlite`) |

## Limitations

- Text that curves along an arc and text partly hidden behind objects cannot be read, so it stays in English
- A translation that cannot fit inside the original text's box at a readable size (8 px or more) is not drawn; the English stays
- The translation model is small, so it can still misread the context now and then

## License

- Code in this repository: MIT License ([LICENSE](LICENSE)). The MIT license covers only the code in this repository; the models, fonts and programs downloaded on first run are under their own licenses.
- Licenses of the models, fonts and programs used are in [licenses/THIRD_PARTY_NOTICES.md](licenses/THIRD_PARTY_NOTICES.md) (in Japanese) and `licenses/texts/`; the full PLaMo license is downloaded to `runtime/licenses/` on first run.
- The exe contains Python and libraries such as PyTorch, PySide6 (LGPL-3.0), OpenCV and ONNX Runtime (including the NVIDIA CUDA runtime files that ship with PyTorch). Their license texts are in `_internal\licenses\python_packages\` in the exe folder.
- This app is not affiliated with Preferred Networks, Google, Meta, Samsung, Picsart or PaddlePaddle.
