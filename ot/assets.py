"""初回起動時に、モデル・実行ファイル・フォントを、それぞれの公開元から取ってくる。

このリポジトリ（コード）にはモデルを入れない。取ってくるファイルは公開元のものをそのまま使い、
SHA-256 で公開元のファイルと同じかを確かめる。ライセンスは licenses/THIRD_PARTY_NOTICES.md と、
取ってきたときに runtime/licenses に置くライセンス文を見ること。

PLaMo 3 Translate は Preferred Networks の PLaMo コミュニティライセンス（Built with PLaMo）。
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from .server import ROOT, child_cmd

RUNTIME = ROOT / "runtime"
HF = "https://huggingface.co"
GF = "https://github.com/google/fonts/raw/main/ofl"
LLAMA_TAG = "b13132"
HISAM_COMMIT = "69009434d4dba5541f228d8f5acb0754c333d417"
PLAMO_LICENSE = [(f"{HF}/pfnet/plamo-3-translate-0.8b-GGUF/resolve/main/LICENSE/ja", "licenses/PLaMo_LICENSE_ja.txt"),
                 (f"{HF}/pfnet/plamo-3-translate-0.8b-GGUF/resolve/main/LICENSE/en", "licenses/PLaMo_LICENSE_en.txt")]
CONSENT = ROOT / "cache" / "plamo_consent.json"
PLAMO_REGISTER = "https://forms.gle/mTL8tBLrMYXKNZD56"
PROGRESS = None          # ダウンロードの進み具合を受け取る関数 (名前, 取ったバイト, 全体のバイト)。準備の窓（ot/startup.py）が使う


@dataclass
class Asset:
    name: str                 # 画面に出す名前
    dest: str                 # runtime からの置き場所（zip なら展開先のフォルダ）
    url: str
    license: str
    group: str                # core（翻訳・読み取り・フォント）/ gpu（GPU で翻訳）/ picture（写真の上の文字）
    size: int = 0             # バイト（分からなければ 0）
    sha256: str = ""          # 公開元のファイルの SHA-256（zip などで分からなければ空）
    zip_root: str = ""        # zip の中の、展開したいフォルダ（空なら zip の中身をそのまま）
    extra: list = field(default_factory=list)   # 一緒に取ってくる小さなファイル [(url, dest)]（ライセンス文など）
    check: str = ""           # zip のとき、そろっているかを見るファイル（runtime からの場所）


ASSETS = [
    Asset("翻訳モデル PLaMo 3 Translate 0.8B（Q4_K_M、Preferred Networks）",
          "models/plamo-3-translate-0.8b-Q4_K_M.gguf",
          f"{HF}/pfnet/plamo-3-translate-0.8b-GGUF/resolve/main/plamo-3-translate-0.8b-Q4_K_M.gguf",
          "PLaMo コミュニティライセンス（Built with PLaMo）", "core", 573126848,
          "70891ec70dc7ab4205745a38307867c2881b99239f20327927633abfe4bc9ec6",
          extra=[(f"{HF}/pfnet/plamo-3-translate-0.8b-GGUF/resolve/main/LICENSE/ja", "licenses/PLaMo_LICENSE_ja.txt"),
                 (f"{HF}/pfnet/plamo-3-translate-0.8b-GGUF/resolve/main/LICENSE/en", "licenses/PLaMo_LICENSE_en.txt")]),
    Asset("翻訳サーバー llama.cpp（CPU 版）", "llama.cpp",
          f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-win-cpu-x64.zip",
          "MIT", "core", check="llama.cpp/llama-server.exe"),
    Asset("翻訳サーバー llama.cpp（GPU 版・Vulkan）", "llama.cpp-vulkan",
          f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-win-vulkan-x64.zip",
          "MIT", "gpu", check="llama.cpp-vulkan/llama-server.exe"),
    Asset("文字の検出 PP-OCRv6 small（PaddlePaddle）", "ocr/det_small/inference.onnx",
          f"{HF}/PaddlePaddle/PP-OCRv6_small_det_onnx/resolve/main/inference.onnx", "Apache-2.0", "core", 9880512,
          "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e",
          extra=[(f"{HF}/PaddlePaddle/PP-OCRv6_small_det_onnx/resolve/main/inference.yml", "ocr/det_small/inference.yml")]),
    Asset("文字の認識 PP-OCRv6 medium（PaddlePaddle）", "ocr/rec_medium/inference.onnx",
          f"{HF}/PaddlePaddle/PP-OCRv6_medium_rec_onnx/resolve/main/inference.onnx", "Apache-2.0", "core", 76554979,
          "9c09abf0957f7968c7586464b7397b84ad2387a0497a351af40e9acc71b673ba",
          extra=[(f"{HF}/PaddlePaddle/PP-OCRv6_medium_rec_onnx/resolve/main/inference.yml", "ocr/rec_medium/inference.yml")]),
    Asset("フォント Noto Sans JP", "fonts/NotoSansJP[wght].ttf", f"{GF}/notosansjp/NotoSansJP%5Bwght%5D.ttf",
          "OFL-1.1", "core", 9589900, "c2f3b4d463500a2ddcd3849cded1fceeb9fd6d1c32e6cbecd568453ba50fc68f"),
    Asset("フォント Noto Serif JP", "fonts/NotoSerifJP[wght].ttf", f"{GF}/notoserifjp/NotoSerifJP%5Bwght%5D.ttf",
          "OFL-1.1", "core", 13574352, "2fd527ba12b6a44ec30d796d633360da0aeba6c5d4af1304ce12bb4dc15a7dfc"),
    Asset("フォント Dela Gothic One", "fonts/DelaGothicOne-Regular.ttf", f"{GF}/delagothicone/DelaGothicOne-Regular.ttf",
          "OFL-1.1", "core", 2508848, "4ff87a0965f1b0505e5a2c58424bc6ad3cff27e56a82f21c2fc9d6b0e3857ee2"),
    Asset("フォント M PLUS Rounded 1c（Medium）", "fonts/MPLUSRounded1c-Medium.ttf",
          f"{GF}/mplusrounded1c/MPLUSRounded1c-Medium.ttf", "OFL-1.1", "core", 3432376,
          "8c4bf1b2b3ec7eb1956b0603197a95dafa5981e4b17053f7948d149ecc37972d"),
    Asset("フォント M PLUS Rounded 1c（Bold）", "fonts/MPLUSRounded1c-Bold.ttf",
          f"{GF}/mplusrounded1c/MPLUSRounded1c-Bold.ttf", "OFL-1.1", "core", 3542384,
          "c698330e24aadd0da80cab1f321eee9c052d41b66ef84e7e5379e81fb084a890"),
    Asset("フォント M PLUS Rounded 1c（ExtraBold）", "fonts/MPLUSRounded1c-ExtraBold.ttf",
          f"{GF}/mplusrounded1c/MPLUSRounded1c-ExtraBold.ttf", "OFL-1.1", "core", 3628252,
          "990f04475a93ef0c7a3fadbaa3307d449172c75ca7c0f9bd754c614b93190e15"),
    Asset("フォント Klee One（Regular）", "fonts/KleeOne-Regular.ttf", f"{GF}/kleeone/KleeOne-Regular.ttf",
          "OFL-1.1", "core", 8724204, "bf4063f030cc2ae6adf0a11424a1888e5c0eb4438f1f6d02f52294af868e9b3a"),
    Asset("フォント Klee One（SemiBold）", "fonts/KleeOne-SemiBold.ttf", f"{GF}/kleeone/KleeOne-SemiBold.ttf",
          "OFL-1.1", "core", 8905128, "b031ec426c23ca1143ef1f7d58bee7a79efe119ed654152f121c922202b303fd"),
    Asset("フォント Yusei Magic", "fonts/YuseiMagic-Regular.ttf", f"{GF}/yuseimagic/YuseiMagic-Regular.ttf",
          "OFL-1.1", "core", 3134968, "82098615f39ed9da6a8ccc674b9006e49c70dd5b775a7a1697f6bedd22ce25a2"),
    Asset("文字の塗り分け Hi-SAM のコード（ymy-k/Hi-SAM）", "hisam/src",
          f"https://github.com/ymy-k/Hi-SAM/archive/{HISAM_COMMIT}.zip", "Apache-2.0", "picture",
          zip_root=f"Hi-SAM-{HISAM_COMMIT}", check="hisam/src/hi_sam/modeling/build.py"),
    Asset("文字の塗り分け Hi-SAM SAM-TS-B（TextSeg で学習した重み）", "hisam/src/pretrained_checkpoint/sam_tss_b_textseg.pth",
          f"{HF}/GoGiants1/Hi-SAM/resolve/main/sam_tss_b_textseg.pth", "Apache-2.0", "picture", 50217987,
          "fa59d9c5ab9bdb7fbdb35b523bf3d64dbc8d00305e63fb9b23d742ddb00e4790"),
    Asset("Segment Anything ViT-B（Meta、Hi-SAM の土台）", "hisam/src/pretrained_checkpoint/sam_vit_b_01ec64.pth",
          "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth", "Apache-2.0", "picture", 375042383,
          "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"),
    Asset("消し跡の補完 LaMa（Samsung Research、ONNX 版）", "inpaint/lama_fp32.onnx",
          f"{HF}/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx", "Apache-2.0", "picture", 208044816,
          "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6"),
    Asset("消し跡の補完 MI-GAN（Picsart AI Research）", "inpaint/migan_pipeline_v2.onnx",
          f"{HF}/andraniksargsyan/migan/resolve/main/migan_pipeline_v2.onnx", "MIT", "picture", 28079181,
          "6f1f3530a1a2324b19752018ce756088b07973cda8d7d890034ace5c8a48c40b",
          extra=[(f"{HF}/andraniksargsyan/migan/resolve/main/LICENSE", "inpaint/MIGAN_LICENSE.txt")]),
]


def _have(a: Asset) -> bool:
    p = RUNTIME / a.dest
    if a.url.endswith(".zip"):
        return (RUNTIME / a.check).exists()
    return p.exists() and (not a.size or p.stat().st_size == a.size)


def missing(groups: set[str]) -> list[Asset]:
    return [a for a in ASSETS if a.group in groups and not _have(a)]


def _download(url: str, dest: Path, size: int = 0, sha256: str = "", label: str = "") -> None:
    import requests
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    h = hashlib.sha256()
    with requests.get(url, stream=True, timeout=60, allow_redirects=True) as r:
        r.raise_for_status()
        total = size or int(r.headers.get("content-length") or 0)
        got, last = 0, -1
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                h.update(chunk)
                got += len(chunk)
                if PROGRESS is not None:
                    PROGRESS(label, got, total)
                if total:
                    pct = got * 100 // total
                    if pct // 10 != last // 10:
                        print(f"  {label} {pct}%（{got / 2**20:.0f} / {total / 2**20:.0f} MB）", flush=True)
                        last = pct
    if sha256 and h.hexdigest() != sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{label}: ファイルが公開元のものと一致しません（SHA-256 が違う）。取り直してください")
    tmp.replace(dest)


def _fetch(a: Asset) -> None:
    dest = RUNTIME / a.dest
    if a.url.endswith(".zip"):
        z = RUNTIME / "_download" / Path(a.url).name
        _download(a.url, z, label=a.name)
        tmp = RUNTIME / "_download" / (z.stem + "_x")
        shutil.rmtree(tmp, ignore_errors=True)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(tmp)
        src = tmp / a.zip_root if a.zip_root else tmp
        dest.mkdir(parents=True, exist_ok=True)
        for item in src.iterdir():
            target = dest / item.name
            if target.exists():
                continue                 # すでに置いてあるもの（取ってきた重みなど）は上書きしない
            shutil.move(str(item), str(target))
        shutil.rmtree(tmp, ignore_errors=True)
        z.unlink(missing_ok=True)
    else:
        _download(a.url, dest, a.size, a.sha256, a.name)
    for url, rel in a.extra:
        p = RUNTIME / rel
        if not p.exists():
            _download(url, p, label=Path(rel).name)


def _after() -> None:
    """取ってきたものから、このアプリ用のファイルを作る（作れる部品が入っているときだけ）。"""
    rec = RUNTIME / "ocr" / "rec_medium"
    if (rec / "inference.onnx").exists() and not (rec / "inference_argmax.onnx").exists():
        try:
            subprocess.run(child_cmd("tools/make_argmax_model.py"), check=True)
        except Exception as e:
            print("読み取りの高速版モデルを作れませんでした（なくても動きます）:", e)
    hisam = RUNTIME / "hisam"
    if (hisam / "src" / "pretrained_checkpoint" / "sam_tss_b_textseg.pth").exists() \
            and not (hisam / "sam_ts_b_textseg.onnx").exists():
        try:
            import torch  # noqa: F401
        except Exception:
            print("PyTorch が入っていないので、文字の塗り分けの ONNX 版は作りません（CUDA 版だけで動きます）")
            return
        print("文字の塗り分けの ONNX 版を作ります（初回だけ、数分かかります）")
        try:
            subprocess.run(child_cmd("tools/export_hisam_onnx.py"), check=True)
        except Exception as e:
            print("ONNX 版を作れませんでした（CUDA 版があれば動きます）:", e)


# ---- PLaMo のライセンスへの同意 ----

def plamo_license() -> str:
    """PLaMo コミュニティライセンスの日本語の全文（公開元から取ってくる）。"""
    for url, rel in PLAMO_LICENSE:
        p = RUNTIME / rel
        if not p.exists():
            _download(url, p, label=Path(rel).name)
    return (RUNTIME / PLAMO_LICENSE[0][1]).read_text(encoding="utf-8")


def _license_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def consented() -> bool:
    """今のライセンス文に同意済みか（ライセンス文が変わったら、もう一度聞く）。"""
    import json
    try:
        saved = json.loads(CONSENT.read_text(encoding="utf-8"))
        text = (RUNTIME / PLAMO_LICENSE[0][1]).read_text(encoding="utf-8")
        return saved.get("sha256") == _license_hash(text)
    except Exception:
        return False


def record_consent(text: str) -> None:
    import json
    import time
    CONSENT.parent.mkdir(parents=True, exist_ok=True)
    CONSENT.write_text(json.dumps({"license": "PLaMo Community License", "sha256": _license_hash(text),
                                   "agreed_at": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False),
                       encoding="utf-8")


CONSENT_NOTE = (
    "翻訳には Preferred Networks の PLaMo 3 Translate を使います（Built with PLaMo）。\n"
    "使うには、下の PLaMo コミュニティライセンスに同意する必要があります。\n"
    "・商業目的（会社などの組織の中での利用を含む）で使う場合は、事前に PFN の公式ページでの登録が必要です: "
    + PLAMO_REGISTER + "\n"
    "・直近の事業年度の売上が 10 億円を超える会社などは、商業目的では使えません（PFN から別途ライセンスが必要）。\n"
    "・翻訳した文章（生成物）を公表するときは、PLaMo で生成したものだと明示します。")


def _ask_console(text: str) -> bool:
    print("=" * 70)
    print(CONSENT_NOTE)
    print("=" * 70)
    print(text)
    print("=" * 70)
    try:
        ans = input("PLaMo コミュニティライセンスに同意しますか？ [y/N]: ")
        return ans.strip().lstrip("\ufeff").strip().lower() in ("y", "yes")     # パイプで渡すと先頭に BOM が付くことがある
    except EOFError:
        return False


def needs_setup(groups: set[str]) -> bool:
    """初回の準備（取得・同意）がまだ要るか。"""
    return not consented() or bool(missing(groups))


def ensure(groups: set[str], ask=None) -> bool:
    """groups の部品で足りないものを取ってくる。足りていれば何もしない。取り終えたら True。
    翻訳モデル（PLaMo）を使う前に、PLaMo コミュニティライセンスへの同意を ask(ライセンス文) で聞く（初回だけ。
    ライセンス文が変わったときはもう一度）。ask を渡さなければコンソールで聞く。同意しなければ何も取らずに False。"""
    if "core" in groups and not consented():
        text = plamo_license()
        if not (ask or _ask_console)(text):
            print("PLaMo コミュニティライセンスに同意しなかったので、翻訳モデルを使いません")
            return False
        record_consent(text)
    todo = missing(groups)
    if todo:
        total = sum(a.size for a in todo)
        print("初回の準備: 次のものを、それぞれの公開元から取ってきます"
              + ((f"（合計 約 {total / 2**30:.1f} GB）" if total >= 2**30 else f"（合計 約 {total / 2**20:.0f} MB）")
                 if total else ""))
        for a in todo:
            print(f"  ・{a.name}　{a.license}" + (f"　{a.size / 2**20:.0f} MB" if a.size else ""))
        print("  ライセンスは licenses/THIRD_PARTY_NOTICES.md を見てください。翻訳は PLaMo を使っています（Built with PLaMo）。")
        for a in todo:
            print(f"取得中: {a.name}", flush=True)
            _fetch(a)
    _after()
    return not missing(groups)


if __name__ == "__main__":
    # python -m ot.assets [--no-picture] [--no-gpu]: アプリを起動せずに、取ってくるだけ
    g = {"core"}
    if "--no-gpu" not in sys.argv:
        g.add("gpu")
    if "--no-picture" not in sys.argv:
        g.add("picture")
    print("そろいました" if ensure(g) else "まだ足りないものがあります")
