"""作った exe（dist/bafelier_PLaMo1）を、配る zip にまとめる。

  python tools/package_exe.py [版の名前]      → out/release/bafelier_PLaMo1-<版>-win64.zip

入れるもの: bafelier_PLaMo1.exe と _internal（exe の隣の runtime/・cache/ は手元のものなので入れない）。
exe に入っている Python のライブラリ（PyTorch・PySide6・OpenCV など）のライセンス文を、それぞれの
配布物（dist-info）から集めて _internal/licenses/python_packages/ に入れる。
"""
from __future__ import annotations

import importlib.metadata as md
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist" / "bafelier_PLaMo1"
LIC = re.compile(r"(^|/)(LICEN[CS]E|COPYING|NOTICE|AUTHORS|ThirdPartyNotices|THIRD_PARTY)[^/]*$", re.I)


def bundled_names(internal: Path) -> set[str]:
    return {p.name.split(".")[0].lower() for p in internal.iterdir()}


def collect_licenses(internal: Path) -> int:
    out = internal / "licenses" / "python_packages"
    shutil.rmtree(out, ignore_errors=True)
    have = bundled_names(internal)
    n = 0
    for d in md.distributions():
        files = d.files or []
        tops = {str(f).split("/")[0].split(".")[0].lower() for f in files
                if not str(f).split("/")[0].endswith((".dist-info", ".data"))}
        if not tops & have:
            continue
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", d.metadata["Name"] or "unknown")
        lic = [f for f in files if ".dist-info/" in str(f) and LIC.search(str(f))]
        meta = d.metadata.get("License-Expression") or d.metadata.get("License") or ""
        dst = out / f"{name}-{d.version}"
        dst.mkdir(parents=True, exist_ok=True)
        for f in lic:
            src = Path(d.locate_file(f))
            if src.is_file():
                rel = str(f).split(".dist-info/", 1)[1]
                (dst / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst / rel)
        if not lic:
            (dst / "LICENSE_INFO.txt").write_text(
                f"{name} {d.version}\nLicense (from package metadata): {meta.strip()[:2000] or 'unknown'}\n"
                f"Home: {d.metadata.get('Home-page') or ''}\n", encoding="utf-8")
        n += 1
    py = Path(sys.base_prefix) / "LICENSE.txt"                 # Python 本体（python312.dll）のライセンス
    if py.exists():
        dst = out / f"Python-{sys.version.split()[0]}"
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(py, dst / "LICENSE.txt")
        n += 1
    return n


def main():
    ver = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if not (DIST / "bafelier_PLaMo1.exe").exists():
        sys.exit("dist/bafelier_PLaMo1 がありません。先に pyinstaller bafelier_PLaMo1.spec で作ってください")
    internal = DIST / "_internal"
    print("ライセンス文:", collect_licenses(internal), "個のライブラリ")
    rel = ROOT / "out" / "release"
    rel.mkdir(parents=True, exist_ok=True)
    zp = rel / f"bafelier_PLaMo1-{ver}-win64.zip"
    top = "bafelier_PLaMo1"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.write(DIST / "bafelier_PLaMo1.exe", f"{top}/bafelier_PLaMo1.exe")
        for f in sorted(internal.rglob("*")):
            if f.is_file():
                z.write(f, f"{top}/{f.relative_to(DIST).as_posix()}")
    print(zp, round(zp.stat().st_size / 2**30, 2), "GB")


if __name__ == "__main__":
    main()
