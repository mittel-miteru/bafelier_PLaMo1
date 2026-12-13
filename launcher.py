"""exe（PyInstaller）の入り口。ふだんは常駐アプリ（ot.app）を起動する。
--child <ot のモジュール名 | tools/xxx.py> [引数...] のときは、それを別プロセスとして動かす
（速さの測定や初回のモデル変換。exe には python が無いので、exe 自身が引き受ける。ot/server.py の child_cmd）。"""
import runpy
import sys
import warnings

if getattr(sys, "frozen", False):
    # PyInstaller は DLL を探す場所に _internal を足し、それが子プロセスにも引き継がれる。
    # すると llama-server.exe が _internal の古い msvcp140.dll などを読んで落ちる（0xC0000005）ので、元に戻す。
    # 自分のプロセスの中では _internal の DLL を引き続き探す（os.add_dll_directory は子プロセスに引き継がれない）。
    import ctypes
    import os
    ctypes.windll.kernel32.SetDllDirectoryW(None)
    os.add_dll_directory(sys._MEIPASS)
    # numpy.libs などの DLL は、PyInstaller が同じものを 1 か所にまとめるので、onnx.libs が無くなる。全部の *.libs を探す場所に足す
    import glob
    for d in glob.glob(os.path.join(sys._MEIPASS, "*.libs")):
        os.add_dll_directory(d)

if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        warnings.simplefilter("ignore")
        import os

        def _std(n: int):
            # 黒い画面を出さない exe では sys.stdout・stderr が無い。親が渡したパイプがあればそこに書く。
            # 親もログ窓のないアプリで何も渡さなかったとき（初回のモデル変換など）は、渡された先が無いので捨てる
            import ctypes
            import msvcrt
            h = ctypes.windll.kernel32.GetStdHandle(n)
            try:
                return open(msvcrt.open_osfhandle(h, 0), "w", encoding="utf-8")
            except OSError:
                return open(os.devnull, "w", encoding="utf-8")

        if sys.stdout is None:
            sys.stdout = _std(-11)
        else:
            sys.stdout.reconfigure(encoding="utf-8")     # 親は結果を UTF-8 で読む（python -X utf8 と同じ）
        if sys.stderr is None:
            sys.stderr = _std(-12)
        target = sys.argv[2]
        sys.argv = [target] + sys.argv[3:]
        if target.endswith(".py"):
            from ot.server import RES
            runpy.run_path(str(RES / target), run_name="__main__")
        else:
            runpy.run_module(target, run_name="__main__", alter_sys=True)
    else:
        from ot.app import main
        main()
