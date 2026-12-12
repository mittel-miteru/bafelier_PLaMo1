import os

# numpy の行列計算ライブラリ（OpenBLAS）は CPU のコア数ぶんの作業領域を最初に確保し、
# それだけで 300MB 以上になる。このアプリは行列計算をほとんどしないので 1 スレッドにする
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
