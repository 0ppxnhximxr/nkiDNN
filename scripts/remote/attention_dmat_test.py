"""SBUF->SBUF dma_transpose로 [128 q, 128 d] bf16 블록을 [128 d, 128 q]로 바꾸는 것이 칩에서 맞는지 본다.

    NEURON_RT_VISIBLE_CORES=3 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/attention_dmat_test.py --mode device --out <dir>
"""
import argparse
import os
import sys

import ml_dtypes
import numpy as np

import nki
import nki.isa as nisa
import nki.language as nl

BF16 = ml_dtypes.bfloat16


@nki.jit
def dmat(x, rows, dge):
    # x: [128, nb*128]. 블록 j를 전치해 y[:, j*128:(j+1)*128]에 쓴다. rows<128이면 앞 rows행만.
    P, F = x.shape
    nb = F // P
    y = nl.ndarray((P, F), dtype=x.dtype, buffer=nl.shared_hbm)
    xs = nl.ndarray((P, F), dtype=x.dtype, buffer=nl.sbuf)
    ys = nl.ndarray((P, F), dtype=x.dtype, buffer=nl.sbuf)
    nisa.memset(dst=ys, value=0.0)
    nisa.dma_copy(dst=xs, src=x)
    kw = {} if dge == "auto" else {"dge_mode": nisa.dge_mode.hwdge}
    for j in range(nb):
        nisa.dma_transpose(dst=ys[0:P, j * P:j * P + rows], src=xs[0:rows, j * P:(j + 1) * P], **kw)
    nisa.dma_copy(dst=y, src=ys)
    return y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["sim", "device"], default="device")
    p.add_argument("--nb", type=int, default=4)
    p.add_argument("--rows", type=int, default=128)
    p.add_argument("--dge", default="auto")
    p.add_argument("--out", default=os.path.expanduser("~/nkidnn/out/art/dmat"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.environ["NKI_ARTIFACTS_DIR"] = a.out
    x = np.random.default_rng(0).standard_normal((128, a.nb * 128)).astype(np.float32).astype(BF16)
    run = nki.simulate(dmat) if a.mode == "sim" else (lambda *args, **kw: nki.execute(dmat, *args, **kw))
    y = np.asarray(run(x, rows=a.rows, dge=a.dge))
    ref = np.zeros_like(x.astype(np.float32))
    for j in range(a.nb):
        ref[:, j * 128:j * 128 + a.rows] = x[0:a.rows, j * 128:(j + 1) * 128].astype(np.float32).T
    err = np.abs(y.astype(np.float32) - ref).max()
    print("max_abs_err", float(err), "ok" if err == 0 else "MISMATCH")


if __name__ == "__main__":
    sys.exit(main())
