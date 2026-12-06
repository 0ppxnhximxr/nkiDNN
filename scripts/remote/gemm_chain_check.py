"""gemm_fm_chain2(두 선형층 + GELU 융합 예)를 시뮬레이터/Trn2에서 NumPy fp32 기준과 대조한다.

    NEURON_LOGICAL_NC_CONFIG=2 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/gemm_chain_check.py --mode sim
    NEURON_RT_VISIBLE_CORES=2 NEURON_LOGICAL_NC_CONFIG=2 bash ~/nkidnn/remote/run.sh \
        ~/nkidnn/remote/gemm_chain_check.py --mode device

기준값 두 개를 낸다. ref_fp32는 중간값도 fp32로 둔 것, ref_hbf16은 중간값 h를 커널처럼
bf16로 반올림한 것. 합격 판정은 ref_fp32 기준 상대 L2 < 3e-3이다.
"""

import argparse
import json
import os
import sys

import ml_dtypes
import numpy as np

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))

import nki  # noqa: E402

from nkidnn.kernels.gemm_chain import gemm_fm_chain2  # noqa: E402

BF16 = ml_dtypes.bfloat16


def gelu_tanh(v):
    return 0.5 * v * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (v + 0.044715 * v ** 3)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["sim", "device"], required=True)
    p.add_argument("--d-in", type=int, default=384)
    p.add_argument("--d-hid", type=int, default=640)
    p.add_argument("--d-out", type=int, default=256)
    p.add_argument("--tokens", type=int, default=1300)
    args = p.parse_args()

    rng = np.random.default_rng(1)
    f32 = np.float32
    x = rng.standard_normal((args.d_in, args.tokens)).astype(f32).astype(BF16)
    w1 = (rng.standard_normal((args.d_in, args.d_hid)) / np.sqrt(args.d_in)).astype(f32).astype(BF16)
    b1 = (0.5 * rng.standard_normal(args.d_hid)).astype(f32).astype(BF16)
    w2 = (rng.standard_normal((args.d_hid, args.d_out)) / np.sqrt(args.d_hid)).astype(f32).astype(BF16)
    b2 = (0.5 * rng.standard_normal(args.d_out)).astype(f32).astype(BF16)

    h = gelu_tanh(w1.astype(f32).T @ x.astype(f32) + b1.astype(f32)[:, None])
    ref = w2.astype(f32).T @ h + b2.astype(f32)[:, None]
    h16 = h.astype(BF16).astype(f32)
    ref16 = w2.astype(f32).T @ h16 + b2.astype(f32)[:, None]

    if args.mode == "sim":
        out = np.asarray(nki.simulate(gemm_fm_chain2)(x, w1, b1, w2, b2))
    else:
        out = np.asarray(nki.execute(gemm_fm_chain2, x, w1, b1, w2, b2))
    o = out.astype(f32)
    info = {"mode": args.mode, "d_in": args.d_in, "d_hid": args.d_hid, "d_out": args.d_out, "tokens": args.tokens,
            "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG", "(unset)"),
            "rel_l2_vs_fp32": float(np.linalg.norm(o - ref) / np.linalg.norm(ref)),
            "rel_l2_vs_hbf16": float(np.linalg.norm(o - ref16) / np.linalg.norm(ref16)),
            "finite": bool(np.isfinite(o).all())}
    info["pass"] = bool(info["finite"] and info["rel_l2_vs_fp32"] < 3e-3)
    print(json.dumps(info))
    sys.exit(0 if info["pass"] else 1)


if __name__ == "__main__":
    main()
