"""gemm_fm 커널을 시뮬레이터와 Trn2에서 돌려 NumPy 기준값과 대조한다. 인스턴스에서 실행한다.

    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/06_gemm_check.py --mode sim --tokens 1024
    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/06_gemm_check.py --mode device --tokens 4096

device 모드에서 재는 시간은 호스트에서 본 호출 시간이고 입출력 복사가 들어 있다.
디바이스 실행 시간은 프로파일(neuron-explorer)로 따로 잰다.
"""

import argparse
import json
import os
import sys
import time

import ml_dtypes
import numpy as np

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))

import nki  # noqa: E402

from nkidnn.kernels.gemm import gemm_fm  # noqa: E402

BF16 = ml_dtypes.bfloat16


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["sim", "device"], required=True)
    p.add_argument("--d-in", type=int, default=2048)
    p.add_argument("--d-out", type=int, default=2048)
    p.add_argument("--tokens", type=int, default=4096)
    p.add_argument("--iters", type=int, default=5)
    args = p.parse_args()

    rng = np.random.default_rng(0)
    x_T = rng.standard_normal((args.d_in, args.tokens)).astype(np.float32).astype(BF16)
    # 선형층 가중치 크기에 맞춰 출력이 1 근처가 되게 한다.
    w_T = (rng.standard_normal((args.d_in, args.d_out)) / np.sqrt(args.d_in)).astype(np.float32).astype(BF16)
    ref = w_T.astype(np.float32).T @ x_T.astype(np.float32)

    info = {
        "mode": args.mode, "d_in": args.d_in, "d_out": args.d_out, "tokens": args.tokens,
        "nki": getattr(nki, "__version__", "?"),
        "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG", "(unset)"),
        "target": os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE", "(unset)"),
        "gflop": round(2 * args.d_in * args.d_out * args.tokens / 1e9, 2),
    }

    if args.mode == "sim":
        t0 = time.time()
        out = np.asarray(nki.simulate(gemm_fm)(x_T, w_T))
        info["sim_s"] = round(time.time() - t0, 2)
    else:
        t0 = time.time()
        out = np.asarray(nki.execute(gemm_fm, x_T, w_T))
        info["first_call_s"] = round(time.time() - t0, 2)
        times = []
        for _ in range(args.iters):
            t0 = time.time()
            out = np.asarray(nki.execute(gemm_fm, x_T, w_T))
            times.append(round((time.time() - t0) * 1000, 1))
        info["call_ms"] = times

    diff = out.astype(np.float32) - ref
    info["rel_l2"] = float(np.linalg.norm(diff) / np.linalg.norm(ref))
    info["max_abs"] = float(np.abs(diff).max())
    info["out_dtype"] = str(out.dtype)
    info["finite"] = bool(np.isfinite(out.astype(np.float32)).all())
    # BF16 반올림만 남아야 한다. 유효 숫자 8비트면 상대 오차는 0.2% 안쪽이다.
    info["pass"] = bool(info["finite"] and info["rel_l2"] < 3e-3)
    print(json.dumps(info, indent=2))
    sys.exit(0 if info["pass"] else 1)


if __name__ == "__main__":
    main()
