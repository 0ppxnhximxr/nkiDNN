"""어텐션 커널 설계 전에 엔진별 명령 비용을 칩에서 잰다. 인스턴스에서 실행한다.

    NEURON_RT_VISIBLE_CORES=3 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/attention_ubench.py --case act_psum --n 512 --out <dir>

한 case가 커널 하나다. 같은 명령을 여러 번 의존성 없이 이어 붙여, 프로파일에서
명령 간격(처리량)과 고정 비용을 읽는다. 값은 쓰레기여도 된다. 시간만 본다.
"""

import argparse
import os
import sys

import ml_dtypes
import numpy as np

import nki
import nki.isa as nisa
import nki.language as nl

P = 128
BF16 = ml_dtypes.bfloat16


@nki.jit
def ubench(x, case, n, reps):
    # x: [128, 4096] bf16. 출력은 결과가 지워지지 않게 하려는 것뿐이다.
    out = nl.ndarray((P, reps, n), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    x_sb = nl.ndarray((P, 4096), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    res = nl.ndarray((P, reps, n), dtype=nl.bfloat16, buffer=nl.sbuf)

    if case in ("act_psum", "dve_copy_psum", "act_psum_bias"):
        # n 원소 = n/512 bank. matmul로 PSUM을 채운다.
        ps = nl.ndarray((P, n), dtype=nl.float32, buffer=nl.psum)
        for j in range(n // 512):
            nisa.nc_matmul(dst=ps[0:P, j * 512:(j + 1) * 512], stationary=x_sb[0:P, 0:P],
                           moving=x_sb[0:P, j * 512:(j + 1) * 512])
        bias = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=bias, value=-3.0)
        for r in range(reps):
            if case == "act_psum":
                nisa.activation(dst=res[0:P, r, 0:n], op=nl.exp, data=ps[0:P, 0:n], bias=-3.0, scale=0.0625)
            elif case == "act_psum_bias":
                nisa.activation(dst=res[0:P, r, 0:n], op=nl.exp, data=ps[0:P, 0:n], bias=bias, scale=0.0625)
            else:
                nisa.tensor_copy(dst=res[0:P, r, 0:n], src=ps[0:P, 0:n], engine=nisa.engine.vector)
    elif case in ("act_sbuf", "dve_ts_sbuf", "pool_act_sbuf", "pool_ts_sbuf", "act_copy_sbuf"):
        for r in range(reps):
            src = x_sb[0:P, 0:n]
            if case == "act_sbuf":
                nisa.activation(dst=res[0:P, r, 0:n], op=nl.exp, data=src, bias=-3.0, scale=0.0625)
            elif case == "act_copy_sbuf":
                nisa.activation(dst=res[0:P, r, 0:n], op=nl.copy, data=src)
            elif case == "dve_ts_sbuf":
                nisa.tensor_scalar(dst=res[0:P, r, 0:n], data=src, op0=nl.multiply, operand0=0.5,
                                   engine=nisa.engine.vector)
            elif case == "pool_ts_sbuf":
                nisa.tensor_scalar(dst=res[0:P, r, 0:n], data=src, op0=nl.multiply, operand0=0.5,
                                   engine=nisa.engine.gpsimd)
            else:
                nisa.activation(dst=res[0:P, r, 0:n], op=nl.exp, data=src, scale=0.0625,
                                engine=nisa.engine.gpsimd)
    elif case == "mm2":
        # 확률 타일(stationary 128x128)을 매번 바꾸고 moving은 n(=129 등) 열.
        acc = nl.ndarray((P, n), dtype=nl.float32, buffer=nl.psum)
        for r in range(reps):
            nisa.nc_matmul(dst=acc[0:P, 0:n], stationary=x_sb[0:P, (r % 32) * P:(r % 32 + 1) * P],
                           moving=x_sb[0:P, 0:n], accumulate=(r > 0))
        for r in range(1):
            nisa.tensor_copy(dst=res[0:P, 0, 0:n], src=acc[0:P, 0:n])
    elif case == "mm1":
        # stationary 하나에 moving 512열 matmul 여러 개(서로 다른 bank).
        nb = n // 512
        for r in range(reps):
            ps = nl.ndarray((P, n), dtype=nl.float32, buffer=nl.psum)
            for j in range(nb):
                nisa.nc_matmul(dst=ps[0:P, j * 512:(j + 1) * 512], stationary=x_sb[0:P, (r % 32) * P:(r % 32 + 1) * P],
                               moving=x_sb[0:P, j * 512:(j + 1) * 512])
            nisa.tensor_copy(dst=res[0:P, r, 0:n], src=ps[0:P, 0:n], engine=nisa.engine.vector)
    nisa.dma_copy(dst=out, src=res)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True)
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--reps", type=int, default=16)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.environ["NKI_ARTIFACTS_DIR"] = args.out
    rng = np.random.default_rng(0)
    x = (rng.standard_normal((P, 4096)) * 0.1).astype(np.float32).astype(BF16)
    y = nki.execute(ubench, x, case=args.case, n=args.n, reps=args.reps)
    print("ok", args.case, args.n, np.asarray(y).shape)


if __name__ == "__main__":
    sys.exit(main())
