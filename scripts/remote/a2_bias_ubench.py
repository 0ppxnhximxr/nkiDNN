"""Scalar Engine exp 한 명령의 비용이 bias 출처에 따라 어떻게 다른지 잰다(K2-T3). 인스턴스에서:

    NKIDNN_SRC=~/nkidnn/k2-attn/src bash ~/nkidnn/remote/corerun.sh 1 bash ~/nkidnn/remote/run.sh \
        ~/nkidnn/k2-attn/remote/a2_bias_ubench.py --out ~/nkidnn/out/k2-attn/t3/ubench

attention2_fm의 exp와 같은 꼴(PSUM [128, 2, 492] fp32 -> SBUF bf16, scale 1/sqrt(128))을 n번 이어 낸다. 변형마다 커널 하나:
const(컴파일 시점 상수 bias), sbuf32(SBUF fp32 [128,1] 타일), psum32(PSUM fp32 [128,1] 타일), sbuf16(SBUF bf16 타일).
NEFF를 nrtpy device로 번갈아 재서 명령당 시간(ns) = (커널 시간 - n0 커널 시간) / (n - n0)으로 낸다.
"""

import argparse
import json
import os
import sys

import ml_dtypes
import numpy as np

import nki
import nki.isa as nisa
import nki.language as nl

P = 128


@nki.jit
def exp_bench(x, b, variant, n):
    out = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    x_sb = nl.ndarray((P, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    ps = nl.ndarray((P, 2, 512), dtype=nl.float32, buffer=nl.psum)
    for j in range(2):
        nisa.nc_matmul(dst=ps[0:P, j, 0:512], stationary=x_sb[0:P, 0:P], moving=x_sb[0:P, 0:512], accumulate=False)
    b32 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=b32, src=b.ap(pattern=[[0, P], [1, 1]], offset=0))
    if variant == "psum32":
        bias = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.tensor_copy(dst=bias, src=b32, engine=nisa.engine.vector)
    elif variant == "sbuf16":
        bias = nl.ndarray((P, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=bias, src=b32, engine=nisa.engine.vector)
    else:
        bias = b32
    ring = nl.ndarray((P, 4, 2, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
    cols = nl.ndarray((P, n), dtype=nl.float32, buffer=nl.sbuf)
    acc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    with nl.no_reorder():
        for i in range(n):
            bb = -27.725887222397812 if variant == "const" else bias[0:P, 0:1]
            # 결과가 지워지지 않게 Scalar Engine 자신의 누산(reduce_res)으로 열 하나씩 남긴다(변형마다 같다).
            # 다른 엔진이 읽으면 그 엔진이 병목이 되어 bias 출처의 차이가 가려진다(VectorE 합으로 했을 때 모두 1085 ns).
            nisa.activation(dst=ring[0:P, i % 4, 0:2, 0:492], op=nl.exp, data=ps[0:P, 0:2, 0:492],
                            scale=1.0 / 11.313708498984761, bias=bb, reduce_op=nl.add, reduce_res=cols[0:P, i:i + 1])
    nisa.tensor_reduce(dst=acc, op=nl.add, data=cols[0:P, 0:n], axis=1)
    nisa.dma_copy(dst=out, src=acc)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--variants", default="const,sbuf32,psum32,sbuf16")
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--n0", type=int, default=40)
    p.add_argument("--reps", type=int, default=3)
    args = p.parse_args()
    from nrtpy import NrtpyModel, NrtpyTensor
    out = os.path.expanduser(args.out)
    rng = np.random.default_rng(0)
    x = (0.05 * rng.standard_normal((P, 512))).astype(np.float32).astype(ml_dtypes.bfloat16)
    b = np.array([-27.725887222397812], dtype=np.float32)
    neffs = {}
    for v in args.variants.split(","):
        for n in (args.n0, args.n):
            d = os.path.join(out, f"{v}_n{n}")
            os.makedirs(d, exist_ok=True)
            os.environ["NKI_ARTIFACTS_DIR"] = d
            nki.execute(exp_bench, x, b, variant=v, n=n)
            neffs[(v, n)] = os.path.join(d, "kernel.neff")
    models = {}
    for k, neff in neffs.items():
        m = NrtpyModel.load_from_neff(neff)
        ins = {}
        for name, t in m.input_tensors_info.items():
            a = x if tuple(t.shape) == x.shape else b.reshape(tuple(t.shape))
            ins[name] = NrtpyTensor.from_numpy(np.ascontiguousarray(a), name=name)
        models[k] = (m, ins)
    res = {k: [] for k in models}
    for _ in range(args.reps):
        for k, (m, ins) in models.items():
            st = m.benchmark(inputs=ins, warmup_iter=5, benchmark_iter=20, mode="device")
            res[k].append(st.min_ms)
    for v in args.variants.split(","):
        t0 = sorted(res[(v, args.n0)])[len(res[(v, args.n0)]) // 2]
        t1 = sorted(res[(v, args.n)])[len(res[(v, args.n)]) // 2]
        print(json.dumps({"variant": v, "ms_n0": round(t0, 5), "ms_n": round(t1, 5),
                          "ns_per_exp": round((t1 - t0) * 1e6 / (args.n - args.n0), 1)}), flush=True)


if __name__ == "__main__":
    sys.exit(main())
