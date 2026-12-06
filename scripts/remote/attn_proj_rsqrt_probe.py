"""Scalar Engine rsqrt의 실제 정확도를 칩에서 잰다(문서의 4e4 ULP는 전 범위 최악값). 인스턴스에서 실행한다.

    NEURON_RT_VISIBLE_CORES=0 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/attn_proj_rsqrt_probe.py

입력은 RMSNorm/LayerNorm 분산이 실제로 갖는 범위(1e-4 ~ 1e7)를 로그 간격으로 덮는다.
ScalarE rsqrt, ScalarE rsqrt + Newton 한 번(VectorE), GpSimd rsqrt를 fp64 1/sqrt와 비교한다.
"""

import json

import numpy as np

import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def probe(v):
    P, N = v.shape
    out = nl.ndarray((3, P, N), dtype=nl.float32, buffer=nl.shared_hbm)
    vs = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=vs, src=v)
    r0 = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=r0, op=nl.rsqrt, data=vs)
    nisa.dma_copy(dst=out[0], src=r0)
    # Newton: r1 = r0 * (1.5 - 0.5 * v * r0^2)
    t = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=t, data1=r0, data2=r0, op=nl.multiply)
    nisa.tensor_tensor(dst=t, data1=t, data2=vs, op=nl.multiply)
    nisa.tensor_scalar(dst=t, data=t, op0=nl.multiply, operand0=-0.5, op1=nl.add, operand1=1.5)
    r1 = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=r1, data1=t, data2=r0, op=nl.multiply)
    nisa.dma_copy(dst=out[1], src=r1)
    r2 = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=r2, data=vs, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
    nisa.dma_copy(dst=out[2], src=r2)
    return out


v = np.logspace(-4, 7, 128 * 512).astype(np.float32).reshape(128, 512)
r = np.asarray(nki.execute(probe, v)).astype(np.float64)
ref = 1.0 / np.sqrt(v.astype(np.float64))
res = {}
for i, name in enumerate(("scalar_rsqrt", "scalar_rsqrt_newton", "gpsimd_rsqrt")):
    e = np.abs(r[i] - ref) / ref
    res[name] = {"max_rel": float(e.max()), "mean_rel": float(e.mean()), "p99_rel": float(np.quantile(e, 0.99))}
    # 실제로 쓰는 범위만: RMSNorm 평균제곱 1e-2..1e3, LayerNorm 분산 1..1e7
    for lo, hi in ((1e-2, 1e3), (1.0, 1e7)):
        m = (v >= lo) & (v <= hi)
        res[name][f"max_rel_{lo:g}_{hi:g}"] = float(e[m].max())
print(json.dumps(res, indent=1))
