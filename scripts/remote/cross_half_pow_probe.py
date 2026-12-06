"""rsqrt 대체 경로의 정확도와 비용을 칩에서 잰다(cross_half 설계용). 인스턴스에서 실행한다.

    NEURON_RT_VISIBLE_CORES=0 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/cross_half_pow_probe.py

ScalarE의 rsqrt는 exp와 다른 활성 함수 표에 있어서, 어텐션 exp 사이에 rsqrt를 끼우면 표를 매번 다시 싣는다
(명령당 1.28 us). 표를 바꾸지 않는 대체 경로를 비교한다.
    v_pow : tensor_scalar(x + eps) 뒤 tensor_tensor(^ -0.5, engine=vector)
    s_lnexp: ScalarE exp(-0.5 * ln(x + eps))  (ln과 exp는 같은 표)
    v_stt_pow: scalar_tensor_tensor((x + eps) ^ -0.5) 한 명령
    g_rsqrt: GpSimd rsqrt (1 ULP)
입력은 1e-4 .. 1e7 로그 균등 값이다. float64 기준 최대/중앙 상대 오차를 출력한다.

결과(2026-12-07, Trn2, 칩): v_pow 8.8e-8, s_lnexp 3.9e-6, g_rsqrt 8.6e-8, ScalarE rsqrt 4.8e-7.
    - tensor_scalar의 power는 컴파일러가 거부한다('unsupported op1 pow'). scalar_tensor_tensor의 power는 ISA 검사에서
      거부된다(NCC_IINAR001 has_valid_scalar_tensor_tensor_op). 그래서 지금 파일의 v_stt_pow는 컴파일되지 않는다.
    - tensor_tensor(op=power)는 engine=vector를 줘도 GpSimd로 내려가고, 커널 안에서 [128, 512] 한 번에 68 us가
      걸렸다(프로파일). 정확한 까닭은 소프트웨어 pow이기 때문이다. VectorE에는 쓸 만한 power가 없다.
"""

import glob
import json
import os
import sys

import numpy as np

import nki
import nki.isa as nisa
import nki.language as nl

N = 512
EPS = 1e-6


@nki.jit
def probe(x):
    P = 128
    xs = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=xs, src=x)
    outs = []
    # VectorE tensor_scalar의 power는 컴파일러가 거부한다('unsupported op1 pow'). tensor_tensor로 시험한다.
    half = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=half, value=-0.5)
    v1 = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=v1, data=xs, op0=nl.add, operand0=EPS, engine=nisa.engine.vector)
    r1 = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=r1, data1=v1, data2=half, op=nl.power, engine=nisa.engine.vector)
    outs.append(r1)
    lnv = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=lnv, op=nl.log, data=xs, bias=EPS)
    r2 = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=r2, op=nl.exp, data=lnv, scale=-0.5)
    outs.append(r2)
    # VectorE scalar_tensor_tensor: (x + eps) ^ (-0.5) 한 명령
    r3 = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=r3, data=xs, op0=nl.add, operand0=EPS, op1=nl.power, operand1=half)
    outs.append(r3)
    v = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=v, data=xs, op0=nl.add, operand0=EPS, engine=nisa.engine.vector)
    r4 = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=r4, data=v, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
    outs.append(r4)
    out = nl.ndarray((4, P, N), dtype=nl.float32, buffer=nl.shared_hbm)
    for i, r in enumerate(outs):
        nisa.dma_copy(dst=out[i], src=r)
    return out


def main():
    rng = np.random.default_rng(0)
    x = (10.0 ** rng.uniform(-4, 7, size=(128, N))).astype(np.float32)
    ref = 1.0 / np.sqrt(x.astype(np.float64) + EPS)
    res = {}
    for mode in ("sim", "device"):
        if mode == "sim":
            out = np.asarray(nki.simulate(probe)(x))
        else:
            art = os.path.expanduser("~/nkidnn/out/cross_half/pow_probe")
            os.makedirs(art, exist_ok=True)
            os.environ["NKI_ARTIFACTS_DIR"] = art
            out = np.asarray(nki.execute(probe, x))
        for i, name in enumerate(("v_pow", "s_lnexp", "v_stt_pow", "g_rsqrt")):
            rel = np.abs(out[i].astype(np.float64) / ref - 1.0)
            res[f"{mode}_{name}"] = {"max_rel": float(rel.max()), "median_rel": float(np.median(rel)),
                                     "finite": bool(np.isfinite(out[i]).all())}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    sys.exit(main())
