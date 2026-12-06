"""Vector Engine reciprocal의 정확도를 칩에서 잰다(어텐션 분모의 역수에 쓴다).

    NEURON_RT_VISIBLE_CORES=3 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/attention_recip_test.py
"""
import os
import sys

import numpy as np

import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def recip_kernel(x):
    P, F = x.shape
    out = nl.ndarray((2, P, F), dtype=nl.float32, buffer=nl.shared_hbm)
    xs = nl.ndarray((P, F), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=xs, src=x)
    r = nl.ndarray((P, F), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=r, data=xs)
    # 뉴턴 한 번: r' = r * (2 - x r)
    t = nl.ndarray((P, F), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=t, data1=xs, data2=r, op=nl.multiply, engine=nisa.engine.vector)
    nisa.tensor_scalar(dst=t, data=t, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=2.0, engine=nisa.engine.vector)
    r2 = nl.ndarray((P, F), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=r2, data1=r, data2=t, op=nl.multiply, engine=nisa.engine.vector)
    nisa.dma_copy(dst=out[0], src=r)
    nisa.dma_copy(dst=out[1], src=r2)
    return out


def main():
    os.environ.setdefault("NKI_ARTIFACTS_DIR", os.path.expanduser("~/nkidnn/out/art/recip"))
    x = np.exp(np.random.default_rng(0).uniform(-20, 20, size=(128, 512))).astype(np.float32)
    mode = sys.argv[1] if len(sys.argv) > 1 else "device"
    y = np.asarray(nki.simulate(recip_kernel)(x) if mode == "sim" else nki.execute(recip_kernel, x))
    ref = 1.0 / x.astype(np.float64)
    for name, v in (("reciprocal", y[0]), ("reciprocal+newton", y[1])):
        rel = np.abs(v.astype(np.float64) / ref - 1)
        print(f"{mode} {name}: max rel err {rel.max():.3e}, mean {rel.mean():.3e}")


if __name__ == "__main__":
    main()
