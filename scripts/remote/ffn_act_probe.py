"""Scalar Engine 활성화 함수가 칩에서 실제로 무엇을 계산하는지 본다. 인스턴스에서 실행한다.

    NEURON_RT_VISIBLE_CORES=0 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/ffn_act_probe.py

[-8, 8] 구간 값을 nl.gelu, nl.gelu_apprx_tanh로 통과시켜 fp32로 받고 erf GELU, tanh GELU와 비교한다.
ffn_half_fm의 act="gelu"가 torch.nn.GELU()(erf)와 같은지 확인하는 용도다.
"""

import json
import os

import numpy as np
import torch

import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def act_probe(x):
    P, N = x.shape
    out = nl.ndarray((2, P, N), dtype=nl.float32, buffer=nl.shared_hbm)
    xs = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=xs, src=x)
    for i, op in enumerate((nl.gelu, nl.gelu_apprx_tanh)):
        y = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=y, op=op, data=xs)
        nisa.dma_copy(dst=out[i], src=y)
    return out


x = np.linspace(-8, 8, 128 * 512, dtype=np.float32).reshape(128, 512)
mode = os.environ.get("PROBE_MODE", "device")
y = np.asarray(nki.simulate(act_probe)(x) if mode == "sim" else nki.execute(act_probe, x))
xt = torch.from_numpy(x.astype(np.float64))
ref = {"erf": torch.nn.functional.gelu(xt).numpy(), "tanh": torch.nn.functional.gelu(xt, approximate="tanh").numpy()}
res = {"mode": mode, "erf_vs_tanh_maxabs": float(np.abs(ref["erf"] - ref["tanh"]).max())}
for i, name in enumerate(("nl.gelu", "nl.gelu_apprx_tanh")):
    for r in ("erf", "tanh"):
        d = np.abs(y[i].astype(np.float64) - ref[r])
        res[f"{name}_vs_{r}"] = {"maxabs": float(d.max()), "mean_abs": float(d.mean())}
print(json.dumps(res, indent=1))
