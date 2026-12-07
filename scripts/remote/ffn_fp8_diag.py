"""작은 난수 shape에서 커널 대 FP8 기준 구현의 차이가 어디서 나오는지 토큰 블록별로 나눠 본다. 인스턴스에서 실행한다.

    NEURON_RT_VISIBLE_CORES=1 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/ffn_fp8_diag.py

FP8 반올림은 입력이 조금만 달라도 한 칸(1/16~1/8)씩 뒤집힌다. LayerNorm 통계의 작은 차이가 h8의 반올림을
뒤집으면 갱신항이 기준값과 어긋난다. 코어마다 첫 토큰 블록은 분산을 fp32 행렬곱으로, 나머지 블록은 VectorE
fp32 합 + bf16 hi/lo 행렬곱으로 구한다. 블록별 오차와, 기준 구현의 LN을 일부러 흔든 경우를 비교해
차이가 반올림 뒤집힘인지(커널 결함이 아닌지) 가린다.
"""

import json
import os
import sys

import ml_dtypes
import numpy as np

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))
import nki  # noqa: E402
import nki.language as nl  # noqa: E402

from nkidnn.kernels.ffn_fp8 import ffn_fp8_prepare, ffn_half_fp8_fm, ffn_half_fp8_ref, np_fp8  # noqa: E402

BF16 = ml_dtypes.bfloat16


def rel(a, b):
    return float(np.linalg.norm((a - b).astype(np.float64)) / np.linalg.norm(b.astype(np.float64)))


def main():
    D, H, T, B = 256, 512, 4096, 2
    rng = np.random.default_rng(0)
    ts = T // B
    x = rng.standard_normal((B, ts, D)).astype(np.float32) * 300
    x += rng.standard_normal((B, ts, 1)).astype(np.float32) * 100
    x[:, :, :4] *= 30
    x_T = x.transpose(2, 0, 1).reshape(D, T).astype(BF16)
    s1p = (1 + rng.standard_normal((B, D)) * 2).astype(np.float32)
    shift = (rng.standard_normal((B, D)) * 2).astype(np.float32)
    gate = (rng.standard_normal((B, D)) * 5).astype(np.float32)
    w1 = (rng.standard_normal((H, D)) / np.sqrt(D)).astype(np.float32)
    w2 = (rng.standard_normal((D, H)) / np.sqrt(H)).astype(np.float32)
    prep = ffn_fp8_prepare(w1, w2, s1p, shift, gate, a2_amax=8.0)
    kw = prep["kw"]
    ref = ffn_half_fp8_ref(x_T, prep["w1_hi"], prep["w2_hi"], prep["vec"], batch=B, a2_max=kw["a2_max"])
    # 기준 구현의 LN 분산을 상대 1e-5만큼 흔든 것: 반올림 뒤집힘만으로 생기는 차이의 크기
    x64 = x_T.astype(np.float64)
    res = {"shape": [D, H, T, B]}
    for eps_rel in (1e-6, 1e-5, 1e-4):
        vec = dict(prep["vec"])
        vec["a1_scale"] = vec["a1_scale"] * (1 + eps_rel)
        alt = ffn_half_fp8_ref(x_T, prep["w1_hi"], prep["w2_hi"], vec, batch=B, a2_max=kw["a2_max"])
        res[f"ref_vs_ref_scale_x(1+{eps_rel:g})"] = rel(alt["upd"], ref["upd"])
    x32 = x_T.astype(np.float32)
    per_core = T // 2
    for name, extra in (("default", {}), ("ln_first_bf16", {"ln_first_fp32": False})):
        out = np.asarray(nki.execute(ffn_half_fp8_fm, x_T, prep["w1q"], prep["w2q"], prep["vecs"],
                                     out_dtype=nl.float32, **kw, **extra)).astype(np.float32)
        upd = out - x32
        blocks = []
        for c in range(2):
            for b0 in range(c * per_core, (c + 1) * per_core, 512):
                sl = slice(b0, b0 + 512)
                blocks.append(round(rel(upd[:, sl], ref["upd"][:, sl]), 6))
        res[name] = {"all": rel(upd, ref["upd"]), "per_block(core0 then core1)": blocks}
        print(name, json.dumps(res[name]), flush=True)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
