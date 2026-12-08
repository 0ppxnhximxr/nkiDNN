"""L-T7 진단(고치지 않음): MOSS gate형 FFN(ffn_glu_fm, D 3072, 은닉 8192, SiTU, RMSNorm, fp32 잔차, 변조 있음) 한 호출의
장치 처리 시간이 토큰 수에 따라 어떻게 변하는지(0 텐서, 동기화 없이 R번 이어 낸 평균). 인자: 출력 json, 토큰 수들."""
import json
import os
import sys
import time

sys.path.insert(0, os.environ["NKIDNN_SRC"])
import torch
import torch_neuronx  # noqa: F401

from nkidnn.kernels.block_gen import glu_act
from nkidnn.kernels.ffn_glu import ffn_glu_fm
from nkidnn.models.specs.moss_image import moss_joint_block

out = sys.argv[1]
Ts = [int(v) for v in sys.argv[2:]] or [4224, 8192, 16512]
D, H, R = 3072, 8192, 10
h = moss_joint_block(key_mask=True).halves[1]
act, act_params = glu_act(h)
dev = torch.device("neuron:0")
bf, f32 = torch.bfloat16, torch.float32
w1 = torch.zeros(2 * H // 128, 128, D // 128, 128, dtype=bf).to(dev)
w2 = torch.zeros(D // 128, 128, H // 128, 128, dtype=bf).to(dev)
s1p, shift, gate = (torch.zeros(1, D, dtype=f32).to(dev) for _ in range(3))
res = {"act": act, "act_params": list(act_params), "norm": h.norm, "rows": []}
for T in Ts:
    x = torch.zeros(D, T, dtype=f32).to(dev)

    def call():
        return ffn_glu_fm(x, s1p, shift, gate, w1, w2, b_u=None, b_g=None, b_d=None, act=act, act_params=act_params,
                          norm=h.norm, eps=h.norm_eps)
    t0 = time.time()
    y = call()
    torch.neuron.synchronize()
    first = time.time() - t0
    best = []
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(R):
            y = call()
        torch.neuron.synchronize()
        best.append((time.perf_counter() - t0) / R * 1e3)
    fl = 2 * T * (D * 2 * H + H * D)
    row = {"T": T, "first_call_s": round(first, 1), "ms_per_call": [round(v, 3) for v in best],
           "ms_min": round(min(best), 3), "ideal_ms": round(fl / 157.2e12 * 1e3, 3),
           "util": round(fl / 157.2e12 * 1e3 / min(best), 3), "us_per_token": round(min(best) * 1e3 / T, 4)}
    res["rows"].append(row)
    print(json.dumps(row), flush=True)
    del x, y
with open(out, "w") as f:
    json.dump(res, f, indent=1)
