"""TorchNeuron의 내장 어텐션(SDPA -> NKI 커널 치환)이 DiT 크기에서 얼마나 나오는지 잰다.

    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/07_sdpa_baseline.py --tokens 4096 --keys 4096

직접 짠 어텐션 커널과 비교할 기준선이다. 실행하면 런타임이 읽은 NEFF가
--out 폴더에 남는다. 그 NEFF를 kbench.py로 재면 디바이스 시간과 프로파일이 나온다.
"""

import argparse
import glob
import json
import os
import time

p = argparse.ArgumentParser()
p.add_argument("--tokens", type=int, default=4096, help="query 토큰 수")
p.add_argument("--keys", type=int, default=4096, help="key 토큰 수. 셀프 어텐션은 tokens와 같고 크로스 어텐션은 512")
p.add_argument("--heads", type=int, default=16)
p.add_argument("--head-dim", type=int, default=128)
p.add_argument("--batch", type=int, default=1)
p.add_argument("--iters", type=int, default=10)
p.add_argument("--out", default=os.path.expanduser("~/nkidnn/out/art/sdpa_baseline"))
args = p.parse_args()

# 런타임이 읽는 NEFF를 남기게 한다. torch_neuronx를 불러오기 전에 정해야 한다.
os.makedirs(args.out, exist_ok=True)
os.environ["NEURON_RT_INSPECT_ENABLE"] = "1"
os.environ["NEURON_RT_INSPECT_DEVICE_PROFILE"] = "1"
os.environ["NEURON_RT_INSPECT_OUTPUT_DIR"] = args.out

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torch_neuronx  # noqa: E402,F401


def attention(q, k, v):
    return F.scaled_dot_product_attention(q, k, v)


g = torch.Generator().manual_seed(0)
shape_q = (args.batch, args.heads, args.tokens, args.head_dim)
shape_k = (args.batch, args.heads, args.keys, args.head_dim)
q = torch.randn(shape_q, generator=g)
k = torch.randn(shape_k, generator=g)
v = torch.randn(shape_k, generator=g)
with torch.inference_mode():
    ref = attention(q, k, v)

qn, kn, vn = (t.to("neuron", torch.bfloat16).contiguous() for t in (q, k, v))
compiled = torch.compile(attention, backend="neuron", fullgraph=True, dynamic=False)

result = {"tokens": args.tokens, "keys": args.keys, "heads": args.heads, "head_dim": args.head_dim,
          "batch": args.batch}
# QK^T와 PV 두 번의 행렬곱만 센다.
result["gflop"] = round(2 * 2 * args.batch * args.heads * args.tokens * args.keys * args.head_dim / 1e9, 2)

with torch.inference_mode():
    t0 = time.time()
    out = compiled(qn, kn, vn)
    torch.neuron.synchronize()
    result["first_call_s"] = round(time.time() - t0, 1)
    times = []
    for _ in range(args.iters):
        t0 = time.time()
        out = compiled(qn, kn, vn)
        torch.neuron.synchronize()
        times.append(round((time.time() - t0) * 1000, 2))
    out_cpu = out.float().cpu()

diff = out_cpu - ref
result["host_call_ms_sorted"] = sorted(times)
result["rel_l2_vs_fp32"] = (diff.norm() / ref.norm()).item()
result["neffs"] = sorted(glob.glob(os.path.join(args.out, "**", "*.neff"), recursive=True))
print(json.dumps(result, indent=2))
