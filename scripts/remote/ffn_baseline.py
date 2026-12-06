"""feed-forward 반쪽을 기본 스택(PyTorch BF16, neuron 장치)으로 돌린 기준선. 인스턴스에서 실행한다.

    NEURON_RT_VISIBLE_CORES=0 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/ffn_baseline.py --mode compile --tokens 4096
    NEURON_RT_VISIBLE_CORES=0 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/ffn_baseline.py --mode eager --tokens 4096

런타임이 읽은 NEFF가 --out 폴더에 남는다(NEURON_RT_INSPECT). compile 모드는 NEFF 하나,
eager 모드는 연산마다 NEFF가 생긴다. 디바이스 시간은 그 NEFF들을 kbench.py로 잰다.
여기서 출력하는 호출 시간은 호스트 시간이다.
"""

import argparse
import glob
import json
import os
import time

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["eager", "compile"], required=True)
p.add_argument("--tokens", type=int, default=4096, help="T_total = batch * 샘플당 토큰")
p.add_argument("--batch", type=int, default=2)
p.add_argument("--dim", type=int, default=2048)
p.add_argument("--hidden", type=int, default=8192)
p.add_argument("--iters", type=int, default=10)
p.add_argument("--out", default=None)
args = p.parse_args()

out_dir = args.out or os.path.expanduser(f"~/nkidnn/out/ffn/baseline_{args.mode}_T{args.tokens}_B{args.batch}")
os.makedirs(out_dir, exist_ok=True)
for f in glob.glob(os.path.join(out_dir, "**", "*"), recursive=True):
    if os.path.isfile(f):
        os.remove(f)
# 런타임이 읽는 NEFF를 남긴다. torch_neuronx를 불러오기 전에 정해야 한다.
os.environ["NEURON_RT_INSPECT_ENABLE"] = "1"
os.environ["NEURON_RT_INSPECT_DEVICE_PROFILE"] = "1"
os.environ["NEURON_RT_INSPECT_OUTPUT_DIR"] = out_dir

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torch_neuronx  # noqa: E402,F401


def ffn_half(x, shift, scale, gate, w1, w2):
    """독립 구현 FeedForwardHalf와 같은 식(LayerNorm affine 없음, erf GELU, bias 없음)."""
    D = x.shape[-1]
    h = F.layer_norm(x, (D,), eps=1e-6)
    h = h * (1 + scale[:, None, :]) + shift[:, None, :]
    y = F.linear(F.gelu(F.linear(h, w1)), w2)
    return torch.addcmul(x, gate[:, None, :], y)


B, D, H = args.batch, args.dim, args.hidden
ts = args.tokens // B
g = torch.Generator().manual_seed(0)
x = torch.randn(B, ts, D, generator=g) * 1000
shift, scale, gate = (torch.randn(B, D, generator=g) * s for s in (5, 5, 20))
w1 = torch.randn(H, D, generator=g) / D ** 0.5
w2 = torch.randn(D, H, generator=g) / H ** 0.5
cpu_bf = [t.to(torch.bfloat16) for t in (x, shift, scale, gate, w1, w2)]
with torch.inference_mode():
    ref = ffn_half(*[t.float() for t in cpu_bf])
dev = [t.to("neuron").contiguous() for t in cpu_bf]
fn = ffn_half if args.mode == "eager" else torch.compile(ffn_half, backend="neuron", fullgraph=True, dynamic=False)

result = {"mode": args.mode, "tokens": args.tokens, "batch": B, "dim": D, "hidden": H,
          "gflop": round(2 * 2 * D * H * args.tokens / 1e9, 2)}
with torch.inference_mode():
    t0 = time.time()
    out = fn(*dev)
    torch.neuron.synchronize()
    result["first_call_s"] = round(time.time() - t0, 1)
    times = []
    for _ in range(args.iters):
        t0 = time.time()
        out = fn(*dev)
        torch.neuron.synchronize()
        times.append(round((time.time() - t0) * 1000, 2))
    out_cpu = out.float().cpu()
diff = out_cpu - ref
result["host_call_ms_sorted"] = sorted(times)
result["rel_l2_vs_fp32"] = (diff.norm() / ref.norm()).item()
result["neffs"] = sorted(glob.glob(os.path.join(out_dir, "**", "*.neff"), recursive=True))
print(json.dumps(result, indent=2))
with open(os.path.join(out_dir, "result.json"), "w") as f:
    json.dump(result, f, indent=2)
