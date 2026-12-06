"""어텐션 절반의 앞뒤 선형대수를 기본 스택(PyTorch BF16, neuron 장치)으로 돌린 기준선. 인스턴스에서 실행한다.

    NEURON_RT_VISIBLE_CORES=0 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/attn_proj_baseline.py --part front --mode compile --tokens 8192
    (--part front|front_cross|back, --mode eager|compile)

front:       h = LN(x)(1+scale)+shift; q = RoPE(RMSNorm(W_q h)), k = RoPE(RMSNorm(W_k h)), v = W_v h
front_cross: q = RMSNorm(W_q h)
back:        x + gate * (W_o o)
런타임이 읽은 NEFF가 --out 폴더에 남는다(NEURON_RT_INSPECT). 디바이스 시간은 그 NEFF를 kbench.py로 잰다.
"""

import argparse
import glob
import json
import os
import time

p = argparse.ArgumentParser()
p.add_argument("--part", choices=["front", "front_cross", "back"], required=True)
p.add_argument("--mode", choices=["eager", "compile"], required=True)
p.add_argument("--tokens", type=int, default=8192)
p.add_argument("--batch", type=int, default=2)
p.add_argument("--dim", type=int, default=2048)
p.add_argument("--iters", type=int, default=10)
p.add_argument("--out", default=None)
args = p.parse_args()

out_dir = args.out or os.path.expanduser(f"~/nkidnn/out/attn_proj/baseline_{args.part}_{args.mode}_T{args.tokens}")
os.makedirs(out_dir, exist_ok=True)
for f in glob.glob(os.path.join(out_dir, "**", "*"), recursive=True):
    if os.path.isfile(f):
        os.remove(f)
os.environ["NEURON_RT_INSPECT_ENABLE"] = "1"
os.environ["NEURON_RT_INSPECT_DEVICE_PROFILE"] = "1"
os.environ["NEURON_RT_INSPECT_OUTPUT_DIR"] = out_dir

import sys  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torch_neuronx  # noqa: E402,F401

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))
from nkidnn.models.cosmos_predict2 import apply_rope_split_half  # noqa: E402

HD = 128


def front(x, shift, scale, wq, wk, wv, qn, kn, rope):
    D = x.shape[-1]
    h = (F.layer_norm(x, (D,), eps=1e-6) * (1 + scale[:, None, :]) + shift[:, None, :]).to(x.dtype)
    B, L, _ = h.shape
    q = apply_rope_split_half(F.rms_norm(F.linear(h, wq).view(B, L, -1, HD), (HD,), qn, eps=1e-6), rope)
    k = apply_rope_split_half(F.rms_norm(F.linear(h, wk).view(B, L, -1, HD), (HD,), kn, eps=1e-6), rope)
    return q, k, F.linear(h, wv)


def front_cross(x, shift, scale, wq, qn):
    D = x.shape[-1]
    h = (F.layer_norm(x, (D,), eps=1e-6) * (1 + scale[:, None, :]) + shift[:, None, :]).to(x.dtype)
    B, L, _ = h.shape
    return F.rms_norm(F.linear(h, wq).view(B, L, -1, HD), (HD,), qn, eps=1e-6)


def back(x, o, gate, wo):
    return torch.addcmul(x, gate[:, None, :], F.linear(o, wo))


B, D = args.batch, args.dim
L = args.tokens // B
g = torch.Generator().manual_seed(0)
bf = torch.bfloat16
x = (torch.randn(B, L, D, generator=g) * 1000).to(bf)
vec = lambda s: (torch.randn(B, D, generator=g) * s).to(bf)  # noqa: E731
w = lambda: (torch.randn(D, D, generator=g) / D ** 0.5).to(bf)  # noqa: E731
if args.part == "front":
    ang = torch.rand(L, HD // 2, generator=g) * 50
    rope = torch.stack((ang.cos(), ang.sin()))                      # fp32, 기준 구현과 같다
    inputs = [x, vec(5), vec(5), w(), w(), w(), (torch.rand(HD, generator=g) + 0.5).to(bf),
              (torch.rand(HD, generator=g) + 0.5).to(bf), rope]
    fn, gflop = front, 3 * 2 * D * D * args.tokens / 1e9
elif args.part == "front_cross":
    inputs = [x, vec(5), vec(5), w(), (torch.rand(HD, generator=g) + 0.5).to(bf)]
    fn, gflop = front_cross, 2 * D * D * args.tokens / 1e9
else:
    inputs = [x, torch.randn(B, L, D, generator=g).to(bf), vec(20), w()]
    fn, gflop = back, 2 * D * D * args.tokens / 1e9
dev = [t.to("neuron").contiguous() for t in inputs]
if args.mode == "compile":
    fn = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
res = {"part": args.part, "mode": args.mode, "tokens": args.tokens, "gflop": round(gflop, 2)}
with torch.inference_mode():
    t0 = time.time()
    out = fn(*dev)
    torch.neuron.synchronize()
    res["first_call_s"] = round(time.time() - t0, 1)
    times = []
    for _ in range(args.iters):
        t0 = time.time()
        out = fn(*dev)
        torch.neuron.synchronize()
        times.append(round((time.time() - t0) * 1000, 2))
res["host_call_ms_sorted"] = sorted(times)
print(json.dumps(res, indent=2))
with open(os.path.join(out_dir, "result.json"), "w") as f:
    json.dump(res, f, indent=2)
