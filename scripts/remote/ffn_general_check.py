"""ffn_half_fm의 일반성 검사: Anima가 아닌 shape, bias, 다른 활성화, 샘플 수, 아주 작은 T. 인스턴스에서 실행한다.

    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/ffn_general_check.py --mode sim
    NEURON_RT_VISIBLE_CORES=0 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/ffn_general_check.py --mode device

가중치는 난수다(실제 가중치 검사는 10_ffn_check.py). 기준값은 같은 bf16 입력의 FP32 PyTorch,
합격선은 같은 입력을 PyTorch BF16으로 돌린 오차의 1.5배다. LNC는 NEURON_LOGICAL_NC_CONFIG로 정한다.
"""

import argparse
import glob
import json
import os
import sys
import time

import ml_dtypes
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))
import nki  # noqa: E402
import nki.language as nl  # noqa: E402

from nkidnn.kernels.ffn import ffn_half_fm, ffn_tile_weight  # noqa: E402

BF16 = ml_dtypes.bfloat16
OUT = os.path.expanduser("~/nkidnn/out/ffn")
TORCH_ACT = {
    "gelu": F.gelu,
    "gelu_tanh": lambda a: F.gelu(a, approximate="tanh"),
    "silu": F.silu,
    "relu": F.relu,
}

# (이름, D, H, B, T_total, act, bias, tok_block)
CASES = [
    ("dit_xl_like", 1152, 4608, 3, 777, "gelu_tanh", True, 512),     # D/128=9(홀수), 부분 타일, 샘플 3개, bias
    ("small_silu", 256, 1024, 2, 130, "silu", False, 512),
    ("relu_bias_tb768", 512, 2048, 1, 1600, "relu", True, 768),
    ("anima_one_token", 2048, 8192, 1, 1, "gelu", False, None),      # LNC=2이면 코어 하나는 토큰이 없다
    ("wide_auto_plan", 3072, 12288, 1, 1000, "gelu_tanh", True, None),  # SBUF 때문에 tok_block 384로 줄어든다
]


def to_np_bf16(t):
    return t.contiguous().to(torch.bfloat16).view(torch.int16).numpy().view(BF16)


def torch_half(x, shift, scale, gate, w1, w2, b1, b2, act):
    D = x.shape[-1]
    h = F.layer_norm(x, (D,), eps=1e-6) * (1 + scale[:, None, :]) + shift[:, None, :]
    y = F.linear(TORCH_ACT[act](F.linear(h, w1, b1)), w2, b2)
    return torch.addcmul(x, gate[:, None, :], y), gate.float()[:, None, :] * y.float()


def rel_l2(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def run_case(name, D, H, B, T, act, bias, tok_block, mode):
    g = torch.Generator().manual_seed(D + H + T)
    ts = T // B
    x = (torch.randn(B, ts, D, generator=g) * 200 + torch.randn(B, ts, 1, generator=g) * 50).to(torch.bfloat16)
    shift, scale, gate = ((torch.randn(B, D, generator=g) * s).to(torch.bfloat16) for s in (3, 3, 10))
    w1 = (torch.randn(H, D, generator=g) / D ** 0.5).to(torch.bfloat16)
    w2 = (torch.randn(D, H, generator=g) / H ** 0.5).to(torch.bfloat16)
    b1 = (torch.randn(H, generator=g) * 0.5).to(torch.bfloat16) if bias else None
    b2 = (torch.randn(D, generator=g) * 0.5).to(torch.bfloat16) if bias else None

    with torch.inference_mode():
        f32 = lambda t: None if t is None else t.float()  # noqa: E731
        ref, upd_ref = torch_half(*[f32(t) for t in (x, shift, scale, gate, w1, w2, b1, b2)], act)
        out16, upd16 = torch_half(x, shift, scale, gate, w1, w2, b1, b2, act)

    def fm(t):
        return t.permute(2, 0, 1).reshape(D, B * ts).float().numpy()

    args = (to_np_bf16(x.permute(2, 0, 1).reshape(D, B * ts)), (1 + scale.float()).numpy(),
            shift.float().numpy(), gate.float().numpy(),
            ffn_tile_weight(to_np_bf16(w1)), ffn_tile_weight(to_np_bf16(w2)))
    kw = dict(b1=None if b1 is None else b1.float().numpy(), b2=None if b2 is None else b2.float().numpy(),
              act=act, tok_block=tok_block)
    t0 = time.time()
    if mode == "sim":
        out = np.asarray(nki.simulate(ffn_half_fm)(*args, **kw))
        out32 = np.asarray(nki.simulate(ffn_half_fm)(*args, **kw, out_dtype=nl.float32))
    else:
        art = os.path.join(OUT, f"gen_{name}_lnc{os.environ.get('NEURON_LOGICAL_NC_CONFIG')}")
        os.makedirs(art, exist_ok=True)
        os.environ["NKI_ARTIFACTS_DIR"] = art
        out = np.asarray(nki.execute(ffn_half_fm, *args, **kw))
        os.environ["NKI_ARTIFACTS_DIR"] = art + "_f32"
        out32 = np.asarray(nki.execute(ffn_half_fm, *args, **kw, out_dtype=nl.float32))
    dt = time.time() - t0
    r_ref, r16, xT = fm(ref), fm(out16), args[0].astype(np.float32)
    upd_ref, upd16 = fm(upd_ref), fm(upd16)
    res = {
        "shape": dict(D=D, H=H, B=B, T=T, act=act, bias=bias, tok_block=tok_block),
        "kernel_out": rel_l2(out.astype(np.float32), r_ref), "bf16_out": rel_l2(r16, r_ref),
        "kernel_upd_f32": rel_l2(out32.astype(np.float32) - xT, upd_ref), "bf16_upd": rel_l2(upd16, upd_ref),
        "finite": bool(np.isfinite(out.astype(np.float32)).all()), "run_s": round(dt, 1),
    }
    res["ratio_out"] = res["kernel_out"] / res["bf16_out"]
    # bf16 출력에서는 갱신항이 반올림에 묻히므로 fp32 출력 변형의 갱신항을 PyTorch bf16의 gate*y와 비교한다
    res["ratio_upd"] = res["kernel_upd_f32"] / res["bf16_upd"]
    res["pass"] = bool(res["finite"] and res["ratio_out"] <= 1.5 and res["ratio_upd"] <= 1.5)
    print(f"[{name}] {res}", flush=True)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["sim", "device"], required=True)
    p.add_argument("--cases", default=",".join(c[0] for c in CASES))
    args = p.parse_args()
    want = set(args.cases.split(","))
    results = {}
    for c in CASES:
        if c[0] in want:
            results[c[0]] = run_case(*c, mode=args.mode)
    lnc = os.environ.get("NEURON_LOGICAL_NC_CONFIG")
    path = os.path.join(OUT, f"general_{args.mode}_lnc{lnc}.json")
    os.makedirs(OUT, exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=1)
    ok = all(r["pass"] for r in results.values())
    print("all_pass", ok, "saved", path)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
