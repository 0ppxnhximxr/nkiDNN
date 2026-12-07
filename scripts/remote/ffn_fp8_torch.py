"""ffn_half_fp8_fm을 PyTorch(neuron 장치)에서 부르는 경로를 확인한다. 인스턴스에서 실행한다.

    NEURON_RT_VISIBLE_CORES=1 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/ffn_fp8_torch.py --tokens 4096 --batch 1

torch에는 NKI의 float8_e4m3(inf/NaN이 있는 옛 형식, 최대 240)에 해당하는 dtype이 없다(torch.float8_e4m3fn은
최대 448인 다른 형식이다). 그래서 FP8 가중치를 비트 그대로 torch.uint8 텐서에 담아 넘기고, 커널이
w.view(nl.float8_e4m3)로 다시 해석한다. 결과를 NumPy 기준 구현(ffn_half_fp8_ref)과 대조하고, 같은 비트를
torch.float8_e4m3fn으로 넘기면 커널이 거부하는지도 본다(형식이 달라 조용히 틀리면 안 된다).
시간은 호스트 시간(동기화 포함)이다.
"""

import argparse
import json
import os
import sys
import time

import ml_dtypes
import numpy as np
import torch
import torch_neuronx  # noqa: F401

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))
from nkidnn.kernels.ffn_fp8 import ffn_fp8_prepare, ffn_half_fp8_fm, ffn_half_fp8_ref  # noqa: E402

REAL = os.path.expanduser("~/nkidnn/out/ffn/act_comfy_step10.pt")
BF16 = ml_dtypes.bfloat16


def rel_l2(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=4096)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--block", type=int, default=13)
    args = p.parse_args()

    blk = torch.load(REAL)["blocks"][args.block]
    B, ts = args.batch, args.tokens // args.batch
    x = blk["x"][:B, :ts, :].to(torch.bfloat16)
    D = x.shape[-1]
    x_T = x.permute(2, 0, 1).reshape(D, B * ts).contiguous()
    s1p = (1.0 + blk["scale"][:B].to(torch.bfloat16).float()).numpy()
    shift = blk["shift"][:B].to(torch.bfloat16).float().numpy()
    gate = blk["gate"][:B].to(torch.bfloat16).float().numpy()
    w1 = blk["w1"].float().numpy()
    w2 = blk["w2"].float().numpy()
    prep = ffn_fp8_prepare(w1, w2, s1p, shift, gate, a2_amax=64.0)
    kw = prep["kw"]
    x_np = x_T.view(torch.int16).numpy().view(BF16)
    ref = ffn_half_fp8_ref(x_np, prep["w1_hi"], prep["w2_hi"], prep["vec"], batch=B, a2_max=kw["a2_max"])

    dev = "neuron"
    xn = x_T.to(dev)
    w1n = torch.from_numpy(prep["w1q"].view(np.uint8)).to(dev)
    w2n = torch.from_numpy(prep["w2q"].view(np.uint8)).to(dev)
    vn = torch.from_numpy(prep["vecs"]).to(dev)
    result = {"shape": {"D": D, "H": w1.shape[0], "T": B * ts, "B": B},
              "dtypes": {"x": str(xn.dtype), "w1q": str(w1n.dtype), "vecs": str(vn.dtype)}}
    with torch.inference_mode():
        t0 = time.time()
        out = ffn_half_fp8_fm(xn, w1n, w2n, vn, **kw)
        torch.neuron.synchronize()
        result["first_call_s"] = round(time.time() - t0, 1)
        times = []
        for _ in range(10):
            t0 = time.time()
            out = ffn_half_fp8_fm(xn, w1n, w2n, vn, **kw)
            torch.neuron.synchronize()
            times.append(round((time.time() - t0) * 1000, 3))
        result["call_ms_host"] = sorted(times)
        o = out.cpu().float().numpy()
        result["out_dtype"] = str(out.dtype)
        result["rel_l2_out_vs_fp8ref"] = rel_l2(o, ref["out"])
        result["rel_l2_upd_vs_fp8ref"] = rel_l2(o - x_np.astype(np.float32), ref["upd"])
        # bf16 출력은 residual 반올림이 갱신항을 덮는다. 기준 출력을 같은 bf16으로 반올림해 비교한다.
        ref16 = ref["out"].astype(BF16).astype(np.float32)
        result["rel_l2_out_vs_fp8ref_bf16"] = rel_l2(o, ref16)
        result["frac_equal_to_bf16_ref"] = float((o == ref16).mean())
        result["max_ulp_diff_vs_bf16_ref"] = int(np.abs(o.astype(BF16).view(np.int16).astype(np.int32)
                                                        - ref16.astype(BF16).view(np.int16).astype(np.int32)).max())
        result["finite"] = bool(np.isfinite(o).all())

        # 같은 비트를 torch.float8_e4m3fn(다른 형식)으로 넘기면 거부되어야 한다
        try:
            w1f = w1n.cpu().view(torch.float8_e4m3fn).to(dev)
            w2f = w2n.cpu().view(torch.float8_e4m3fn).to(dev)
            ffn_half_fp8_fm(xn, w1f, w2f, vn, **kw)
            torch.neuron.synchronize()
            result["e4m3fn_input"] = "accepted (unexpected)"
        except Exception as exc:
            result["e4m3fn_input"] = f"rejected: {type(exc).__name__}: {str(exc)[:300]}"
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
