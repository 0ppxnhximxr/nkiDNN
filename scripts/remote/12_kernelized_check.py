"""절반을 NKI 커널로 바꿔 끼운 DiT를 Trn2에서 돌려 기준과 대조한다. 인스턴스에서 실행한다.

    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/12_kernelized_check.py --latent 128 --batch 2 --halves mlp

같은 입력을 커널 없는 자체 구현(같은 장치, 같은 dtype)으로도 돌려 둘을 비교한다.
기준 출력은 02_dit_check.py --stage cpu 가 만든 ref_<latent>_b<batch>.pt 다.
여기서 재는 시간은 호스트에서 본 호출 시간이다.
"""

import argparse
import json
import os
import sys
import time

import torch
import torch_neuronx
from safetensors.torch import load_file

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))
from nkidnn.models import cosmos_predict2 as cp2  # noqa: E402
from nkidnn.models.kernelized import attach_kernels, kernel_summary  # noqa: E402

OUT = os.path.expanduser("~/nkidnn/out")
MODEL = os.path.expanduser("~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")


def compare(out, ref):
    diff = out.float() - ref.float()
    return {"rel_l2": (diff.norm() / ref.float().norm()).item(), "max_abs": diff.abs().max().item()}


def timed(fn, iters):
    t0 = time.time()
    out = fn()
    torch.neuron.synchronize()
    first = round(time.time() - t0, 1)
    times = []
    for _ in range(iters):
        t0 = time.time()
        out = fn()
        torch.neuron.synchronize()
        times.append(round((time.time() - t0) * 1000, 1))
    return out.float().cpu(), first, sorted(times)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--latent", type=int, default=128)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--halves", default="mlp")
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--compile", action="store_true", help="커널을 끼운 모델을 torch.compile로도 돌린다")
    p.add_argument("--skip-stock", action="store_true")
    args = p.parse_args()

    ref = torch.load(os.path.join(OUT, f"ref_{args.latent}_b{args.batch}.pt"))
    sd = cp2.strip_state_dict_prefix(load_file(MODEL))
    bf = torch.bfloat16
    x = ref["x"].to("neuron", bf).contiguous()
    t = ref["t"].to("neuron").contiguous()
    ctx = ref["ctx"].to("neuron", bf).contiguous()
    result = {"latent": args.latent, "batch": args.batch, "halves": args.halves}

    with torch.inference_mode():
        if not args.skip_stock:
            stock = cp2.build_model(sd, dtype=bf).to("neuron")
            out_stock, first, times = timed(lambda: stock(x, t, ctx), args.iters)
            result["stock_eager"] = {"first_s": first, "call_ms": times, "vs_fp32": compare(out_stock, ref["out_fp32"])}
            del stock

        model = attach_kernels(cp2.build_model(sd, dtype=bf).to("neuron"), halves=tuple(args.halves.split(",")))
        result["kernels"] = kernel_summary(model)
        out_k, first, times = timed(lambda: model(x, t, ctx), args.iters)
        result["kernel_eager"] = {"first_s": first, "call_ms": times, "vs_fp32": compare(out_k, ref["out_fp32"])}
        if not args.skip_stock:
            result["kernel_eager"]["vs_stock_eager"] = compare(out_k, out_stock)

        if args.compile:
            compiled = torch.compile(model, backend="neuron", fullgraph=True, dynamic=False)
            try:
                out_c, first, times = timed(lambda: compiled(x, t, ctx), args.iters)
                result["kernel_compiled"] = {"first_s": first, "call_ms": times,
                                             "vs_fp32": compare(out_c, ref["out_fp32"])}
            except Exception as exc:
                result["kernel_compiled"] = {"error": f"{type(exc).__name__}: {str(exc)[:2000]}"}

    result["fallback_ops"] = sorted(str(op) for op in torch_neuronx.get_fallback_ops())
    print(json.dumps(result, indent=2))
    with open(os.path.join(OUT, f"kernelized_{args.halves.replace(',', '_')}_{args.latent}_b{args.batch}.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
