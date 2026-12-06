"""커널만으로 도는 DiT 실행기(KernelDiT)를 Trn2에서 돌려 기준과 대조하고 시간을 잰다. 인스턴스에서 실행한다.

    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/15_runner_check.py --latent 128 --batch 2

기준 출력은 02_dit_check.py --stage cpu 가 만든 ref_<latent>_b<batch>.pt 다(FP32 CPU).
--stock을 주면 커널 없는 자체 구현(같은 장치, eager)도 돌려 서로 비교한다.
여기서 재는 시간은 호스트에서 본 호출 시간이다. context의 K/V 준비는 프롬프트당 한 번이라
호출 시간에서 뺀다.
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
from nkidnn.models.runner import KernelDiT  # noqa: E402

OUT = os.path.expanduser("~/nkidnn/out")
MODEL = os.path.expanduser("~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")


def compare(out, ref):
    diff = out.float() - ref.float()
    finite = bool(torch.isfinite(out.float()).all())
    return {"finite": finite, "rel_l2": (diff.norm() / ref.float().norm()).item(), "max_abs": diff.abs().max().item()}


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
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--stock", action="store_true")
    p.add_argument("--constants", choices=["block", "shared"], default="block")
    p.add_argument("--chain", choices=["none", "half", "block"], default="block")
    p.add_argument("--no-compile-edges", action="store_true")
    p.add_argument("--no-fused-cross", action="store_true")
    args = p.parse_args()

    ref = torch.load(os.path.join(OUT, f"ref_{args.latent}_b{args.batch}.pt"))
    sd = cp2.strip_state_dict_prefix(load_file(MODEL))
    bf = torch.bfloat16
    x = ref["x"].to("neuron", bf).contiguous()
    t = ref["t"].to("neuron").contiguous()
    ctx = ref["ctx"].to("neuron", bf).contiguous()
    result = {"latent": args.latent, "batch": args.batch, "torch_neuronx": torch_neuronx.__version__}

    with torch.inference_mode():
        if args.stock:
            stock = cp2.build_model(sd, dtype=bf).to("neuron")
            out_stock, first, times = timed(lambda: stock(x, t, ctx), 3)
            result["stock_eager"] = {"first_s": first, "call_ms": times, "vs_fp32": compare(out_stock, ref["out_fp32"])}
            del stock

        t0 = time.time()
        runner = KernelDiT(cp2.build_model(sd, dtype=bf), constants=args.constants, chain=args.chain,
                           compile_edges=not args.no_compile_edges,
                           fused_cross=not args.no_fused_cross).to("neuron")
        result["build_s"] = round(time.time() - t0, 1)
        result["kernels"] = runner.summary()
        t0 = time.time()
        kv = runner.prepare_context(ctx)
        torch.neuron.synchronize()
        result["prepare_context_s"] = round(time.time() - t0, 2)

        out_k, first, times = timed(lambda: runner(x, t, context_kv=kv), args.iters)
        result["runner"] = {"first_s": first, "call_ms": times, "vs_fp32": compare(out_k, ref["out_fp32"]),
                            "vs_cpu_bf16": compare(out_k, ref["out_cpu_bf16"])}
        if args.stock:
            result["runner"]["vs_stock_eager"] = compare(out_k, out_stock)
        # Nvidia GPU에서 같은 입력으로 뽑은 출력(02_dit_check.py --stage gpu)이 있으면 그것과도 비교한다.
        gpu_path = os.path.join(OUT, f"gpu_{args.latent}_b{args.batch}.pt")
        if os.path.exists(gpu_path):
            gpu = torch.load(gpu_path)
            result["gpu"] = {"name": gpu["gpu"], "torch": gpu["torch"],
                             "gpu_bf16_vs_gpu_fp32": compare(gpu["out_gpu_bf16"], gpu["out_gpu_fp32"]),
                             "cpu_bf16_vs_gpu_fp32": compare(ref["out_cpu_bf16"], gpu["out_gpu_fp32"])}
            result["runner"]["vs_gpu_fp32"] = compare(out_k, gpu["out_gpu_fp32"])
            result["runner"]["vs_gpu_bf16"] = compare(out_k, gpu["out_gpu_bf16"])
            result["runner"]["error_ratio_to_gpu_bf16"] = round(
                result["runner"]["vs_gpu_fp32"]["rel_l2"] / result["gpu"]["gpu_bf16_vs_gpu_fp32"]["rel_l2"], 3)

    result["fallback_ops"] = sorted(str(op) for op in torch_neuronx.get_fallback_ops())
    print(json.dumps(result, indent=2))
    with open(os.path.join(OUT, f"runner_{args.latent}_b{args.batch}.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
