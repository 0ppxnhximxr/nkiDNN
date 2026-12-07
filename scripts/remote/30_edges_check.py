"""블록 앞뒤 단계를 커널로 하는 경로(KernelDiT kernel_edges)를 기존 경로와 대조한다. Trn2 인스턴스에서 실행한다.

    NEURON_RT_VISIBLE_CORES=3 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/30_edges_check.py --batch 1

둘 다 CPU 텐서를 받아 CPU 텐서를 돌려주는 시간을 잰다(샘플러가 CPU에서 부르는 조건). 기존 경로는 블록
앞뒤 단계를 그래프 둘로 컴파일한 것이다(compile_edges). 새 경로는 패치 자르기·풀기를 CPU에서 하고 패치
임베딩과 마지막 층을 커널로 하며, 타임스텝에만 의존하는 변조 벡터를 기억해 둔다. 여기서 재는 시간은
호스트 시간이다.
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
    return {"finite": bool(torch.isfinite(out.float()).all()),
            "rel_l2": (diff.norm() / ref.float().norm()).item(), "max_abs": diff.abs().max().item()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--latent", type=int, default=128)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--iters", type=int, default=8)
    args = p.parse_args()

    ref = torch.load(os.path.join(OUT, f"ref_{args.latent}_b{args.batch}.pt"))
    sd = cp2.strip_state_dict_prefix(load_file(MODEL))
    bf = torch.bfloat16
    x, t, ctx = ref["x"], ref["t"], ref["ctx"]
    result = {"latent": args.latent, "batch": args.batch}
    outs = {}

    with torch.inference_mode():
        for name, kw in (("compiled_edges", dict(compile_edges=True)),
                         ("kernel_edges", dict(compile_edges=True, kernel_edges=True))):
            runner = KernelDiT(cp2.build_model(sd, dtype=bf), chain="block", fused_cross=True, **kw).to("neuron")
            kv = runner.prepare_context(ctx.to("neuron", bf).contiguous())

            if kw.get("kernel_edges"):
                def call():
                    return runner.forward_cpu(x, t, kv)
            else:
                def call():
                    return runner(x.to("neuron", bf).contiguous(), t.to("neuron").contiguous(), context_kv=kv).float().cpu()

            t0 = time.time()
            call()
            first = round(time.time() - t0, 1)
            call()
            times = []
            for _ in range(args.iters):
                t0 = time.perf_counter()
                out = call()
                times.append((time.perf_counter() - t0) * 1000)
            times.sort()
            outs[name] = out
            result[name] = {"first_s": first, "min_ms": round(times[0], 2), "median_ms": round(times[len(times) // 2], 2),
                            "vs_fp32": compare(out, ref["out_fp32"])}
            if kw.get("kernel_edges"):
                result[name]["timestep_cache_misses"] = runner.tmod_misses
            del runner, kv
        result["kernel_vs_compiled_edges"] = compare(outs["kernel_edges"], outs["compiled_edges"])

    result["fallback_ops"] = sorted(str(op) for op in torch_neuronx.get_fallback_ops())
    print(json.dumps(result, indent=2))
    with open(os.path.join(OUT, f"edges_check_b{args.batch}.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
