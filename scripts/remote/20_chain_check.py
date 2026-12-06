"""커널을 절반·블록 단위로 한 NEFF에 묶어 부르는 실행(KernelDiT의 chain 옵션)을 따로 부르는 실행과 대조한다.

    NEURON_RT_VISIBLE_CORES=2 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/20_chain_check.py --chain half --batch 1

같은 프로세스에서 chain="none"과 지정한 chain을 둘 다 돌려 출력과 시간을 비교한다. --num-blocks로
블록 수를 줄이면 컴파일을 빨리 확인할 수 있다(이때는 FP32 기준과 비교하지 않는다).
여기서 재는 시간은 호스트 시간이다.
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
    p.add_argument("--chain", choices=["none", "half", "block"], required=True)
    p.add_argument("--compile-edges", action="store_true",
                   help="블록 앞뒤 단계를 그래프 하나씩으로 컴파일한다(비교 대상인 chain=none 쪽은 그대로 둔다)")
    p.add_argument("--fused-cross", action="store_true", help="크로스 절반에 융합 커널(cross_half_fm)을 쓴다")
    p.add_argument("--latent", type=int, default=128)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--num-blocks", type=int, default=0, help="0이면 전부")
    args = p.parse_args()

    ref = torch.load(os.path.join(OUT, f"ref_{args.latent}_b{args.batch}.pt"))
    sd = cp2.strip_state_dict_prefix(load_file(MODEL))
    bf = torch.bfloat16
    result = {"latent": args.latent, "batch": args.batch}

    with torch.inference_mode():
        x = ref["x"].to("neuron", bf).contiguous()
        t = ref["t"].to("neuron").contiguous()
        ctx = ref["ctx"].to("neuron", bf).contiguous()
        outs = {}
        for name, chain, edges, fused in (("separate", "none", False, False),
                                          ("test", args.chain, args.compile_edges, args.fused_cross)):
            runner = KernelDiT(cp2.build_model(sd, dtype=bf), chain=chain, compile_edges=edges,
                               fused_cross=fused).to("neuron")
            full = runner.num_blocks
            if args.num_blocks:
                runner.num_blocks = args.num_blocks
            kv = runner.prepare_context(ctx)

            def call():
                t0 = time.perf_counter()
                out = runner(x, t, context_kv=kv)
                torch.neuron.synchronize()
                return out, (time.perf_counter() - t0) * 1000

            t0 = time.time()
            call()
            first = round(time.time() - t0, 1)
            call()
            times = []
            for _ in range(args.iters):
                out, ms = call()
                times.append(ms)
            outs[name] = out.float().cpu()
            times.sort()
            result[name] = {"chain": chain, "compile_edges": edges, "fused_cross": fused, "first_s": first, "min_ms": round(times[0], 2), "median_ms": round(times[len(times) // 2], 2),
                             "blocks": runner.num_blocks}
            if runner.num_blocks == full:
                result[name]["vs_fp32"] = compare(outs[name], ref["out_fp32"])
            del runner, kv
        result["test_vs_separate"] = compare(outs["test"], outs["separate"])

    result["fallback_ops"] = sorted(str(op) for op in torch_neuronx.get_fallback_ops())
    print(json.dumps(result, indent=2))
    with open(os.path.join(OUT, f"chain_{args.chain}{'_edges' if args.compile_edges else ''}{'_fused' if args.fused_cross else ''}_b{args.batch}.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
