"""FFN 절반을 FP8 커널로 돌리는 실행기(KernelDiT fp8_ffn)를 BF16 실행기와 대조한다. Trn2 인스턴스에서 실행한다.

    NEURON_RT_VISIBLE_CORES=1 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/37_fp8_runner_check.py --batch 1 \
        --variants bf16,fp8 [--importance ~/nkidnn/out/fp8_importance.pt --n-prot1 256]

둘 다 최종 구성(블록 연결, 융합 크로스, 앞뒤 단계 커널)이고 CPU 텐서를 받아 CPU 텐서를 돌려주는 시간을
잰다(호스트 시간). 품질은 같은 입력의 FP32 기준 출력(ref_<latent>_b<batch>.pt)과의 상대 L2다.
--importance를 주면 그 중요도 순으로 모델의 특징 순서를 바꾼 뒤 실행기를 만든다(보호 특징이 앞쪽 타일에
오게). 순서만 바꾼 BF16 실행기도 같이 돌려 순서 바꾸기가 결과를 바꾸지 않는지 본다.
"""

import argparse
import json
import os
import sys
import time

import torch
import torch_neuronx
from safetensors.torch import load_file

sys.path.insert(0, os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/src")))
from nkidnn.models import cosmos_predict2 as cp2  # noqa: E402
from nkidnn.models.runner import KernelDiT  # noqa: E402
from nkidnn.quant.permute import apply_orders, orders_from_importance  # noqa: E402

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
    p.add_argument("--variants", default="bf16,fp8")
    p.add_argument("--importance", default="", help="FP8Sim.save_importance 파일. 주면 특징 순서를 바꾼다")
    p.add_argument("--rank-layers", default="mlp.layer1",
                   help="잔차 특징의 순서를 정할 때 볼 층(접미사, 쉼표로 구분). 비우면 LayerNorm 뒤의 층 전부")
    p.add_argument("--n-prot1", type=int, default=0)
    p.add_argument("--n-prot2", type=int, default=0)
    p.add_argument("--center", action="store_true",
                   help="fp8: 토큰 평균을 뺀다. 같은 입력을 한 번 돌려 토큰 합을 얻고, 그 평균을 빼는 두 번째 통과를 잰다")
    p.add_argument("--attention", choices=["fm", "a2"], default="fm", help="블록 커널 안의 셀프 어텐션 커널")
    p.add_argument("--residual", choices=["bf16", "fp32"], default="bf16", help="잔차 스트림의 dtype")
    p.add_argument("--tag", default="")
    args = p.parse_args()

    ref = torch.load(os.path.join(OUT, f"ref_{args.latent}_b{args.batch}.pt"))
    sd = cp2.strip_state_dict_prefix(load_file(MODEL))
    bf = torch.bfloat16
    x, t, ctx = ref["x"], ref["t"], ref["ctx"]
    orders = (None, None)
    if args.importance:
        orders = orders_from_importance(torch.load(os.path.expanduser(args.importance), weights_only=True),
                                        residual_layers=args.rank_layers.split(",") if args.rank_layers else None)
    result = {"latent": args.latent, "batch": args.batch, "permuted": bool(args.importance),
              "n_prot": [args.n_prot1, args.n_prot2]}
    outs = {}
    base = dict(chain="block", fused_cross=True, compile_edges=True, kernel_edges=True, attention=args.attention,
                residual=args.residual)

    with torch.inference_mode():
        for name in args.variants.split(","):
            model = cp2.build_model(sd, dtype=bf)
            apply_orders(model, *orders)
            kw = dict(base)
            if name == "fp8":
                kw["fp8_ffn"] = {"n_prot1": args.n_prot1, "n_prot2": args.n_prot2, "prot_mode": "x",
                                 "center": args.center, "center_auto": False}
            runner = KernelDiT(model, **kw).to("neuron")
            kv = runner.prepare_context(ctx.to("neuron", bf).contiguous())
            t0 = time.time()
            out0 = runner.forward_cpu(x, t, kv)
            first = round(time.time() - t0, 1)
            centered = name == "fp8" and args.center
            if centered:
                # 첫 통과는 m = 0이다. 그 토큰 합으로 m을 정하면 이 입력의 실제 평균을 빼는 통과가 된다.
                result["fp8_first_pass_vs_fp32"] = compare(out0, ref["out_fp32"])
                t0 = time.time()
                runner.update_ffn_center(x.shape[3] * x.shape[4] // (model.cfg.patch_spatial ** 2))
                result["center_update_s"] = round(time.time() - t0, 2)
            runner.forward_cpu(x, t, kv)
            times = []
            for _ in range(args.iters):
                t0 = time.perf_counter()
                out = runner.forward_cpu(x, t, kv)
                times.append((time.perf_counter() - t0) * 1000)
            times.sort()
            outs[name] = out
            result[name] = {"first_s": first, "min_ms": round(times[0], 2), "median_ms": round(times[len(times) // 2], 2),
                            "vs_fp32": compare(out, ref["out_fp32"])}
            print(json.dumps({name: result[name]}), flush=True)
            del runner, kv, model
        if "bf16" in outs and "fp8" in outs:
            result["fp8_vs_bf16"] = compare(outs["fp8"], outs["bf16"])

    result["fallback_ops"] = sorted(str(op) for op in torch_neuronx.get_fallback_ops())
    print(json.dumps(result, indent=2))
    with open(os.path.join(OUT, f"fp8_runner_check_b{args.batch}{args.tag}.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
