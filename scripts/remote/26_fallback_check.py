"""융합 크로스 커널이 받지 못하는 입력에서 실행기가 세 커널 경로로 넘어가는지 칩에서 확인한다.

    NEURON_RT_VISIBLE_CORES=2 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/26_fallback_check.py

fused_cross=True 실행기는 크로스 q 가중치를 행 순서 그대로 올려 둔다. 융합 커널이 SBUF에 담지 못하는
context 길이를 만나면 그 가중치를 짝 배치로 바꿔 세 커널 경로(attn_front_fm -> attention_fm ->
attn_back_fm)로 돈다. 처음부터 fused_cross=False로 만든 실행기와 같은 커널·같은 가중치를 쓰게 되므로
출력이 비트 단위로 같아야 한다. 입력은 난수다(512x512, 배치 4를 논리 코어 하나에, context 640토큰).
"""

import json
import os
import sys
import time

import torch
import torch_neuronx
from safetensors.torch import load_file

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))
from nkidnn.kernels.cross_half import cross_half_fits  # noqa: E402
from nkidnn.models import cosmos_predict2 as cp2  # noqa: E402
from nkidnn.models.runner import KernelDiT  # noqa: E402

MODEL = os.path.expanduser("~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")


def main():
    sd = cp2.strip_state_dict_prefix(load_file(MODEL))
    bf = torch.bfloat16
    g = torch.Generator().manual_seed(0)
    cases = {"long_context_batch4": (4, 640), "normal_batch2": (2, 512)}
    result = {}
    with torch.inference_mode():
        fused = KernelDiT(cp2.build_model(sd, dtype=bf), chain="block", fused_cross=True).to("neuron")
        plain = KernelDiT(cp2.build_model(sd, dtype=bf), chain="block", fused_cross=False).to("neuron")
        for name, (batch, n_ctx) in cases.items():
            x = torch.randn(batch, 16, 1, 64, 64, generator=g).to("neuron", bf).contiguous()
            t = torch.full((batch,), 0.7).to("neuron")
            ctx = torch.randn(batch, n_ctx, 1024, generator=g).to("neuron", bf).contiguous()
            t0 = time.time()
            out_f = fused(x, t, ctx).float().cpu()
            out_p = plain(x, t, ctx).float().cpu()
            diff = out_f - out_p
            result[name] = {
                "batch": batch, "n_ctx": n_ctx,
                "plan_says_fused_fits": cross_half_fits(2048, 2048, 128, n_ctx, batch),
                "cross_path": fused.last_cross_path,
                "finite": bool(torch.isfinite(out_f).all()),
                "rel_l2_vs_three_kernel_runner": (diff.norm() / out_p.norm()).item(),
                "max_abs": diff.abs().max().item(),
                "seconds": round(time.time() - t0, 1),
            }
            print(json.dumps({name: result[name]}), flush=True)
    result["fallback_ops"] = sorted(str(op) for op in torch_neuronx.get_fallback_ops())
    ok = (result["long_context_batch4"]["cross_path"] == "three-kernel"
          and result["long_context_batch4"]["rel_l2_vs_three_kernel_runner"] == 0.0
          and result["normal_batch2"]["cross_path"] == "fused"
          and result["normal_batch2"]["rel_l2_vs_three_kernel_runner"] < 0.02)
    result["pass"] = ok
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
