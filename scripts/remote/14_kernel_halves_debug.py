"""커널로 바꾼 절반을 블록마다 하나씩 따로 떼어 기준 경로와 대조한다. 인스턴스에서 실행한다.

    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/14_kernel_halves_debug.py --latent 128 --batch 2

전체 모델에 커널을 다 끼우면 오차가 블록을 따라 쌓여서 어디서 틀렸는지 알 수 없다.
여기서는 기준 경로(커널 없는 자체 구현, 같은 장치)를 따라가면서, 각 절반에 기준 경로의
입력을 그대로 넣고 커널 판의 출력만 비교한다. 어텐션 절반은 query별 최대 점수의 분포도
같이 찍는다. 커널의 상수 score_max가 맞는지 보려는 것이다.
"""

import argparse
import json
import math
import os
import sys

import torch
import torch_neuronx  # noqa: F401
from safetensors.torch import load_file

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))
from nkidnn.models import cosmos_predict2 as cp2  # noqa: E402
from nkidnn.models import kernelized as kz  # noqa: E402

OUT = os.path.expanduser("~/nkidnn/out")
MODEL = os.path.expanduser("~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")


def diff(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    finite = bool(torch.isfinite(a).all())
    rel = ((a - b).norm() / b.norm()).item() if finite else float("nan")
    return finite, rel


def score_stats(q, k):
    """q [B, Lq, H, dh], k [B, Lk, H, dh] (장치 텐서) -> query별 최대 scaled score의 최소·최대. CPU FP32로 계산."""
    q = q.float().cpu().permute(0, 2, 1, 3)        # [B, H, Lq, dh]
    k = k.float().cpu().permute(0, 2, 3, 1)        # [B, H, dh, Lk]
    scale = 1.0 / math.sqrt(q.shape[-1])
    lo, hi = float("inf"), float("-inf")
    for b in range(q.shape[0]):
        for h in range(q.shape[1]):
            row_max = (q[b, h] @ k[b, h]).amax(dim=-1) * scale
            lo = min(lo, row_max.min().item())
            hi = max(hi, row_max.max().item())
    return round(lo, 2), round(hi, 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--latent", type=int, default=128)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--blocks", default="", help="쉼표로 구분한 블록 번호. 비우면 전부")
    p.add_argument("--no-scores", action="store_true")
    args = p.parse_args()

    ref = torch.load(os.path.join(OUT, f"ref_{args.latent}_b{args.batch}.pt"))
    bf = torch.bfloat16
    model = cp2.build_model(cp2.strip_state_dict_prefix(load_file(MODEL)), dtype=bf).to("neuron")
    x = ref["x"].to("neuron", bf).contiguous()
    t = ref["t"].to("neuron").contiguous()
    context = ref["ctx"].to("neuron", bf).contiguous()
    only = {int(b) for b in args.blocks.split(",") if b}

    c_self = kz.shared_score_max(kz._score_bounds([b.self_attn for b in model.blocks], True))
    c_cross = kz.shared_score_max(kz._score_bounds([b.cross_attn for b in model.blocks], False))
    b_self = kz._score_bounds([b.self_attn for b in model.blocks], True)
    b_cross = kz._score_bounds([b.cross_attn for b in model.blocks], False)

    rows = []
    with torch.inference_mode():
        tokens, grid = model.embed_input(x)
        rope = model.pos_embedder(*grid, device=tokens.device, fps=None)
        emb, lora = model.embed_timestep(t, bf)
        for i, blk in enumerate(model.blocks):
            x_sa = blk.self_attn(tokens, emb, lora, rope)
            x_ca = blk.cross_attn(x_sa, emb, lora, context)
            x_ff = blk.mlp(x_ca, emb, lora)
            if not only or i in only:
                row = {"block": i, "in_absmax": round(tokens.float().abs().max().item(), 1)}
                k_sa = kz.KernelSelfAttentionHalf(blk.self_attn, c_self[i])(tokens, emb, lora, rope)
                row["self"] = diff(k_sa, x_sa)
                k_ca = kz.KernelCrossAttentionHalf(blk.cross_attn, c_cross[i])(x_sa, emb, lora, context)
                row["cross"] = diff(k_ca, x_ca)
                k_ff = kz.KernelFeedForwardHalf(blk.mlp)(x_ca, emb, lora)
                row["mlp"] = diff(k_ff, x_ff)
                row["self_C"] = None if c_self[i] is None else round(c_self[i], 2)
                row["self_bound"] = round(b_self[i], 2)
                row["cross_C"] = None if c_cross[i] is None else round(c_cross[i], 2)
                row["cross_bound"] = round(b_cross[i], 2)
                if not args.no_scores:
                    sa, ca = blk.self_attn, blk.cross_attn
                    s_shift, s_scale, _ = sa.modulation(emb, lora)
                    hn = sa.normalize(tokens, s_shift, s_scale, emb.dtype)
                    B, L, _ = hn.shape
                    hs = (B, L, sa.num_heads, sa.head_dim)
                    q = cp2.apply_rope_split_half(sa.q_norm(sa.q_proj(hn).view(hs)), rope)
                    k = cp2.apply_rope_split_half(sa.k_norm(sa.k_proj(hn).view(hs)), rope)
                    row["self_rowmax_min_max"] = score_stats(q, k)
                    c_shift, c_scale, _ = ca.modulation(emb, lora)
                    hn = ca.normalize(x_sa, c_shift, c_scale, emb.dtype)
                    q = ca.q_norm(ca.q_proj(hn).view(hs))
                    k, _ = ca.context_kv(context)
                    row["cross_rowmax_min_max"] = score_stats(q, k)
                rows.append(row)
                print(json.dumps(row), flush=True)
            tokens = x_ff

    with open(os.path.join(OUT, f"kernel_halves_debug_{args.latent}_b{args.batch}.json"), "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
