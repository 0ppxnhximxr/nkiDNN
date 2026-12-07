"""특징 순서 바꾸기(nkidnn/quant/permute.py)가 모델 출력을 바꾸지 않는지 확인한다. torch가 있는 곳 어디서나 돈다.

    cd ~ && ~/venvs/anima/bin/python ~/nkidnn/remote/36_permute_check.py --device cpu

FP32 모델의 한 번 통과(ref_128_b1.pt)를 세 번 한다: 원래 모델, 잔차 특징과 블록별 은닉 특징의 순서를
임의로 바꾼 모델, 그리고 대조용으로 한 곳(마지막 층의 열)을 일부러 빼먹고 바꾼 모델. 첫째와 둘째는
합의 순서만 달라 fp32 반올림 수준으로 같아야 하고, 셋째는 크게 달라야 한다(검사가 잡아내는지 확인).
"""

import argparse
import json
import os
import sys

import torch
from safetensors.torch import load_file

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))
from nkidnn.models import cosmos_predict2 as cp2  # noqa: E402
from nkidnn.quant.permute import permute_hidden, permute_residual  # noqa: E402

OUT = os.path.expanduser("~/nkidnn/out")
MODEL = os.path.expanduser("~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")


def rel_l2(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--latent", type=int, default=128)
    p.add_argument("--batch", type=int, default=1)
    args = p.parse_args()
    dev = torch.device(args.device)
    ref = torch.load(os.path.join(OUT, f"ref_{args.latent}_b{args.batch}.pt"))
    x, t, ctx = ref["x"].to(dev), ref["t"].to(dev), ref["ctx"].to(dev)
    sd = cp2.strip_state_dict_prefix(load_file(MODEL))
    g = torch.Generator().manual_seed(0)
    res = {}
    with torch.inference_mode():
        model = cp2.build_model(sd, dtype=torch.float32, device=dev)
        out0 = model(x, t, ctx).float()
        d = model.x_embedder.proj[1].weight.shape[0]
        perm = torch.randperm(d, generator=g)
        permute_residual(model, perm)
        for blk in model.blocks:
            permute_hidden(blk.mlp, torch.randperm(blk.mlp.layer1.weight.shape[0], generator=g))
        res["permuted_vs_original"] = rel_l2(model(x, t, ctx), out0)
        # 대조: 마지막 층의 열을 원래 순서로 되돌려 일부러 틀리게 한다.
        inv = torch.argsort(perm)
        fl = model.final_layer.linear
        fl.weight.data = fl.weight.data[:, inv.to(dev)].contiguous()
        res["broken_vs_original"] = rel_l2(model(x, t, ctx), out0)
    res["pass"] = res["permuted_vs_original"] < 1e-4 and res["broken_vs_original"] > 0.1
    print(json.dumps(res, indent=1))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
