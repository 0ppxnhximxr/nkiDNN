"""BF16 통과의 오차 가운데 잔차 스트림을 BF16으로 두는 데서 오는 몫을 잰다. torch가 있는 곳에서 실행한다.

    cd ~ && ~/venvs/anima/bin/python ~/nkidnn/remote/39_residual_precision.py --device cuda

같은 입력(ref_128_b1.pt)을 세 가지로 돌려 FP32 출력과 비교한다.
  bf16            가중치, 계산, 잔차 모두 BF16(기준 구현의 BF16 모드)
  bf16 + fp32 res 가중치와 행렬곱 입력은 BF16, 잔차 스트림만 FP32(LayerNorm과 잔차 덧셈이 FP32에서 된다)
잔차 값은 1만~3만까지 커서 BF16의 반올림 간격이 수십~수백이다. 잔차를 FP32로 두면 그 반올림이 사라진다.
우리 커널은 LayerNorm과 잔차 덧셈을 이미 FP32로 하고 저장할 때만 BF16으로 반올림하므로, HBM의 잔차를
FP32로 바꾸면 이 구성이 된다.
"""

import argparse
import json
import os
import sys

import torch
from safetensors.torch import load_file

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))
from nkidnn.models import cosmos_predict2 as cp2  # noqa: E402

OUT = os.path.expanduser("~/nkidnn/out")
MODEL = os.path.expanduser("~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")


def rel_l2(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=1)
    args = p.parse_args()
    dev = torch.device(args.device)
    ref = torch.load(os.path.join(OUT, f"ref_128_b{args.batch}.pt"))
    x, t, ctx = ref["x"].to(dev), ref["t"].to(dev), ref["ctx"].to(dev)
    sd = cp2.strip_state_dict_prefix(load_file(MODEL))
    res = {}
    with torch.inference_mode():
        model = cp2.build_model(sd, dtype=torch.float32, device=dev)
        out32 = model(x, t, ctx).float()
        del model
        model = cp2.build_model(sd, dtype=torch.bfloat16, device=dev)
        res["bf16"] = rel_l2(model(x, t, ctx), out32)
        embed = model.embed_input

        def embed_fp32(xx, padding_mask=None):
            tokens, grid = embed(xx, padding_mask)
            return tokens.float(), grid
        model.embed_input = embed_fp32
        res["bf16_fp32_residual"] = rel_l2(model(x, t, ctx), out32)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
