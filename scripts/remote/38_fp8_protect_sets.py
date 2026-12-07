"""보호할 잔차 특징을 어떻게 고르느냐에 따라 활성값 반올림 오차를 얼마나 덮는지 잰다. GPU 인스턴스에서 실행한다.

    cd ~ && ~/venvs/anima/bin/python ~/nkidnn/remote/38_fp8_protect_sets.py --device cuda

한 번 통과(ref_128_b1.pt)에서 LayerNorm 뒤 선형층마다 특징별 중요도(토큰 평균을 뺀 입력의 제곱 평균 x
가중치 열의 제곱합)를 구하고, 고른 특징 집합이 그 층 중요도의 몇 %를 덮는지 본다. 고르는 방법:
  layer    그 층, 이 통과의 상위 k개(층마다 다른 집합. 커널로는 못 한다: 잔차의 특징 순서는 모든 블록이 같이 쓴다)
  pass     이 통과에서 층마다 합이 1이 되게 맞춰 더한 중요도의 상위 k개(모든 층이 같은 집합)
  file     미리 저장한 중요도 파일(다른 프롬프트의 샘플링 전체)로 같은 방식으로 고른 k개
잔차 특징의 순서를 한 번 바꿔 두는 방식은 file에 해당한다. layer와의 차이가 그 방식의 손실이다.
"""

import argparse
import json
import os
import sys

import torch
from safetensors.torch import load_file

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))
from nkidnn.models import cosmos_predict2 as cp2  # noqa: E402
from nkidnn.quant.fp8 import LN_FED  # noqa: E402

OUT = os.path.expanduser("~/nkidnn/out")
MODEL = os.path.expanduser("~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--file", default=os.path.join(OUT, "fp8_importance.pt"))
    p.add_argument("--sizes", default="128,256,512")
    args = p.parse_args()
    dev = torch.device(args.device)
    ref = torch.load(os.path.join(OUT, "ref_128_b1.pt"))
    sd = cp2.strip_state_dict_prefix(load_file(MODEL))
    imp = {}
    with torch.inference_mode():
        model = cp2.build_model(sd, dtype=torch.bfloat16, device=dev)
        hooks = []
        for name, mod in model.named_modules():
            if name.startswith("blocks.") and name.endswith(LN_FED):
                def hook(m, inp, n=name):
                    x = inp[0].float()
                    xc = x - x.mean(dim=-2, keepdim=True)
                    imp[n] = (xc.pow(2).mean(dim=(0, 1)) * m.weight.float().pow(2).sum(dim=0)).double().cpu()
                hooks.append(mod.register_forward_pre_hook(hook))
        model(ref["x"].to(dev), ref["t"].to(dev), ref["ctx"].to(dev))
    saved = torch.load(args.file, weights_only=True)

    def shared(table):
        tot = None
        for n, v in table.items():
            if n.endswith(LN_FED):
                v = v.double()
                tot = v / v.sum() if tot is None else tot + v / v.sum()
        return tot

    rank_pass, rank_file = shared(imp), shared(saved)
    res = {}
    for k in [int(s) for s in args.sizes.split(",")]:
        idx_pass, idx_file = rank_pass.topk(k).indices, rank_file.topk(k).indices
        rows = {}
        for suffix in ("mlp.layer1", "self_attn.q_proj", "cross_attn.q_proj"):
            cov = {"layer": [], "pass": [], "file": []}
            for n, v in imp.items():
                if not n.endswith(suffix):
                    continue
                tot = v.sum()
                cov["layer"].append(float(v.topk(k).values.sum() / tot))
                cov["pass"].append(float(v[idx_pass].sum() / tot))
                cov["file"].append(float(v[idx_file].sum() / tot))
            rows[suffix] = {m: {"mean": round(sum(c) / len(c), 3), "min": round(min(c), 3)} for m, c in cov.items()}
        rows["overlap_file_pass"] = round(len(set(idx_pass.tolist()) & set(idx_file.tolist())) / k, 3)
        res[k] = rows
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
