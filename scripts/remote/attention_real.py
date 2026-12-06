"""실제 Anima 활성값에서 어텐션 점수 범위를 재고, 커널 검증용 q, k, v를 저장한다. 인스턴스에서 실행한다.

    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/attention_real.py [--step 10] [--save-blocks 0,13,25,27]

capture/stepNN.pt의 DiT 입력(x, timestep, context, t5xxl_ids 등, 배치 2 = 부정·긍정 프롬프트)으로
독립 구현(nkidnn.models.cosmos_predict2)을 FP32 CPU에서 돌리고, 모든 SDPA 호출에서
점수 s = q.k / sqrt(dh)의 head별 최대값, query별 최대값의 최소·최대를 기록한다.
체크포인트 RMSNorm 가중치로 구한 상한(attention_bound.py)과 나란히 출력한다.
--save-blocks의 블록은 q, k, v를 bf16 [B, H, L, D]로 out/attn_real/에 저장한다(커널 검증 입력).
"""

import argparse
import json
import math
import os
import sys
import time

import ml_dtypes
import numpy as np
import torch

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))
from nkidnn.models import cosmos_predict2 as cp2  # noqa: E402

MODEL = os.path.expanduser("~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")
CAP = os.path.expanduser("~/nkidnn/out/capture")
OUT = os.path.expanduser("~/nkidnn/out/attn_real")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--step", type=int, default=10)
    p.add_argument("--save-blocks", default="0,13,25,27")
    p.add_argument("--ref", default=None, help="capture 대신 out/ref_*.pt(x, t, ctx)를 입력으로 쓴다. 저장 이름 앞에 tag가 붙는다")
    p.add_argument("--tag", default=None)
    args = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    save_blocks = {int(b) for b in args.save_blocks.split(",") if b}
    torch.set_num_threads(os.cpu_count())

    from safetensors.torch import load_file
    model = cp2.build_model(cp2.strip_state_dict_prefix(load_file(MODEL)), dtype=torch.float32)
    if args.ref:
        r = torch.load(os.path.expanduser(args.ref), map_location="cpu", weights_only=False)
        rec = {"x": r["x"], "timesteps": r["t"], "context": r["ctx"], "output": None}
        kw = {}
    else:
        rec = torch.load(f"{CAP}/step{args.step:02d}.pt", map_location="cpu", weights_only=False)["calls"][0]
        kw = {k: v for k, v in rec["other_kwargs"].items() if torch.is_tensor(v)}
    ftag = args.tag or f"step{args.step:02d}"
    print("inputs:", {k: tuple(v.shape) for k, v in [("x", rec["x"]), ("t", rec["timesteps"]),
                                                     ("context", rec["context"])] + list(kw.items())})

    bounds = json.load(open(os.path.expanduser("~/nkidnn/out/attention_bound.json")))
    orig = cp2.F.scaled_dot_product_attention
    stats = []
    dit_calls = {"n": 0}

    def sdpa(q, k, v, *a, **k2):
        B, H, L, D = q.shape
        Tk = k.shape[2]
        tag = None
        if L == rec["x"].shape[-1] * rec["x"].shape[-2] // 4 and H == 16:
            idx = dit_calls["n"]
            dit_calls["n"] += 1
            tag = (idx // 2, "self_attn" if idx % 2 == 0 else "cross_attn")
        if tag is not None:
            scale = 1.0 / math.sqrt(D)
            qf, kf = q.float(), k.float()
            head_max = torch.empty(B, H)
            rowmax_min = torch.empty(B, H)
            rowmax_max = torch.empty(B, H)
            for b in range(B):
                s = torch.matmul(qf[b], kf[b].transpose(-1, -2)) * scale    # [H, L, Tk]
                rm = s.max(-1).values
                head_max[b] = s.amax((-1, -2))
                rowmax_min[b] = rm.min(-1).values
                rowmax_max[b] = rm.max(-1).values
                del s
            blk, kind = tag
            bnd = bounds[kind][blk]
            row = {"block": blk, "kind": kind, "tk": Tk,
                   "score_max": round(float(head_max.max()), 3),
                   "rowmax_min": round(float(rowmax_min.min()), 3),
                   "rowmax_max": round(float(rowmax_max.max()), 3),
                   "qnorm_max": round(float(qf.norm(dim=-1).max()), 3),
                   "knorm_max": round(float(kf.norm(dim=-1).max()), 3),
                   "cs_data": round(float(qf.norm(dim=-1).amax((0, 2)).max() * kf.norm(dim=-1).amax((0, 2)).max()) * scale, 3),
                   "bound_plane": round(bnd["plane_bound"], 3), "bound_cs": round(bnd["cs_bound"], 3)}
            stats.append(row)
            print(json.dumps(row), flush=True)
            if blk in save_blocks:
                bf = lambda t: t.detach().float().numpy().astype(ml_dtypes.bfloat16)
                np.savez(f"{OUT}/{ftag}_b{blk:02d}_{kind}.npz", q=bf(q), k=bf(k), v=bf(v))
        return orig(q, k, v, *a, **k2)

    cp2.F.scaled_dot_product_attention = sdpa
    t0 = time.time()
    with torch.inference_mode():
        out = model(rec["x"].float(), rec["timesteps"].float(), rec["context"].float(), **kw)
    print("forward s", round(time.time() - t0, 1))
    if rec["output"] is not None:
        ref = rec["output"].float()
        print("output rel_l2 vs capture", float((out - ref).norm() / ref.norm()))
    with open(f"{OUT}/{ftag}_score_stats.json", "w") as f:
        json.dump(stats, f, indent=1)


if __name__ == "__main__":
    main()
