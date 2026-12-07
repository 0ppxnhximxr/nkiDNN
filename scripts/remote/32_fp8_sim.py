"""FP8 행렬곱이 DiT 한 번 통과의 출력을 얼마나 바꾸는지 모의한다. GPU 인스턴스에서 실행한다.

    cd ~ && ~/venvs/anima/bin/python ~/nkidnn/remote/32_fp8_sim.py --device cuda --plan default
    ... --selftest          # FP8 반올림 함수를 ml_dtypes와 대조(ml_dtypes가 있는 곳에서)

Trn2의 FP8 2배 모드(nc_matmul의 double_row)는 행렬곱의 두 입력이 모두 FP8이어야 하고, 누산과 출력은
FP32다. 칩에서 BF16/FP32 -> FP8 변환은 가까운 짝수로 반올림한다(31_fp8_probe.py로 확인). 그래서 여기서는
고른 행렬곱의 입력(가중치, 활성값)만 FP8 격자로 반올림하고 나머지 계산은 그대로 둔다. 실제 FP8 연산이
아니라 FP8로 표현할 수 있는 값으로 바꿔 넣는 모의다(fake quantization).

행렬곱 묶음(sets)의 뜻은 nkidnn/quant/fp8.py에 있다.

기준은 같은 장치에서 같은 구현을 FP32로 돌린 출력이다. 비교 대상인 BF16 통과의 오차는 약 1.06%다.
"""

import argparse
import json
import os
import sys
import time

import torch
from safetensors.torch import load_file

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))
from nkidnn.models import cosmos_predict2 as cp2  # noqa: E402
from nkidnn.quant.fp8 import FMT, GFLOP, LINEAR_SETS, FP8Sim, fp8_round  # noqa: E402

OUT = os.path.expanduser("~/nkidnn/out")
MODEL = os.path.expanduser("~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")

def plan_default():
    lin = ["ffn", "sproj", "cproj"]
    return [
        ("W e4m3: ffn", dict(sets=["ffn"], w="e4m3")),
        ("W e4m3: all linear", dict(sets=lin + ["ckv"], w="e4m3")),
        ("A e4m3: ffn", dict(sets=["ffn"], a="e4m3")),
        ("A e4m3: all linear", dict(sets=lin, a="e4m3")),
        ("W+A e4m3: ffn", dict(sets=["ffn"], w="e4m3", a="e4m3")),
        ("W+A e4m3: sproj", dict(sets=["sproj"], w="e4m3", a="e4m3")),
        ("W+A e4m3: cproj", dict(sets=["cproj"], w="e4m3", a="e4m3")),
        ("W+A e4m3: all linear", dict(sets=lin, w="e4m3", a="e4m3")),
        ("W+A e4m3: all linear + PV", dict(sets=lin + ["spv", "cpv"], w="e4m3", a="e4m3")),
        ("A e4m3: self QK only", dict(sets=["sqk"], a="e4m3")),
        ("W+A e4m3: everything", dict(sets=lin + ["spv", "cpv", "sqk", "cqk"], w="e4m3", a="e4m3")),
        ("W e4m3 + A e5m2: ffn", dict(sets=["ffn"], w="e4m3", a="e5m2")),
        ("W+A e5m2: ffn", dict(sets=["ffn"], w="e5m2", a="e5m2")),
        ("W+A e4m3: ffn, W scale per output", dict(sets=["ffn"], w="e4m3", a="e4m3", w_dims=(1,))),
        ("W+A e4m3: ffn, A scale per feature", dict(sets=["ffn"], w="e4m3", a="e4m3", a_dims=(0, 1))),
        ("W+A e4m3: ffn, A scale per token", dict(sets=["ffn"], w="e4m3", a="e4m3", a_dims=(2,))),
    ]


def plan_recover():
    """품질 회복 기법(center, protect)의 효과. 모두 가중치와 활성값 e4m3."""
    lin = ["ffn", "sproj", "cproj"]
    base = dict(w="e4m3", a="e4m3")
    plans = [("all linear (plain)", dict(sets=lin, **base))]
    plans.append(("all linear, center", dict(sets=lin, center=True, **base)))
    for frac in (1 / 32, 1 / 16, 1 / 8, 1 / 4):
        plans.append((f"all linear, protect {frac:.4f}", dict(sets=lin, protect=frac, **base)))
        plans.append((f"all linear, center + protect {frac:.4f}", dict(sets=lin, center=True, protect=frac, **base)))
    for one in lin:
        plans.append((f"{one} (plain)", dict(sets=[one], **base)))
        plans.append((f"{one}, center + protect 0.0625", dict(sets=[one], center=True, protect=1 / 16, **base)))
        plans.append((f"{one}, center + protect 0.1250", dict(sets=[one], center=True, protect=1 / 8, **base)))
    # 가중치만, 활성값만 따로: 어느 쪽 잡음이 남는지
    plans.append(("W only all linear, center + protect 0.1250", dict(sets=lin, w="e4m3", center=True, protect=1 / 8)))
    plans.append(("A only all linear, center + protect 0.1250", dict(sets=lin, a="e4m3", center=True, protect=1 / 8)))
    return plans


def plan_center():
    """center를 어디에, 무엇으로 하느냐에 따른 차이. 선형층 전부, 가중치와 활성값 e4m3."""
    lin = ["ffn", "sproj", "cproj"]
    base = dict(sets=lin, w="e4m3", a="e4m3")
    plans = [("plain", dict(**base))]
    for prot in (0.0, 1 / 16):
        tag = f", protect {prot:.4f}" if prot else ""
        plans += [
            (f"mean, all{tag}", dict(center="mean", protect=prot, **base)),
            (f"mean, LN-fed only{tag}", dict(center="mean", center_on="ln", protect=prot, **base)),
            (f"mean, rest only{tag}", dict(center="mean", center_on="rest", protect=prot, **base)),
            (f"shift (LN-fed){tag}", dict(center="shift", protect=prot, **base)),
            (f"shift + mean for rest{tag}", dict(center="shift+mean", protect=prot, **base)),
            (f"mean, all, mean path with FP8 weights{tag}", dict(center="mean", mean_w="fp8", protect=prot, **base)),
            (f"shift + mean, mean path with FP8 weights{tag}", dict(center="shift+mean", mean_w="fp8", protect=prot, **base)),
        ]
    return plans


def selftest():
    import ml_dtypes
    import numpy as np
    rng = np.random.default_rng(0)
    v = (rng.standard_normal(400000) * np.exp(rng.uniform(-14, 7, 400000))).astype(np.float32)
    res = {}
    for fmt, npdt in (("e4m3", ml_dtypes.float8_e4m3), ("e5m2", ml_dtypes.float8_e5m2)):
        mine = fp8_round(torch.from_numpy(v), fmt).numpy()
        ref = v.astype(npdt).astype(np.float32)
        ok = np.isfinite(ref)
        res[fmt] = {"compared": int(ok.sum()), "equal": float((mine[ok] == ref[ok]).mean()),
                    "out_of_range_clamped": bool((np.abs(mine[~ok]) == FMT[fmt][2]).all())}
    print(json.dumps(res, indent=1))
    return 0 if all(r["equal"] == 1.0 for r in res.values()) else 1


def rel_l2(out, ref):
    d = out.float() - ref.float()
    return (d.norm() / ref.float().norm()).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--base", choices=["fp32", "bf16"], default="fp32", help="FP8로 바꾸지 않는 부분의 dtype")
    p.add_argument("--latent", type=int, default=128)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--plan", default="default")
    p.add_argument("--only", default="", help="이름에 이 문자열이 든 구성만")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--tag", default="")
    args = p.parse_args()
    if args.selftest:
        return selftest()

    ref = torch.load(os.path.join(OUT, f"ref_{args.latent}_b{args.batch}.pt"))
    dev = torch.device(args.device)
    x, t, ctx = ref["x"].to(dev), ref["t"].to(dev), ref["ctx"].to(dev)
    sd = cp2.strip_state_dict_prefix(load_file(MODEL))
    result = {"device": str(dev), "base": args.base, "latent": args.latent, "batch": args.batch, "configs": []}
    total = sum(GFLOP.values())

    with torch.inference_mode():
        model = cp2.build_model(sd, dtype=torch.float32, device=dev)
        out32 = model(x, t, ctx).float()
        result["fp32_vs_saved_cpu_fp32"] = rel_l2(out32.cpu(), ref["out_fp32"])
        if args.base == "bf16":
            del model
            model = cp2.build_model(sd, dtype=torch.bfloat16, device=dev)
        base_out = model(x, t, ctx).float()
        result["base_vs_fp32"] = rel_l2(base_out, out32)
        print(json.dumps({k: v for k, v in result.items() if k != "configs"}), flush=True)

        sim = FP8Sim(model)
        for name, cfg in {"default": plan_default, "recover": plan_recover, "center": plan_center}[args.plan]():
            if args.only and args.only not in name:
                continue
            t0 = time.time()
            sim.apply(**cfg)
            out = model(x, t, ctx).float()
            sim.restore()
            fp8_gflop = sum(GFLOP[s] for s in cfg["sets"]) if (cfg.get("w") and cfg.get("a")) or \
                (cfg.get("a") and not set(cfg["sets"]) & set(LINEAR_SETS)) else 0.0
            entry = {
                "name": name, "rel_l2_vs_fp32": rel_l2(out, out32), "finite": bool(torch.isfinite(out).all()),
                "fp8_flop_share": round(fp8_gflop / total, 3), "center": cfg.get("center", False), "center_on": cfg.get("center_on", "all"), "mean_w": cfg.get("mean_w", "exact"),
                "protect": cfg.get("protect", 0.0),
                # FP8 행렬곱이 2배 빠르고 나머지가 그대로일 때의 이상적인 통과 속도 배수.
                # protect한 특징은 수축 축의 칸을 둘씩 더 쓰므로 FP8 행렬곱 시간이 그만큼 는다.
                "ideal_speedup": round(total / (total - fp8_gflop + 0.5 * fp8_gflop * (1 + 2 * cfg.get("protect", 0.0))), 3),
                "seconds": round(time.time() - t0, 1),
            }
            result["configs"].append(entry)
            print(json.dumps(entry), flush=True)

    path = os.path.join(OUT, f"fp8_sim_{args.plan}_{args.base}_b{args.batch}{args.tag}.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=1)
    print("saved", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
