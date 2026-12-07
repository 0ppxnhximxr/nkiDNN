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
from nkidnn.quant.fp8 import FMT, GFLOP, LINEAR_SETS, FP8Sim, fp8_linear_time, fp8_round  # noqa: E402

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


def plan_ffngrid():
    """보호 특징을 층별로, 한쪽만(활성값만·가중치만) 걸 때의 효과. 가중치와 활성값 e4m3, 토큰 평균 빼기.

    FFN 첫 층의 입력은 잔차 특징(D개), 둘째 층의 입력은 은닉 특징(H개)이다. 두 층의 연산량이 같으므로
    둘 다 건 보호 비율 (p1, p2)의 비용은 FFN 행렬곱 시간의 (1 + p1 + p2)배다.
    """
    l1, l2 = "mlp.layer1", "mlp.layer2"
    base = dict(w="e4m3", a="e4m3", center="mean")
    plans = [("ffn plain (no center)", dict(sets=["ffn"], w="e4m3", a="e4m3")),
             ("ffn center", dict(sets=["ffn"], **base))]
    fr = (0.0, 1 / 16, 1 / 8, 1 / 4)
    for p1 in fr:
        for p2 in fr:
            if p1 == 0 and p2 == 0:
                continue
            plans.append((f"ffn both p1={p1:.4f} p2={p2:.4f}", dict(sets=["ffn"], protect={l1: p1, l2: p2}, **base)))
    for part in ("x", "w"):
        for p in (1 / 8, 1 / 4, 1 / 2):
            plans.append((f"ffn {part}-only p1=p2={p:.4f}",
                          dict(sets=["ffn"], protect={l1: p, l2: p}, protect_part=part, **base)))
    plans.append(("ffn W exact, A fp8, center", dict(sets=["ffn"], a="e4m3", center="mean")))
    plans.append(("ffn W fp8, A exact, center", dict(sets=["ffn"], w="e4m3", center="mean")))
    lin = ["ffn", "sproj", "cproj"]
    plans.append(("sproj center", dict(sets=["sproj"], **base)))
    plans.append(("cproj center", dict(sets=["cproj"], **base)))
    plans.append(("all linear, center, protect ffn only 0.1250", dict(sets=lin, protect={l1: 1 / 8, l2: 1 / 8}, **base)))
    plans.append(("all linear, center, protect ffn 0.1250 + layer2 0.2500",
                  dict(sets=lin, protect={l1: 1 / 8, l2: 1 / 4}, **base)))
    return plans


def plan_gptq(w_file):
    """가중치를 가까운 값으로 반올림한 것(rtn)과 보정 데이터로 고른 것(gptq, 35_fp8_gptq.py)의 비교."""
    l1, l2 = "mlp.layer1", "mlp.layer2"
    ln_proj = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "cross_attn.q_proj")
    lin = ["ffn", "sproj", "cproj"]
    plans = []
    for tag, wf in (("rtn", {}), ("gptq", {"w_file": w_file})):
        base = dict(w="e4m3", a="e4m3", **wf)
        plans += [
            (f"{tag}: all linear, W only", dict(sets=lin, w="e4m3", **wf)),
            (f"{tag}: all linear plain", dict(sets=lin, **base)),
            (f"{tag}: all linear, center, exact mean path", dict(sets=lin, center="mean", **base)),
            (f"{tag}: all linear, center, fp8 mean path", dict(sets=lin, center="mean", mean_w="fp8", **base)),
            (f"{tag}: ffn plain", dict(sets=["ffn"], **base)),
            (f"{tag}: ffn, center, fp8 mean path", dict(sets=["ffn"], center="mean", mean_w="fp8", **base)),
        ]
    g = dict(w="e4m3", a="e4m3", w_file=w_file, center="mean", mean_w="fp8", protect_part="x")
    for p1, p2 in ((1 / 8, 0.0), (1 / 8, 1 / 8), (1 / 4, 0.0), (1 / 4, 1 / 8), (1 / 4, 1 / 4)):
        plans.append((f"gptq: ffn, center fp8, x-only p1={p1:.4f} p2={p2:.4f}",
                      dict(sets=["ffn"], protect={l1: p1, l2: p2}, **g)))
        plans.append((f"gptq: all linear, center fp8, x-only ffn p1={p1:.4f} p2={p2:.4f}",
                      dict(sets=lin, protect={l1: p1, l2: p2}, **g)))
        # 잔차 특징의 보호를 LN 뒤의 projection에도 건다(같은 x_lo 행을 같이 쓸 수 있다)
        plans.append((f"gptq: all linear, center fp8, x-only LN-fed p1={p1:.4f} p2={p2:.4f}",
                      dict(sets=lin, protect={l1: p1, l2: p2, **{k: p1 for k in ln_proj}}, **g)))
    return plans


def plan_gptq2(w_file):
    """보정 반올림한 가중치에 활성값 보호만 더한 구성(평균 빼기 없음, 평균 몫 계산 없음).

    평균 빼기는 주로 가중치 오차 x 토큰 평균을 없애는 기법인데, 보정 반올림이 그 항을 이미 줄인다면 커널에
    평균 경로를 둘 필요가 없다. 남는 것은 활성값 반올림이고 거의 전부 LayerNorm 뒤 층의 잔차 특징에 있다.
    """
    l1, l2 = "mlp.layer1", "mlp.layer2"
    ln_proj = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "cross_attn.q_proj")
    outs = ("self_attn.output_proj", "cross_attn.output_proj")
    lin = ["ffn", "sproj", "cproj"]
    g = dict(w="e4m3", a="e4m3", w_file=w_file, protect_part="x")
    plans = [("gptq: ffn, A exact (W only)", dict(sets=["ffn"], w="e4m3", w_file=w_file)),
             ("gptq: sproj plain", dict(sets=["sproj"], w="e4m3", a="e4m3", w_file=w_file)),
             ("gptq: cproj plain", dict(sets=["cproj"], w="e4m3", a="e4m3", w_file=w_file))]
    for p1 in (1 / 16, 1 / 8, 1 / 4):
        plans.append((f"gptq: ffn, x-only p1={p1:.4f}", dict(sets=["ffn"], protect={l1: p1}, **g)))
        plans.append((f"gptq: ffn, x-only p1={p1:.4f} p2=0.0625", dict(sets=["ffn"], protect={l1: p1, l2: 1 / 16}, **g)))
        plans.append((f"gptq: all linear, x-only ffn p1={p1:.4f}", dict(sets=lin, protect={l1: p1}, **g)))
        plans.append((f"gptq: all linear, x-only LN-fed p1={p1:.4f}",
                      dict(sets=lin, protect={l1: p1, **{k: p1 for k in ln_proj}}, **g)))
        plans.append((f"gptq: all linear, x-only LN-fed p1={p1:.4f} + layer2, out proj 0.0625",
                      dict(sets=lin, protect={l1: p1, l2: 1 / 16, **{k: p1 for k in ln_proj}, **{k: 1 / 16 for k in outs}}, **g)))
    return plans


def plan_final(w_file):
    """후보 구성의 비교: 토큰 평균 빼기(평균 몫은 원래 가중치) + LayerNorm 뒤 층의 활성값 보호.

    가중치는 가까운 값 반올림(rtn)과 보정 반올림(gptq) 둘 다 본다. 보호는 잔차 특징의 활성값 나머지만
    싣는 형태(칸 하나)이고, 비교용으로 가중치까지 싣는 형태(both)를 하나 둔다.
    """
    l1 = "mlp.layer1"
    ln_proj = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "cross_attn.q_proj")
    lin = ["ffn", "sproj", "cproj"]
    plans = []
    for tag, wf in (("rtn", {}), ("gptq", {"w_file": w_file})):
        base = dict(w="e4m3", a="e4m3", center="mean", **wf)
        for sets, nm in ((["ffn"], "ffn"), (lin, "all linear")):
            plans.append((f"{tag}: {nm}, center", dict(sets=sets, **base)))
            for p1 in (1 / 16, 1 / 8, 1 / 4):
                prot = {l1: p1} if nm == "ffn" else {l1: p1, **{k: p1 for k in ln_proj}}
                plans.append((f"{tag}: {nm}, center, x-only LN-fed p1={p1:.4f}",
                              dict(sets=sets, protect=prot, protect_part="x", **base)))
            prot = {l1: 1 / 8} if nm == "ffn" else {l1: 1 / 8, **{k: 1 / 8 for k in ln_proj}}
            plans.append((f"{tag}: {nm}, center, both LN-fed p1=0.1250", dict(sets=sets, protect=prot, **base)))
    return plans


def plan_chip():
    """칩에서 돌린 구성(37_fp8_runner_check.py)과 같은 조건의 모의: FFN만, 가까운 값 반올림, 평균 빼기 없음,
    미리 정한 잔차 특징 상위 1/8의 활성값 보호."""
    imp = os.path.join(OUT, "fp8_importance.pt")
    e = dict(sets=["ffn"], w="e4m3", a="e4m3")
    x = dict(protect={"mlp.layer1": 1 / 8}, protect_part="x")
    return [
        ("ffn plain", dict(**e)),
        ("ffn, x-only p1=1/8 static, no center", dict(protect_file=imp, **x, **e)),
        ("ffn, x-only p1=1/8 dynamic, no center", dict(**x, **e)),
        ("ffn, center, x-only p1=1/8 static", dict(center="mean", protect_file=imp, **x, **e)),
        ("ffn, center, x-only p1=1/8 dynamic", dict(center="mean", **x, **e)),
        ("ffn, center, x-only p1=1/4 static", dict(center="mean", protect_file=imp, protect={"mlp.layer1": 1 / 4},
                                                   protect_part="x", **e)),
        ("ffn, center, x-only p1=1/2 static", dict(center="mean", protect_file=imp, protect={"mlp.layer1": 1 / 2},
                                                   protect_part="x", **e)),
        ("ffn, center, x-only p1=1 (all)", dict(center="mean", protect={"mlp.layer1": 1.0}, protect_part="x", **e)),
        ("ffn, center, x-only p1=1/4 dynamic", dict(center="mean", protect={"mlp.layer1": 1 / 4}, protect_part="x", **e)),
    ]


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
    p.add_argument("--w-file", default=os.path.join(OUT, "fp8_gptq_e4m3.safetensors"), help="plan gptq가 쓸 가중치")
    p.add_argument("--residual", choices=["base", "fp32"], default="base",
                   help="fp32: 잔차 스트림만 FP32로 둔다(가중치와 행렬곱 입력은 --base 그대로)")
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
        if args.residual == "fp32":
            embed = model.embed_input

            def embed_fp32(xx, padding_mask=None):
                tokens, grid = embed(xx, padding_mask)
                return tokens.float(), grid
            model.embed_input = embed_fp32
        result["residual"] = args.residual
        base_out = model(x, t, ctx).float()
        result["base_vs_fp32"] = rel_l2(base_out, out32)
        print(json.dumps({k: v for k, v in result.items() if k != "configs"}), flush=True)

        sim = FP8Sim(model)
        plans = {"default": plan_default, "recover": plan_recover, "center": plan_center, "ffngrid": plan_ffngrid,
                 "gptq": lambda: plan_gptq(args.w_file), "gptq2": lambda: plan_gptq2(args.w_file),
                 "final": lambda: plan_final(args.w_file), "chip": plan_chip}
        for name, cfg in plans[args.plan]():
            if args.only and args.only not in name:
                continue
            t0 = time.time()
            sim.apply(**cfg)
            out = model(x, t, ctx).float()
            sim.restore()
            # FP8로 도는 연산량과 그 시간(BF16 GFLOP 단위). 선형층은 가중치와 활성값이 모두 FP8일 때만 FP8 행렬곱이다.
            lin_sets = [s for s in cfg["sets"] if s in LINEAR_SETS]
            att_gflop = sum(GFLOP[s] for s in cfg["sets"] if s not in LINEAR_SETS) if cfg.get("a") else 0.0
            lin_on = bool(cfg.get("w") and cfg.get("a"))
            protect, part = cfg.get("protect", 0.0), cfg.get("protect_part", "both")
            fp8_gflop = (sum(GFLOP[s] for s in lin_sets) if lin_on else 0.0) + att_gflop
            fp8_time = (fp8_linear_time(lin_sets, protect, part) if lin_on else 0.0) + 0.5 * att_gflop
            entry = {
                "name": name, "rel_l2_vs_fp32": rel_l2(out, out32), "finite": bool(torch.isfinite(out).all()),
                "fp8_flop_share": round(fp8_gflop / total, 3), "center": cfg.get("center", False),
                "center_on": cfg.get("center_on", "all"), "mean_w": cfg.get("mean_w", "exact"),
                "protect": protect, "protect_part": part,
                # FP8 행렬곱이 2배 빠르고 나머지가 그대로일 때의 이상적인 통과 속도 배수.
                # 보호 특징은 수축 축의 칸을 더 쓰므로 FP8 행렬곱 시간이 그만큼 는다.
                "ideal_speedup": round(total / (total - fp8_gflop + fp8_time), 3),
                "seconds": round(time.time() - t0, 1),
            }
            result["configs"].append(entry)
            print(json.dumps(entry), flush=True)

    res_tag = "_res32" if args.residual == "fp32" else ""
    path = os.path.join(OUT, f"fp8_sim_{args.plan}_{args.base}{res_tag}_b{args.batch}{args.tag}.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=1)
    print("saved", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
