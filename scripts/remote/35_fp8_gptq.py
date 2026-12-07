"""보정 통계(XᵀX)로 선형층 가중치의 FP8 반올림을 고른다(GPTQ). GPU 인스턴스에서 실행한다.

    cd ~ && ~/venvs/anima/bin/python ~/nkidnn/remote/35_fp8_gptq.py --gram ~/nkidnn/out/fp8_gram.pt

XᵀX는 04_capture_reference.py --gram으로 모은다(23_quality_set.py --gram이 프롬프트 묶음을 돌린다).
층마다 가까운 값 반올림(RTN)과 GPTQ의 출력 오차를 같이 적는다. 오차는 보정 입력에 대한 상대값
sqrt(tr(E H Eᵀ) / tr(W H Wᵀ))이다. 결과 가중치는 FP8 격자의 값을 그대로 담은 bf16 텐서다(격자 값에
2의 거듭제곱 배율을 곱한 것이라 bf16으로 정확히 표현된다). nkidnn/quant/fp8.py의 FP8Sim(w_file)과
실행기가 읽는다.
"""

import argparse
import json
import os
import sys
import time

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))
from nkidnn.models import cosmos_predict2 as cp2  # noqa: E402
from nkidnn.quant.fp8 import LINEAR_SETS  # noqa: E402
from nkidnn.quant.gptq import fp8_grid, gptq, gram_key, output_error  # noqa: E402

OUT = os.path.expanduser("~/nkidnn/out")
MODEL = os.path.expanduser("~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")


def selftest():
    """작은 합성 문제로 gptq를 검사한다: 결과가 격자 위에 있고, 보정 입력에 대한 출력 오차가 RTN보다 작고,
    보정에 쓰지 않은 같은 분포의 입력에서도 작아야 한다. 입력에는 큰 평균과 크기가 큰 소수 특징을 넣는다."""
    g = torch.Generator().manual_seed(0)
    n_in, n_out, rows = 96, 64, 4000
    W = torch.randn(n_out, n_in, generator=g, dtype=torch.float64) * 0.05
    mix = torch.randn(n_in, n_in, generator=g, dtype=torch.float64) * 0.3 + torch.eye(n_in, dtype=torch.float64)
    scale = torch.ones(n_in, dtype=torch.float64)
    scale[:6] = 40.0
    mean = torch.randn(n_in, generator=g, dtype=torch.float64) * 5.0

    def draw(n):
        return (torch.randn(n, n_in, generator=g, dtype=torch.float64) @ mix) * scale + mean
    X, Xt = draw(rows), draw(rows)
    H = X.T @ X / rows
    quant, s = fp8_grid(W, "e4m3")
    rtn = quant(W)
    res = {}
    for name, kw in (("gptq", {}), ("gptq_no_order", {"act_order": False})):
        Q = gptq(W, H, quant, **kw)
        res[name] = {
            "on_grid": bool(torch.equal(quant(Q), Q)),
            "calib_rel": float(((W - Q) @ X.T).norm() / (W @ X.T).norm()),
            "held_out_rel": float(((W - Q) @ Xt.T).norm() / (W @ Xt.T).norm()),
        }
    res["rtn"] = {"calib_rel": float(((W - rtn) @ X.T).norm() / (W @ X.T).norm()),
                  "held_out_rel": float(((W - rtn) @ Xt.T).norm() / (W @ Xt.T).norm())}
    # 대조: H를 단위행렬로 주면(입력 통계를 모르면) 오차를 넘길 방향이 없어 RTN과 같아야 한다.
    res["identity_H_equals_rtn"] = bool(torch.equal(gptq(W, torch.eye(n_in, dtype=torch.float64), quant), rtn))
    print(json.dumps(res, indent=1))
    ok = (res["gptq"]["on_grid"] and res["identity_H_equals_rtn"]
          and res["gptq"]["calib_rel"] < 0.7 * res["rtn"]["calib_rel"]
          and res["gptq"]["held_out_rel"] < 0.7 * res["rtn"]["held_out_rel"])
    print("selftest", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    p = argparse.ArgumentParser()
    p.add_argument("--gram", required=True)
    p.add_argument("--out", default=os.path.join(OUT, "fp8_gptq_e4m3.safetensors"))
    p.add_argument("--sets", default="ffn,sproj,cproj")
    p.add_argument("--fmt", default="e4m3")
    p.add_argument("--blocks", default="", help="쉼표로 구분한 블록 번호. 비우면 전부")
    p.add_argument("--percdamp", type=float, default=0.01)
    p.add_argument("--no-act-order", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    dev = torch.device(args.device)
    suffixes = tuple(s for name in args.sets.split(",") for s in LINEAR_SETS[name])
    only = {int(b) for b in args.blocks.split(",") if b}
    sd = cp2.strip_state_dict_prefix(load_file(MODEL))
    t0 = time.time()
    stats = torch.load(args.gram, weights_only=True)
    print(f"gram: {len(stats['gram'])} matrices, sources {stats.get('sources')}, load {time.time() - t0:.0f} s", flush=True)

    names = sorted((k[:-len(".weight")] for k in sd if k.startswith("blocks.") and k.endswith(".weight")
                    and k[:-len(".weight")].endswith(suffixes)), key=lambda n: (int(n.split(".")[1]), n))
    out, report = {}, []
    for name in names:
        if only and int(name.split(".")[1]) not in only:
            continue
        key = gram_key(name)
        if key not in stats["gram"]:
            print(f"{name}: no statistics, skipped", flush=True)
            continue
        t0 = time.time()
        W = sd[name + ".weight"].to(dev, torch.float64)
        H = stats["gram"][key].to(dev) / stats["rows"][key]
        quant, scale = fp8_grid(W, args.fmt)
        rtn = quant(W)
        Q = gptq(W, H, quant, percdamp=args.percdamp, act_order=not args.no_act_order)
        Qb = Q.to(torch.bfloat16)
        assert torch.equal(Qb.double(), Q), f"{name}: grid values are not exact in bf16"
        sig = float(((W @ H) * W).sum())
        e_rtn, e_gptq = output_error(W, rtn, H), output_error(W, Q, H)
        entry = {
            "name": name, "shape": list(W.shape), "scale": scale, "rows": stats["rows"][key],
            "rel_rtn": (e_rtn / sig) ** 0.5, "rel_gptq": (e_gptq / sig) ** 0.5,
            "gain": (e_rtn / max(e_gptq, 1e-300)) ** 0.5,
            # 가중치가 원래 값에서 얼마나 움직였나(RTN은 격자 간격의 절반 이하)
            "rel_move_rtn": float((W - rtn).norm() / W.norm()), "rel_move_gptq": float((W - Q).norm() / W.norm()),
            "changed_vs_rtn": float((Q != rtn).double().mean()),
            "seconds": round(time.time() - t0, 1),
        }
        report.append(entry)
        out[name + ".weight"] = Qb.cpu()
        print(json.dumps(entry), flush=True)
        del W, H, Q, rtn

    save_file(out, args.out)
    gains = sorted(e["gain"] for e in report)
    summary = {"layers": len(report), "gain_min": gains[0], "gain_median": gains[len(gains) // 2], "gain_max": gains[-1],
               "fmt": args.fmt, "percdamp": args.percdamp, "act_order": not args.no_act_order,
               "sources": stats.get("sources")}
    print(json.dumps(summary, indent=1))
    with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
        json.dump({"summary": summary, "layers": report}, f, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
