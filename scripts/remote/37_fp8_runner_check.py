"""실행기(KernelDiT) 구성끼리 통과 출력과 시간을 대조한다. Trn2 인스턴스에서 실행한다.

    NKIDNN_SRC=~/nkidnn/<트랙>/src bash ~/nkidnn/remote/corerun.sh <코어> bash ~/nkidnn/remote/run.sh \
        ~/nkidnn/<트랙>/remote/37_fp8_runner_check.py --batch 1 --variants bf16,fp8 \
        [--importance ~/nkidnn/out/fp8_importance.pt --n-prot1 256]

변형(--variants, 쉼표로 구분):
    bf16    BF16 FFN, 잔차 dtype은 --residual(기본 bf16)
    fp8     FFN 절반을 FP8 커널로(KernelDiT fp8_ffn), 잔차 dtype은 --residual
    res32   BF16 FFN, 잔차 fp32(KernelDiT residual="fp32")
    res32_wrong_embed   검증의 검증: res32인데 패치 임베딩 출력(첫 잔차)을 bf16으로 반올림한다
    res32_wrong_mid     res32인데 가운데 블록 하나의 출력을 bf16으로 반올림한다
    res32_wrong_blocks  res32인데 블록마다 출력을 bf16으로 반올림한다(84곳 중 28곳)
모두 최종 구성(블록 연결, 융합 크로스, 앞뒤 단계 커널)이고 CPU 텐서를 받아 CPU 텐서를 돌려주는 시간을
잰다(호스트 시간). 품질은 같은 입력의 FP32 기준 출력(ref_<latent>_b<batch>.pt)과의 상대 L2다.
--importance를 주면 그 중요도 순으로 모델의 특징 순서를 바꾼 뒤 실행기를 만든다(보호 특징이 앞쪽 타일에
오게). 순서만 바꾼 BF16 실행기도 같이 돌려 순서 바꾸기가 결과를 바꾸지 않는지 본다.
--save-dir: 변형마다 통과 출력을 <dir>/<변형>.pt로 남긴다(다른 소스 트리의 출력과 바이트 대조용).
--rounds R: 변형 실행기를 모두 만든 뒤 R번 돌아가며 iters번씩 잰다(같은 세션의 번갈아 잰 비교). 각 차례 앞뒤로
    물리 코어별 스로틀 값과 칩 온도를 적는다. 성능 확정은 corerun.sh --perf로 부른다.
    --cool S: 차례마다 S초 쉰 뒤 잰다(온도 스로틀이 걸리기 전의 값. 칩 온도는 부하를 걸면 2~3초 만에 한도에 닿고
    빠지면 몇 초 안에 내려간다). 변형 순서는 차례마다 뒤집는다.
    --sustain N: 그 뒤 변형을 한 통과씩 번갈아 N번씩 잰다(같은 온도에서의 지속 값).
"""

import argparse
import glob
import json
import os
import re
import sys
import time

import torch
import torch_neuronx
from safetensors.torch import load_file

sys.path.insert(0, os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/src")))
import nkidnn  # noqa: E402
import nkidnn.models.runner as runner_mod  # noqa: E402
from nkidnn.models import cosmos_predict2 as cp2  # noqa: E402
from nkidnn.models.runner import KernelDiT  # noqa: E402
from nkidnn.quant.permute import apply_orders, orders_from_importance  # noqa: E402

OUT = os.path.expanduser("~/nkidnn/out")
MODEL = os.path.expanduser("~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")
SYSFS = "/sys/devices/virtual/neuron_device/neuron0"
WRONG = ("res32_wrong_embed", "res32_wrong_mid", "res32_wrong_blocks")


def compare(out, ref):
    diff = out.float() - ref.float()
    return {"finite": bool(torch.isfinite(out.float()).all()),
            "rel_l2": (diff.norm() / ref.float().norm()).item(), "max_abs": diff.abs().max().item()}


def chip_state():
    """물리 코어별 스로틀 값(255 = 제한 없음, 쉴 때 128)과 칩 온도. sysfs가 없으면 빈 값."""
    thr = {}
    for path in glob.glob(f"{SYSFS}/neuron_core*/stats/hardware/ham_throttle/throttle"):
        core = int(re.search(r"neuron_core(\d+)", path).group(1))
        try:
            with open(path) as f:
                thr[core] = f.read().strip()
        except OSError:
            pass
    try:
        with open(f"{SYSFS}/stats/hardware/temperature") as f:
            temps = [int(v) for v in f.read().split() if v.lstrip("-").isdigit()]
    except OSError:
        temps = []
    return {"throttle": {k: thr[k] for k in sorted(thr)}, "temps": temps}


class _Wrong:
    """틀린 변형: 실행기 모듈의 커널 이름을 잠시 바꿔 잔차를 한 곳(또는 블록마다) bf16으로 반올림한다."""

    def __init__(self, name, num_blocks):
        self.name, self.n = name, num_blocks
        self.saved = {}

    def __enter__(self):
        if self.name == "res32_wrong_embed":
            self.saved["embed_fp32_fm"] = runner_mod.embed_fp32_fm
            gemm = runner_mod.gemm_fm
            runner_mod.embed_fp32_fm = lambda x, w: gemm(x, w).to(torch.float32)      # bf16 출력을 fp32로
        else:
            orig = runner_mod.dit_block_fused_fm
            self.saved["dit_block_fused_fm"] = orig
            state = {"i": 0}
            every = self.name == "res32_wrong_blocks"

            def wrap(*a, **k):
                out = orig(*a, **k)
                i = state["i"] % self.n
                state["i"] += 1
                if every or i == self.n // 2:
                    out = out.to(torch.bfloat16).to(torch.float32)
                return out
            runner_mod.dit_block_fused_fm = wrap
        return self

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            setattr(runner_mod, k, v)


def runner_kwargs(name, args):
    kw = dict(chain="block", fused_cross=True, compile_edges=True, kernel_edges=True, attention=args.attention)
    residual = "fp32" if name.startswith("res32") else args.residual
    if residual != "bf16":
        kw["residual"] = residual           # bf16이면 넘기지 않는다(residual 인자가 없는 옛 실행기에서도 돈다)
    if name == "fp8":
        kw["fp8_ffn"] = {"n_prot1": args.n_prot1, "n_prot2": args.n_prot2, "prot_mode": "x",
                         "center": args.center, "center_auto": False}
    return kw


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
    p.add_argument("--residual", choices=["bf16", "fp32"], default="bf16", help="bf16·fp8 변형의 잔차 dtype")
    p.add_argument("--save-dir", default="", help="변형마다 통과 출력을 <dir>/<변형>.pt로 남긴다")
    p.add_argument("--rounds", type=int, default=0, help=">0이면 실행기를 모두 만든 뒤 차례로 돌아가며 잰다")
    p.add_argument("--cool", type=float, default=0.0, help="--rounds: 차례마다 이만큼(초) 쉰 뒤 잰다")
    p.add_argument("--sustain", type=int, default=0, help="--rounds 뒤에 변형을 한 통과씩 번갈아 이만큼씩 잰다")
    p.add_argument("--out-json", default="", help="결과 JSON 경로(기본 ~/nkidnn/out/fp8_runner_check_b<배치><tag>.json)")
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
    names = args.variants.split(",")
    result = {"latent": args.latent, "batch": args.batch, "permuted": bool(args.importance),
              "n_prot": [args.n_prot1, args.n_prot2], "attention": args.attention, "variants": names,
              "src": os.path.dirname(nkidnn.__file__), "cores": os.environ.get("NEURON_RT_VISIBLE_CORES"),
              "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG")}
    if args.save_dir:
        os.makedirs(os.path.expanduser(args.save_dir), exist_ok=True)
    outs = {}

    def build(name):
        model = cp2.build_model(sd, dtype=bf)
        apply_orders(model, *orders)
        runner = KernelDiT(model, **runner_kwargs(name, args)).to("neuron")
        kv = runner.prepare_context(ctx.to("neuron", bf).contiguous())
        return model, runner, kv

    def first_calls(name, model, runner, kv):
        t0 = time.time()
        out0 = runner.forward_cpu(x, t, kv)
        info = {"first_s": round(time.time() - t0, 1)}
        if name == "fp8" and args.center:
            # 첫 통과는 m = 0이다. 그 토큰 합으로 m을 정하면 이 입력의 실제 평균을 빼는 통과가 된다.
            result["fp8_first_pass_vs_fp32"] = compare(out0, ref["out_fp32"])
            t0 = time.time()
            runner.update_ffn_center(x.shape[3] * x.shape[4] // (model.cfg.patch_spatial ** 2))
            result["center_update_s"] = round(time.time() - t0, 2)
        out = runner.forward_cpu(x, t, kv)
        info["residual"] = getattr(runner, "residual", "bf16")
        info["residual_dtype_seen"] = str(getattr(runner, "last_residual_dtype", None))
        info["cross_path"] = getattr(runner, "last_cross_path", None)
        return out, info

    def timed(runner, kv, n):
        times = []
        out = None
        for _ in range(n):
            t0 = time.perf_counter()
            out = runner.forward_cpu(x, t, kv)
            times.append((time.perf_counter() - t0) * 1000)
        return out, sorted(times)

    def record(name, out, info, times):
        outs[name] = out
        info.update({"min_ms": round(times[0], 2), "median_ms": round(times[len(times) // 2], 2),
                     "vs_fp32": compare(out, ref["out_fp32"]), "out_dtype": str(out.dtype)})
        result[name] = info
        if args.save_dir:
            torch.save(out.contiguous(), os.path.join(os.path.expanduser(args.save_dir), f"{name}.pt"))
        print(json.dumps({name: info}), flush=True)

    with torch.inference_mode():
        if args.rounds > 0:
            # 실행기를 모두 올려 두고 차례로 돌아가며 잰다. 틀린 변형은 여기서 쓰지 않는다.
            assert not any(n in WRONG for n in names), "wrong variants are for the sequential mode"
            live = {}
            for name in names:
                model, runner, kv = build(name)
                out, info = first_calls(name, model, runner, kv)
                live[name] = (runner, kv, info, out)
            per = {name: [] for name in names}
            rounds = []
            for r in range(args.rounds):
                for name in (names if r % 2 == 0 or args.cool <= 0 else names[::-1]):
                    runner, kv, _, _ = live[name]
                    if args.cool > 0:
                        time.sleep(args.cool)
                    before = chip_state()
                    out, times = timed(runner, kv, args.iters)
                    after = chip_state()
                    per[name] += times
                    rounds.append({"round": r, "variant": name, "min_ms": round(times[0], 2),
                                   "median_ms": round(times[len(times) // 2], 2), "before": before, "after": after})
                    live[name] = (runner, kv, live[name][2], out)
                    print(json.dumps(rounds[-1]), flush=True)
            for name in names:
                record(name, live[name][3], live[name][2], sorted(per[name]))
            result["rounds"] = rounds
            if args.sustain > 0:
                if args.cool > 0:
                    time.sleep(args.cool)
                sus = {name: [] for name in names}
                before = chip_state()
                for _ in range(args.sustain):
                    for name in names:
                        runner, kv, _, _ = live[name]
                        t0 = time.perf_counter()
                        runner.forward_cpu(x, t, kv)
                        sus[name].append((time.perf_counter() - t0) * 1000)
                after = chip_state()
                result["sustain"] = {"passes_each": args.sustain, "before": before, "after": after,
                                     **{name: {"min_ms": round(min(v), 2),
                                               "median_ms": round(sorted(v)[len(v) // 2], 2),
                                               "last10_median_ms": round(sorted(v[-10:])[len(v[-10:]) // 2], 2),
                                               "times_ms": [round(u, 2) for u in v]} for name, v in sus.items()}}
                print(json.dumps({k: (v if not isinstance(v, dict) or "times_ms" not in v else
                                      {kk: vv for kk, vv in v.items() if kk != "times_ms"})
                                  for k, v in result["sustain"].items() if k not in ("before", "after")}), flush=True)
        else:
            for name in names:
                if name in WRONG:
                    with _Wrong(name, 0) as w:
                        model, runner, kv = build(name)
                        w.n = runner.num_blocks
                        out, info = first_calls(name, model, runner, kv)
                        out, times = timed(runner, kv, max(1, args.iters // 4))
                else:
                    model, runner, kv = build(name)
                    out, info = first_calls(name, model, runner, kv)
                    out, times = timed(runner, kv, args.iters)
                record(name, out, info, times)
                del runner, kv, model
        if "bf16" in outs and "fp8" in outs:
            result["fp8_vs_bf16"] = compare(outs["fp8"], outs["bf16"])
        if "bf16" in outs and "res32" in outs:
            result["res32_vs_bf16"] = compare(outs["res32"], outs["bf16"])

    result["chip_state_end"] = chip_state()
    result["fallback_ops"] = sorted(str(op) for op in torch_neuronx.get_fallback_ops())
    print(json.dumps({k: v for k, v in result.items() if k != "rounds"}, indent=2))
    path = os.path.expanduser(args.out_json) if args.out_json else \
        os.path.join(OUT, f"fp8_runner_check_b{args.batch}{args.tag}.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
