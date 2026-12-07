"""프로세스 하나를 띄워 둔 채 이미지를 연달아 생성하며 DiT 시간과 안정성을 기록한다. Trn2 인스턴스에서 실행한다.

    NEURON_RT_VISIBLE_CORES=1-2 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/24_soak.py --images 40 --devices neuron:0,neuron:1

모델과 커널은 한 번만 올린다. 장마다 seed를 바꾸고 프롬프트를 돌려 가며 샘플링만 한다(VAE 복호는
하지 않는다. 범위 밖이다). 장마다 기록하는 것:
  sample_s        KSampler 전체 시간(샘플러의 CPU 작업 포함)
  dit_ms          DiT 호출 시간의 중앙값·최대값·합(호스트 시간, 입출력 복사 포함)
  context_s       프롬프트가 바뀌어 크로스 어텐션 K/V를 다시 만든 시간
  finite, absmax  최종 latent가 유한한지와 최대 절댓값
  rss_mb          호스트 프로세스 메모리
  die_bips, thr   샘플링 중간에 읽은 die 전력 사용률과 물리 코어별 스로틀 값
첫 장에는 커널 적재가 들어 있다. 둘째 장부터가 상주 프로세스의 실제 시간이다.
"""

import argparse
import importlib.util
import json
import os
import re
import resource
import statistics
import sys
import time

import torch
import torch_neuronx
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("capture_reference", os.path.join(HERE, "04_capture_reference.py"))
ref04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref04)

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))
from nkidnn.models import cosmos_predict2 as cp2  # noqa: E402
from nkidnn.models.multicore import MultiCoreDiT  # noqa: E402
from nkidnn.models.runner import KernelDiT  # noqa: E402

MODEL = os.path.join(ref04.MODELS, "diffusion_models", ref04.UNET_NAME)
SYS = "/sys/devices/virtual/neuron_device/neuron0"


def chip_state():
    """die별 전력 사용률(bips)과 물리 코어별 스로틀 평균값."""
    try:
        raw = open(f"{SYS}/stats/hardware/power/utilization_raw").read().strip().splitlines()[1:]
        bips = [int(line.split(",")[1]) for line in raw if line.count(",") >= 2]
        thr = []
        for c in range(8):
            first = open(f"{SYS}/neuron_core{c}/stats/hardware/ham_throttle/throttle").readline()
            m = re.search(r"mean=(\d+)/255", first)
            thr.append(int(m.group(1)) if m else -1)
        return bips, thr
    except OSError:
        return None, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", type=int, default=20)
    p.add_argument("--devices", default="neuron:0,neuron:1",
                   help="장치 목록. 'auto'면 보이는 장치를 전부 재 보고 die가 다른 가장 빠른 둘을 고른다")
    p.add_argument("--pick", type=int, default=2, help="--devices auto일 때 남길 장치 수")
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--cfg", type=float, default=4.5)
    p.add_argument("--sampler", default="euler")
    p.add_argument("--scheduler", default="simple")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--same-prompt", action="store_true", help="프롬프트를 바꾸지 않는다(K/V를 한 번만 만든다)")
    p.add_argument("--tag", default="soak")
    p.add_argument("--out-root", default=os.path.expanduser("~/nkidnn/out"))
    args = p.parse_args()

    with open(os.path.join(HERE, "quality_set.json"), encoding="utf-8") as f:
        prompts = [(e["prompt"], e["negative"]) for e in json.load(f)]
    prompts.insert(0, (ref04.PROMPT, ref04.NEGATIVE))
    if args.same_prompt:
        prompts = prompts[:1]
    auto = args.devices == "auto"
    devices = ([f"neuron:{i}" for i in range(torch.neuron.device_count())] if auto else args.devices.split(","))
    out_dir = os.path.join(args.out_root, "soak")
    os.makedirs(out_dir, exist_ok=True)

    nodes = ref04.import_comfy()
    rows = []
    t_start = time.time()
    with torch.inference_mode():
        (model,) = nodes.UNETLoader().load_unet(ref04.UNET_NAME, "default")
        (clip,) = nodes.CLIPLoader().load_clip(ref04.CLIP_NAME, "stable_diffusion")
        sd = cp2.strip_state_dict_prefix(load_file(MODEL))
        multi = MultiCoreDiT(lambda: KernelDiT(cp2.build_model(sd, dtype=torch.bfloat16), chain="block",
                                               compile_edges=True, fused_cross=True), devices)
        del sd
        load_s = round(time.time() - t_start, 1)
        calibration = None
        if auto:
            g = torch.Generator().manual_seed(0)
            calibration = multi.calibrate(torch.randn(1, 16, 1, args.height // 8, args.width // 8, generator=g),
                                          torch.full((1,), 0.7), torch.randn(1, 512, 1024, generator=g))
            devices = multi.select(args.pick)
            print(json.dumps({"calibration": calibration, "selected": devices}), flush=True)

        state = {"key": None, "kv": None, "context_s": 0.0, "calls": [], "chip": None}

        def trn2_forward(x, timesteps, context=None, **kwargs):
            t_call = time.time()
            key = (tuple(context.shape), float(context.float().sum()), float(context.float().abs().max()))
            if state["key"] != key:
                t0 = time.time()
                state["key"] = key
                state["kv"] = multi.prepare_context(context)
                state["context_s"] += time.time() - t0
                t_call = time.time()
            out = multi(x, timesteps, state["kv"])
            state["calls"].append((time.time() - t_call) * 1000)
            if len(state["calls"]) == args.steps // 2:
                state["chip"] = chip_state()
            return out

        model.model.diffusion_model.forward = trn2_forward
        cond = {}
        for i in range(args.images):
            prompt, negative = prompts[i % len(prompts)]
            if (prompt, negative) not in cond:
                cond[(prompt, negative)] = (nodes.CLIPTextEncode().encode(clip, prompt)[0],
                                            nodes.CLIPTextEncode().encode(clip, negative)[0])
            positive, neg = cond[(prompt, negative)]
            (latent,) = nodes.EmptyLatentImage().generate(args.width, args.height, 1)
            state.update(context_s=0.0, calls=[], chip=None)
            t0 = time.time()
            (samples,) = nodes.KSampler().sample(model, args.seed + i, args.steps, args.cfg, args.sampler,
                                                 args.scheduler, positive, neg, latent, denoise=1.0)
            sample_s = time.time() - t0
            final = samples["samples"].detach().float()
            calls = state["calls"]
            bips, thr = state["chip"] or (None, None)
            row = {"i": i, "seed": args.seed + i, "prompt": i % len(prompts), "sample_s": round(sample_s, 3),
                   "dit_calls": len(calls), "dit_ms_median": round(statistics.median(calls), 1),
                   "dit_ms_max": round(max(calls), 1), "dit_ms_sum": round(sum(calls), 1),
                   "context_s": round(state["context_s"], 3),
                   "finite": bool(torch.isfinite(final).all()), "absmax": round(final.abs().max().item(), 3),
                   "rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
                   "die_bips": bips, "thr": thr}
            rows.append(row)
            print(json.dumps(row), flush=True)
            if i in (0, args.images - 1):
                torch.save({"samples": final, "seed": args.seed + i, "prompt": prompt},
                           os.path.join(out_dir, f"{args.tag}_{i}_latent.pt"))

    steady = rows[1:] if len(rows) > 1 else rows
    s = [r["sample_s"] for r in steady]
    d = [r["dit_ms_median"] for r in steady]
    summary = {
        "tag": args.tag, "devices": devices, "calibration": calibration, "size": [args.width, args.height], "steps": args.steps,
        "images": len(rows), "load_s": load_s, "total_s": round(time.time() - t_start, 1),
        "first_image_sample_s": rows[0]["sample_s"],
        "steady_sample_s": {"min": min(s), "median": round(statistics.median(s), 3), "max": max(s)},
        "steady_dit_ms_median": {"min": min(d), "median": statistics.median(d), "max": max(d)},
        "steady_dit_ms_worst_call": max(r["dit_ms_max"] for r in steady),
        "steady_context_s_max": max(r["context_s"] for r in steady),
        "all_finite": all(r["finite"] for r in rows),
        "rss_mb_first_last": [rows[0]["rss_mb"], rows[-1]["rss_mb"]],
        "fallback_ops": sorted(str(op) for op in torch_neuronx.get_fallback_ops()),
    }
    print(json.dumps(summary, indent=2))
    with open(os.path.join(out_dir, f"{args.tag}.json"), "w") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
