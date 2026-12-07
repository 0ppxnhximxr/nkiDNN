"""KernelDiT 한 번 통과의 시간을 구성 요소별로 나눈다. 인스턴스에서 실행한다.

    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/18_runner_breakdown.py --batch 1

커널 호출과 커널 밖 단계를 하나씩 감싸, 앞뒤로 장치를 기다린 뒤 호스트 시간을 잰다. 그래서
여기 나오는 커널 시간은 "디바이스 실행 시간 + 호출 한 번의 호스트 비용"이다. 디바이스 시간만
따로 잰 값(kbench, nrtpy device)과의 차이가 호출당 호스트 비용이다. 감싸지 않고 그냥 돌린
전체 시간도 같이 잰다.
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import torch
import torch_neuronx
from safetensors.torch import load_file

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))
from nkidnn.models import cosmos_predict2 as cp2  # noqa: E402
from nkidnn.models import runner as R  # noqa: E402

OUT = os.path.expanduser("~/nkidnn/out")
MODEL = os.path.expanduser("~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")

# 배치 2(토큰 8192)에서 nrtpy device 모드로 잰 커널 시간(ms). CLAUDE.md 측정 기록.
DEVICE_MS_B2 = {"front_self": 1.504, "attn_self": 1.928, "back": 0.467, "front_cross": 0.600,
                "attn_cross": 0.329, "ffn": 3.590}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--latent", type=int, default=128)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--repeat", type=int, default=100, help="커널 하나를 이어서 내는 횟수")
    p.add_argument("--synthetic", action="store_true",
                   help="기준 파일 없이 난수 입력으로 시간만 잰다(다른 해상도용). --latent는 한 변, --latent-w로 가로를 따로 준다")
    p.add_argument("--latent-w", type=int, default=0)
    p.add_argument("--energy", type=float, default=0.0,
                   help="0보다 크면 커널 종류마다 이 초만큼 이어서 돌리며 die 전력 사용률을 읽는다. "
                        "전력 x 시간이 호출 한 번의 에너지(상대값)다")
    args = p.parse_args()

    if args.synthetic:
        g = torch.Generator().manual_seed(0)
        ref = {"x": torch.randn(args.batch, 16, 1, args.latent, args.latent_w or args.latent, generator=g),
               "t": torch.full((args.batch,), 0.7), "ctx": torch.randn(args.batch, 512, 1024, generator=g)}
    else:
        ref = torch.load(os.path.join(OUT, f"ref_{args.latent}_b{args.batch}.pt"))
    sd = cp2.strip_state_dict_prefix(load_file(MODEL))
    bf = torch.bfloat16
    acc = defaultdict(list)
    on = {"v": False}

    first_call = {}       # 커널 종류별 첫 호출의 (함수, 인자). 같은 호출을 이어서 반복해 주기를 잴 때 쓴다.

    def wrap(fn, name):
        def inner(*a, **k):
            if on.get("capture") and ":" not in (key := name(a, k) if callable(name) else name):
                first_call.setdefault(key, (fn, a, k))
            if not on["v"]:
                return fn(*a, **k)
            torch.neuron.synchronize()
            t0 = time.perf_counter()
            out = fn(*a, **k)
            torch.neuron.synchronize()
            acc[name(a, k) if callable(name) else name].append((time.perf_counter() - t0) * 1000)
            return out
        return inner

    def attn_name(a, k):
        if a[1].shape[1] != a[0].shape[1]:
            return "attn_cross"
        return "attn_self" if k.get("score_max") is not None else "attn_self_general"

    R.attn_front_fm = wrap(R.attn_front_fm, lambda a, k: "front_self" if len(a) > 3 else "front_cross")
    R.attention_fm = wrap(R.attention_fm, attn_name)
    R.attn_back_fm = wrap(R.attn_back_fm, "back")
    R.ffn_half_fm = wrap(R.ffn_half_fm, "ffn")

    with torch.inference_mode():
        runner = R.KernelDiT(cp2.build_model(sd, dtype=bf)).to("neuron")
        m = runner.ref
        m.embed_input = wrap(m.embed_input, "pre:embed_input")
        m.embed_timestep = wrap(m.embed_timestep, "pre:embed_timestep")
        m.pos_embedder.forward = wrap(m.pos_embedder.forward, "pre:rope_table")
        runner.modulation = wrap(runner.modulation, "pre:modulation")
        m.final_layer.forward = wrap(m.final_layer.forward, "post:final_layer")
        m.unpatchify = wrap(m.unpatchify, "post:unpatchify")

        x_cpu, t_cpu = ref["x"], ref["t"]
        x = x_cpu.to("neuron", bf).contiguous()
        t = t_cpu.to("neuron").contiguous()
        kv = runner.prepare_context(ref["ctx"].to("neuron", bf).contiguous())

        def call():
            t0 = time.perf_counter()
            out = runner(x, t, context_kv=kv)
            torch.neuron.synchronize()
            return out, (time.perf_counter() - t0) * 1000

        for _ in range(3):
            call()
        free = sorted(call()[1] for _ in range(args.iters))

        # 입출력 복사까지 넣은 시간(샘플러가 CPU에서 부를 때의 조건)
        io = []
        for _ in range(args.iters):
            t0 = time.perf_counter()
            out = runner(x_cpu.to("neuron", bf).contiguous(), t_cpu.to("neuron").contiguous(), context_kv=kv)
            out.float().cpu()
            io.append((time.perf_counter() - t0) * 1000)

        on["v"] = True
        synced = sorted(call()[1] for _ in range(args.iters))
        on["v"] = False

        # 블록 수를 줄여 돌린다. 0블록이면 커널 밖 단계만 남고, 기울기가 블록 하나의 실제 비용이다.
        sweep = {}
        full = runner.num_blocks
        for nb in (0, full // 2, full):
            runner.num_blocks = nb
            call()
            sweep[nb] = round(sorted(call()[1] for _ in range(args.iters))[args.iters // 2], 2)
        runner.num_blocks = full

        # 같은 커널 호출을 기다리지 않고 이어서 낸 뒤 한 번만 기다린다. 호출당 시간은
        # 디바이스 실행 시간 + 커널 사이의 틈이다(호스트 비용은 겹쳐서 숨는다).
        on["capture"] = True
        call()
        on["capture"] = False
        energy = {}
        if args.energy > 0:
            import threading

            def die_bips():
                try:
                    rows = open("/sys/devices/virtual/neuron_device/neuron0/stats/hardware/power/utilization_raw"
                                ).read().strip().splitlines()[1:]
                    return max(int(r.split(",")[1]) for r in rows if r.count(",") >= 2)
                except (OSError, ValueError):
                    return None

            for name, (fn, a, k) in sorted(first_call.items()):
                samples, stop = [], threading.Event()

                def sample():
                    while not stop.is_set():
                        v = die_bips()
                        if v is not None:
                            samples.append((time.perf_counter(), v))
                        time.sleep(0.1)

                th = threading.Thread(target=sample, daemon=True)
                torch.neuron.synchronize()
                t_begin = time.perf_counter()
                th.start()
                calls = 0
                while time.perf_counter() - t_begin < args.energy:
                    for _ in range(20):
                        out = fn(*a, **k)
                    torch.neuron.synchronize()
                    calls += 20
                t_stop = time.perf_counter()
                stop.set()
                th.join()
                # 앞 1초는 전력 값이 올라오는 구간이라 뺀다
                steady = [v for ts, v in samples if ts - t_begin > 1.0]
                ms = (t_stop - t_begin) * 1000 / calls
                pw = sum(steady) / len(steady) / 100 if steady else float("nan")
                energy[name] = {"ms": round(ms, 4), "die_power_pct": round(pw, 1), "energy_pct_ms": round(pw * ms, 2)}
                time.sleep(2.0)

        period = {}
        for name, (fn, a, k) in sorted(first_call.items()):
            best = None
            for _ in range(3):
                torch.neuron.synchronize()
                t0 = time.perf_counter()
                for _ in range(args.repeat):
                    out = fn(*a, **k)
                torch.neuron.synchronize()
                dt = (time.perf_counter() - t0) * 1000 / args.repeat
                best = dt if best is None else min(best, dt)
            period[name] = round(best, 4)
        del out

    # 행렬곱 연산량에서 계산한 이상 시간(논리 코어 하나, 157.2 TFLOPS). 모델 크기는 실행기에서 읽는다.
    tokens = x.shape[0] * (x.shape[-2] // 2) * (x.shape[-1] // 2)
    D = runner.mod_w1.shape[-1]
    H = getattr(runner, "b0_ff_w1").numel() // D
    F = runner.num_heads * runner.head_dim
    n_ctx = ref["ctx"].shape[1]
    ms = lambda flop: round(flop / 157.2e12 * 1000, 4)  # noqa: E731
    ideal = {"ffn": ms(4 * tokens * D * H), "front_self": ms(6 * tokens * D * F), "front_cross": ms(2 * tokens * D * F),
             "back": ms(2 * tokens * F * D), "attn_self": ms(4 * tokens * (tokens // x.shape[0]) * F),
             "attn_cross": ms(4 * tokens * n_ctx * F)}
    ideal["block"] = round(sum(v * (2 if k == "back" else 1) for k, v in ideal.items()), 4)

    n = args.iters
    parts = {}
    for name, vals in sorted(acc.items()):
        per_fwd = len(vals) / n
        mean = sum(vals) / len(vals)
        row = {"calls_per_forward": per_fwd, "mean_ms": round(mean, 3), "min_ms": round(min(vals), 3),
               "per_forward_ms": round(mean * per_fwd, 2)}
        if args.batch == 2 and name in DEVICE_MS_B2:
            row["minus_device_ms"] = round(min(vals) - DEVICE_MS_B2[name], 3)
        parts[name] = row
    wrapped = sum(r["per_forward_ms"] for r in parts.values())
    kernels = sum(r["per_forward_ms"] for k, r in parts.items() if ":" not in k)
    result = {
        "latent": args.latent, "batch": args.batch,
        "free_run_ms": {"min": round(free[0], 1), "median": round(free[n // 2], 1)},
        "with_io_copies_ms": {"min": round(min(io), 1), "median": round(sorted(io)[n // 2], 1)},
        "synced_ms": {"min": round(synced[0], 1), "median": round(synced[n // 2], 1)},
        "kernels_per_forward_ms": round(kernels, 2),
        "outside_kernels_wrapped_ms": round(wrapped - kernels, 2),
        "unwrapped_rest_ms": round(synced[n // 2] - wrapped, 2),
        "free_run_by_num_blocks_ms": sweep,
        "per_block_ms": round((sweep[full] - sweep[0]) / full, 4),
        "back_to_back_period_ms": period,
        "energy": energy,
        "back_to_back_block_sum_ms": round(sum(v * (2 if k == "back" else 1) for k, v in period.items()
                                               if k != "attn_self_general"), 4),
        "ideal_ms": ideal,
        "parts": parts,
        "fallback_ops": sorted(str(op) for op in torch_neuronx.get_fallback_ops()),
    }
    print(json.dumps(result, indent=2))
    name = f"runner_breakdown_b{args.batch}" + (f"_{args.latent}x{args.latent_w or args.latent}" if args.synthetic else "")
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
