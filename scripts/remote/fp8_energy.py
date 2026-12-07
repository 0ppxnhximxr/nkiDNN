"""FP8 double_row와 BF16 행렬곱을 몇 초씩 이어 돌리며 die 전력, 스로틀, 온도를 읽는다. 인스턴스에서 실행한다.

    NEURON_RT_VISIBLE_CORES=1 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/fp8_energy.py --seconds 6

31_fp8_probe.py의 fp8_bench 커널을 neuron 텐서로 부른다. 호출을 기다리지 않고 이어서 내므로 칩이
쉬지 않는다(18_runner_breakdown.py --energy와 같은 방식). 두 커널은 수축 길이가 같은 누산 그룹을
돌고, FP8 쪽이 같은 시간에 두 배를 한다. 에너지는 전력 사용률 x 시간(상대값)이다.

같은 die의 다른 논리 코어가 그동안 행렬곱을 했으면 전력 값이 섞인다. 그 여부를 neighbors_active로 적는다.
"""

import argparse
import importlib.util
import json
import os
import sys
import threading
import time

import torch
import torch_neuronx  # noqa: F401

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))
from nkidnn.models.multicore import _chip_temps, _mm_counters  # noqa: E402

SYS = "/sys/devices/virtual/neuron_device/neuron0"


def load_probe():
    spec = importlib.util.spec_from_file_location("fp8_probe", os.path.join(os.path.dirname(__file__), "31_fp8_probe.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def die_bips():
    try:
        rows = open(f"{SYS}/stats/hardware/power/utilization_raw").read().strip().splitlines()[1:]
        return [int(r.split(",")[1]) for r in rows if r.count(",") >= 2]
    except (OSError, ValueError):
        return []


def throttle(core):
    try:
        first = open(f"{SYS}/neuron_core{core}/stats/hardware/ham_throttle/throttle").read().splitlines()[0]
        return int(first.split("mean=")[1].split("/")[0])
    except (OSError, IndexError, ValueError):
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=6.0)
    p.add_argument("--rest", type=float, default=8.0)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--reps", type=int, default=96, help="BF16 커널의 반복 수. FP8 커널은 두 배를 돈다")
    args = p.parse_args()

    probe = load_probe()
    kt, banks = 16, 8
    g = torch.Generator().manual_seed(0)
    x = torch.randn(128, 2 * kt, 512, generator=g).to(torch.bfloat16).to("neuron").contiguous()
    w = (torch.randn(128, 2 * kt, 128, generator=g) / 16).to(torch.bfloat16).to("neuron").contiguous()
    cases = {"bf16": dict(mode="bf16", reps=args.reps), "fp8": dict(mode="fp8", reps=2 * args.reps)}
    gflop = {k: 2 * 256 * kt * 128 * 512 * banks * v["reps"] / 1e9 for k, v in cases.items()}

    for name, kw in cases.items():                      # 컴파일과 적재
        t0 = time.time()
        probe.fp8_bench(x, w, kt=kt, banks=banks, **kw)
        torch.neuron.synchronize()
        print(json.dumps({"compiled": name, "seconds": round(time.time() - t0, 1)}), flush=True)

    time.sleep(args.rest)
    idle = {"die_bips": die_bips(), "temp": _chip_temps()}
    results = []
    for _ in range(args.rounds):
        for name, kw in cases.items():
            samples, stop = [], threading.Event()

            def sample():
                while not stop.is_set():
                    samples.append((time.perf_counter(), die_bips(), _chip_temps()))
                    time.sleep(0.1)

            mm0 = _mm_counters()
            torch.neuron.synchronize()
            th = threading.Thread(target=sample, daemon=True)
            t_begin = time.perf_counter()
            th.start()
            calls = 0
            first_ms = None
            while time.perf_counter() - t_begin < args.seconds:
                t1 = time.perf_counter()
                for _ in range(20):
                    probe.fp8_bench(x, w, kt=kt, banks=banks, **kw)
                torch.neuron.synchronize()
                calls += 20
                if first_ms is None:
                    first_ms = (time.perf_counter() - t1) * 1000 / 20
            t_stop = time.perf_counter()
            mm1 = _mm_counters()
            stop.set()
            th.join()
            delta = {c: mm1[c] - mm0.get(c, 0) for c in mm1}
            mine = sorted(delta, key=lambda c: -delta[c])[:2]
            die = 0 if mine[0] < 4 else 1
            steady = [s for s in samples if s[0] - t_begin > 1.5 and len(s[1]) > die]
            # 끝 1초의 호출 시간(스로틀이 자리 잡은 뒤)
            ms = (t_stop - t_begin) * 1000 / calls
            pw = sum(s[1][die] for s in steady) / max(1, len(steady)) / 100
            thr = throttle(mine[0])
            results.append({
                "case": name, "gflop": round(gflop[name], 1), "phys_cores": sorted(mine), "die": die,
                "call_ms_mean": round(ms, 4), "call_ms_first": round(first_ms, 4),
                "tflops": round(gflop[name] / ms, 1), "pct_of_bf16_peak": round(100 * gflop[name] / ms / 78.6, 1),
                "die_power_pct": round(pw, 1),
                "other_die_power_pct": round(sum(s[1][1 - die] for s in steady) / max(1, len(steady)) / 100, 1),
                "energy_pct_ms_per_gflop": round(pw * ms / gflop[name], 4),
                "throttle_of_255": thr, "max_temp": max((max(s[2]) for s in steady if s[2]), default=None),
                "neighbors_active": {c: d for c, d in delta.items() if c not in mine and d > 0},
            })
            print(json.dumps(results[-1]), flush=True)
            time.sleep(args.rest)
    with open(os.path.expanduser("~/nkidnn/out/fp8/energy.json"), "w") as f:
        json.dump({"idle": idle, "results": results}, f, indent=1)


if __name__ == "__main__":
    main()
