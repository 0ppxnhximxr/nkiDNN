"""고치기 전·뒤 NEFF의 디바이스 시간을 같은 세션에서 번갈아 잰다(K1 트랙의 시간 대조). 인스턴스에서 --perf 잠금 안에서 부른다.

    bash ~/nkidnn/remote/corerun.sh --perf 0 bash ~/nkidnn/remote/run.sh ~/nkidnn/k1-common/remote/k1_time.py \
        --dir ~/nkidnn/out/k1-common/bytecmp --tags base,t3 --rounds 5 --out ~/nkidnn/out/k1-common/time.jsonl

NEFF는 k1_bytecmp.py가 남긴 <dir>/<태그>/<구성>/kernel.neff다(구성 목록은 두 태그에 모두 있는 것). 구성마다 NEFF들을 올리고
라운드마다 태그 순서대로 nrtpy device 모드로 잰다(입력은 kbench.random_inputs, seed 0, 모든 태그가 같다). 라운드별
최소값의 중앙값과 전체 최소값, 첫 태그 대비 비율, 재기 전후의 물리 코어 스로틀 값을 남긴다.
"""

import argparse
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _throttle(cores=(4, 5)):
    vals = {}
    for c in cores:
        p = f"/sys/devices/virtual/neuron_device/neuron0/neuron_core{c}/stats/hardware/ham_throttle/throttle"
        try:
            with open(p) as f:
                vals[c] = f.read().strip()
        except OSError:
            vals[c] = None
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--tags", required=True)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--filter")
    ap.add_argument("--out")
    a = ap.parse_args()
    from kbench import random_inputs
    from nrtpy import NrtpyModel
    tags = a.tags.split(",")
    cases = None
    for t in tags:
        d = os.path.join(a.dir, t)
        have = {n for n in os.listdir(d) if os.path.exists(os.path.join(d, n, "kernel.neff"))}
        cases = have if cases is None else cases & have
    cases = sorted(c for c in cases if not a.filter or a.filter in c)
    for c in cases:
        models = {t: NrtpyModel.load_from_neff(os.path.join(a.dir, t, c, "kernel.neff")) for t in tags}
        # 태그마다 입력을 만든다(seed 같음. 입력 목록이 같으면 값도 같고, 입력이 더 있는 NEFF(예: key_mask)도 잴 수 있다)
        inputs = {t: random_inputs(models[t], seed=0) for t in tags}
        th0 = _throttle()
        mins = {t: [] for t in tags}
        means = {t: [] for t in tags}
        t0 = time.time()
        for _ in range(a.rounds):
            for t in tags:
                st = models[t].benchmark(inputs=inputs[t], warmup_iter=a.warmup, benchmark_iter=a.iters, mode="device")
                mins[t].append(st.min_ms)
                means[t].append(st.mean_ms)
        rec = {"case": c, "tags": tags, "rounds": a.rounds, "iters": a.iters, "throttle_before": th0,
               "throttle_after": _throttle(), "sec": round(time.time() - t0, 1)}
        base = statistics.median(mins[tags[0]])
        for t in tags:
            med = statistics.median(mins[t])
            rec[t] = {"min_ms": round(min(mins[t]), 4), "median_of_min_ms": round(med, 4),
                      "median_of_mean_ms": round(statistics.median(means[t]), 4),
                      "ratio_to_first": round(med / base, 4)}
        line = "  ".join(f"{t} {rec[t]['median_of_min_ms']:.4f} ms ({rec[t]['ratio_to_first']:.4f})" for t in tags)
        print(f"{c}: {line}  throttle {th0} -> {rec['throttle_after']}", flush=True)
        if a.out:
            with open(a.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        del models
    return 0


if __name__ == "__main__":
    sys.exit(main())
