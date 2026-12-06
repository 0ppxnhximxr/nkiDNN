"""이미 컴파일된 gemm 변형들의 디바이스 시간을 번갈아 재서 비교한다.

    NEURON_RT_VISIBLE_CORES=2 NEURON_LOGICAL_NC_CONFIG=2 bash ~/nkidnn/remote/run.sh \
        ~/nkidnn/remote/gemm_cmp.py --gflop 34.36 g7a g7b --rounds 5 --iters 30

칩의 다른 작업이 발열과 스로틀을 바꾸므로, 변형을 한 번씩 연달아 재지 않고 라운드마다
돌아가며 잰다. 변형마다 라운드별 최소값의 최소·중앙값과 평균값의 중앙값을 낸다.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="+")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--gflop", type=float, default=0.0)
    args = p.parse_args()
    lnc = os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2")
    res = {t: {"min": [], "mean": []} for t in args.tags}
    for _ in range(args.rounds):
        for t in args.tags:
            neff = os.path.expanduser(f"~/nkidnn/out/art/{t}/kernel.neff")
            b = subprocess.run([sys.executable, os.path.join(HERE, "kbench.py"), neff, "--cores", lnc,
                                "--iters", str(args.iters)], capture_output=True, text=True)
            try:
                r = json.loads(b.stdout[b.stdout.find("{"):])
                res[t]["min"].append(r["device_ms_min"])
                res[t]["mean"].append(r["device_ms_mean"])
            except Exception:
                print(t, "ERR", (b.stdout + b.stderr)[-400:], flush=True)
    out = []
    for t in args.tags:
        mins, means = res[t]["min"], res[t]["mean"]
        if not mins:
            continue
        row = {"tag": t, "min_ms": min(mins), "median_min_ms": statistics.median(mins),
               "median_mean_ms": statistics.median(means), "rounds": len(mins)}
        if args.gflop > 0:
            row["pct_peak_at_min"] = round(100 * args.gflop / min(mins) / (78.6 * int(lnc)), 1)
            row["pct_peak_at_median_min"] = round(100 * args.gflop / statistics.median(mins) / (78.6 * int(lnc)), 1)
        out.append(row)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
