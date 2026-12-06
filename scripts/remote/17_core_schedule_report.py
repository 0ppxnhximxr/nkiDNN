"""17_core_schedule.sh의 기록을 구간별로 요약한다. 인스턴스에서 실행한다(파이썬만 있으면 된다).

    python3 ~/nkidnn/remote/17_core_schedule_report.py [구간 길이(초)]
"""

import glob
import json
import os
import statistics
import sys

OUT = os.path.expanduser("~/nkidnn/out/sched")
W = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    cores = {}
    for path in sorted(glob.glob(os.path.join(OUT, "core*.jsonl"))):
        rows = load(path)
        name = os.path.basename(path)[:-6]
        print(name, "ready at", [r["ready"] for r in rows if "ready" in r])
        cores[name] = [r for r in rows if "ms" in r]
    power = load(os.path.join(OUT, "power.jsonl"))
    n_win = int(max(r["t"] for r in power) // W) + 1

    for k in range(n_win):
        a, b = k * W, (k + 1) * W
        print(f"\n[{a:.0f}-{b:.0f}s]")
        for name, rows in cores.items():
            # 구간 첫 2초는 경계라서 뺀다
            ms = [r["ms"] for r in rows if a + 2 <= r["t"] < b]
            if ms:
                early = [r["ms"] for r in rows if a + 2 <= r["t"] < a + 6]
                late = [r["ms"] for r in rows if b - 4 <= r["t"] < b]
                print(f"  {name}: n={len(ms)} median={statistics.median(ms):.1f} min={min(ms):.1f} max={max(ms):.1f}"
                      f"  first4s={statistics.median(early) if early else 0:.1f} last4s={statistics.median(late) if late else 0:.1f}")
        seg = [r for r in power if a + 2 <= r["t"] < b]
        if len(seg) < 2:
            continue
        dt = seg[-1]["t"] - seg[0]["t"]
        n = len(seg[0]["mm_active"])
        mm = [(seg[-1]["mm_active"][c] - seg[0]["mm_active"][c]) / dt for c in range(n)]
        idle = [(seg[-1]["idle"][c] - seg[0]["idle"][c]) / dt for c in range(n)]
        frac = [mm[c] / (mm[c] + idle[c]) if mm[c] + idle[c] > 0 else 0.0 for c in range(n)]
        print("  mm_active share per physical core:", " ".join(f"{v:.2f}" for v in frac))
        thr = [[r["throttle"][c] for r in seg if isinstance(r["throttle"][c], list)] for c in range(n)]
        print("  throttle mean/min per physical core:",
              " ".join(f"{statistics.mean(v[1] for v in t):.0f}/{min(v[3] for v in t)}" if t else "-" for t in thr))
        bips = list(zip(*[r["die_bips"] for r in seg if r["die_bips"]]))
        print("  die util_bips median:", [int(statistics.median(d)) for d in bips], "max:", [max(d) for d in bips])
        print("  power line (last):", seg[-1]["power"])


if __name__ == "__main__":
    main()
