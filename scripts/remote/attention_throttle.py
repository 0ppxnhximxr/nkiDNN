"""스로틀 구간(activity_1)이 시작되기 직전에 Tensor Engine이 무엇을 하고 있었는지 본다."""
import glob
import os
import sys

import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 70)
d = os.path.expanduser(sys.argv[1])


def load(t):
    fs = sorted(glob.glob(f"{d}/{t}_*.parquet")) or sorted(glob.glob(f"{d}/{t}.parquet"))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)


th = load("Throttle")
th = th[(th.pcore_idx == 0)].sort_values("timestamp")
inst = load("Instruction")
inst = inst[(inst.pcore_idx == 0)].sort_values("start_ts")
t0 = inst.start_ts.min()
print(th.assign(t_us=(th.timestamp - t0) / 1e3)[["t_us", "duration", "type", "k", "n"]].to_string())
te = inst[inst.engine == "Tensor"].copy()
te["idle_before"] = te.start_ts - te.end_ts.cummax().shift(1)
for ts in th[th.type == "activity_1"].timestamp.head(4):
    w = te[(te.start_ts > ts - 8000) & (te.start_ts < ts + 1000)]
    big = w[w.idle_before > 100]
    print(f"--- activity_1 at {(ts - t0) / 1e3:.1f} us; TE gaps >100ns in previous 8us: {len(big)}, sum {big.idle_before.sum():.0f} ns")
    print(big[["start_ts", "idle_before", "opcode", "free_dimension", "operands"]].assign(
        start_ts=lambda x: (x.start_ts - t0) / 1e3).tail(6).to_string())
