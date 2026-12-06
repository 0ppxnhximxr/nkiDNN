"""스로틀(activity_1 = Tensor Engine 50% 제한) 창마다 그 앞뒤의 Tensor Engine 열 발행률을 출력한다.

    ~/venvs/anima/bin/python ~/nkidnn/remote/cross_half_throttle.py <parquet 폴더>
유휴 뒤에 다시 바빠질 때 3.4 us 창 단위로 50% 제한이 걸리는지 보는 데 썼다.
"""
import glob, sys, os, numpy as np, pandas as pd
pd.set_option("display.width", 250)
d = os.path.expanduser(sys.argv[1])
def load(t):
    fs = sorted(glob.glob(f"{d}/{t}_*.parquet")) or sorted(glob.glob(f"{d}/{t}.parquet"))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
th = load("Throttle"); th = th[th.pcore_idx == 0].sort_values("timestamp")
inst = load("Instruction"); inst = inst[inst.pcore_idx == 0]
print("inst ts range", inst.start_ts.min(), inst.end_ts.max(), "throttle ts range", th.timestamp.min(), th.timestamp.max())
te = inst[(inst.engine == "Tensor") & (inst.opcode == "MATMUL")].sort_values("start_ts")
t0 = inst.start_ts.min()
s = (te.start_ts - t0).to_numpy(); e = (te.end_ts - t0).to_numpy()
# TE "matmul throughput" in 1.7 us bins: moving columns issued per ns relative to 1 col per 0.4167 ns
cols = te.free_dimension.to_numpy()
bins = np.arange(0, e.max() + 1700, 1700)
issued = np.histogram(s, bins=bins, weights=cols)[0] * 0.41667 / 1700
print("TE column-issue utilisation per 1.7us bin (first 0..): percentiles", np.percentile(issued, [10, 25, 50, 75, 90]).round(2))
for _, r in th.iterrows():
    a, b = r.timestamp, r.timestamp + r.duration
    pre = issued[(bins[:-1] >= a - 6800) & (bins[:-1] < a)]
    dur = issued[(bins[:-1] >= a) & (bins[:-1] < b)]
    print(f"{r.type:11s} k={r.k} t={a/1e3:8.1f}us dur={r.duration/1e3:5.1f}us  util before {pre.round(2).tolist()} during {dur.round(2).tolist()[:6]}")
