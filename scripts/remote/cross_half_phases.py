"""TE 행렬곱 시간선을 구간별로 나눈다: 첫 행렬곱까지, 이상적 시간, 실제, 틈. 인자: <parquet 폴더>"""
import glob, sys, os, numpy as np, pandas as pd
d = os.path.expanduser(sys.argv[1])
def load(t):
    fs = sorted(glob.glob(f"{d}/{t}_*.parquet")) or sorted(glob.glob(f"{d}/{t}.parquet"))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
inst = load("Instruction"); inst = inst[inst.pcore_idx == 0].copy()
t0 = inst.start_ts.min(); inst["s"] = (inst.start_ts - t0) / 1e3; inst["e"] = (inst.end_ts - t0) / 1e3
te = inst[(inst.engine == "Tensor") & (inst.opcode == "MATMUL")].sort_values("s").reset_index(drop=True)
end = inst.e.max()
print(f"span {end:.1f} us; first matmul at {te.s.iloc[0]:.1f} us; last matmul ends {te.e.max():.1f} us")
# 이상적 시간: 열 수 / 2.4 GHz (fp32는 4배, 원 제로 2배 무시)
te["ideal_ns"] = te.free_dimension * 0.41667 * np.where(te.src1_dtype.astype(str) == "fp32", 4, 1)
w = 50.0
bins = np.arange(0, end + w, w)
te["bin"] = np.digitize(te.s, bins) - 1
g = te.groupby("bin").agg(n=("s", "size"), ideal_us=("ideal_ns", lambda x: x.sum() / 1e3))
g["start"] = bins[g.index]
g["eff"] = g.ideal_us / w
print(g[["start", "n", "ideal_us", "eff"]].round(2).to_string(index=False))
th = load("Throttle"); th = th[(th.pcore_idx == 0) & (th.type == "activity_1")]
print("activity_1 windows:", len(th), "total", round(th.duration.sum() / 1e3, 1), "us")
