"""TE 유휴 구간 앞뒤로 다른 엔진이 무엇을 하고 있었는지 본다. 인자: <parquet 폴더> [최소 ns] [시작 us] [끝 us]"""
import glob, sys, os, numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
d = os.path.expanduser(sys.argv[1]); mn = int(sys.argv[2]) if len(sys.argv) > 2 else 400
lo = float(sys.argv[3]) if len(sys.argv) > 3 else 0; hi = float(sys.argv[4]) if len(sys.argv) > 4 else 1e9
def load(t):
    fs = sorted(glob.glob(f"{d}/{t}_*.parquet")) or sorted(glob.glob(f"{d}/{t}.parquet"))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
inst = load("Instruction"); inst = inst[inst.pcore_idx == 0].copy()
t0 = inst.start_ts.min()
inst["s"] = (inst.start_ts - t0) / 1e3; inst["e"] = (inst.end_ts - t0) / 1e3
inst["line"] = inst.nki_source_location.astype(str).str.extract(r"cross_half\.py:(\d+)")[0]
te = inst[(inst.engine == "Tensor") & inst.opcode.isin(["MATMUL"])].sort_values("s").reset_index(drop=True)
prev_end = te.e.cummax().shift(1)
te["gap_ns"] = (te.s - prev_end) * 1e3
g = te[(te.gap_ns > mn) & (te.s >= lo) & (te.s <= hi)]
print(f"TE gaps > {mn} ns: {len(g)}, total {g.gap_ns.sum()/1e3:.1f} us; all gaps>0 {te.gap_ns.clip(lower=0).sum()/1e3:.1f} us")
print(g.groupby(["line", "free_dimension"]).gap_ns.agg(["count", "sum", "median"]).sort_values("sum", ascending=False).head(15).to_string())
for _, r in g.head(int(sys.argv[5]) if len(sys.argv) > 5 else 6).iterrows():
    print(f"\n--- gap {r.gap_ns:.0f} ns before TE line {r.line} free {r.free_dimension} at {r.s:.2f} us")
    w = inst[(inst.s < r.s) & (inst.e > r.s - r.gap_ns / 1e3) & inst.engine.isin(["Scalar", "Vector", "GpSimd", "Sync"])]
    w = w[~w.opcode.isin(["EVENT_SEMAPHORE"])]
    print(w[["s", "e", "engine", "opcode", "free_dimension", "line", "scalar_activation_fn"]].sort_values("s").tail(10).to_string(index=False))
