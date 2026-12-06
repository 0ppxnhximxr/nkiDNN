"""129열 MM2 행렬곱이 처음 나오는 곳 앞뒤로 Tensor/Scalar/Vector 명령 시간선을 출력한다.

    ~/venvs/anima/bin/python ~/nkidnn/remote/cross_half_window2.py <parquet 폴더> <시작 비율> <줄 수>
"""
import glob, sys, os, pandas as pd
pd.set_option("display.width", 250)
d = os.path.expanduser(sys.argv[1])
frac = float(sys.argv[2]); n = int(sys.argv[3])
fs = sorted(glob.glob(f"{d}/Instruction*.parquet"))
inst = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
inst = inst[inst.pcore_idx == 0]
t0, t1 = inst.start_ts.min(), inst.end_ts.max()
te = inst[inst.engine == "Tensor"].sort_values("start_ts")
start = te[(te.start_ts > t0 + (t1 - t0) * frac) & (te.free_dimension == 129)].start_ts.min() - 3000
w = inst[(inst.start_ts >= start) & inst.engine.isin(["Tensor", "Scalar", "Vector"])].sort_values("start_ts").head(n).copy()
w["t_us"] = ((w.start_ts - t0) / 1e3).round(3)
w["end_us"] = ((w.end_ts - t0) / 1e3).round(3)
print(w[["t_us", "end_us", "engine", "opcode", "free_dimension", "evt_wait_time_ns", "scalar_activation_fn"]].to_string(index=False))
