"""커널 꼬리(마지막 MATMUL 뒤)의 명령을 시간 순으로 본다."""
import glob
import os
import sys

import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 80)
d = os.path.expanduser(sys.argv[1])
fs = sorted(glob.glob(f"{d}/Instruction_*.parquet")) or sorted(glob.glob(f"{d}/Instruction.parquet"))
inst = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
c = inst[inst.pcore_idx == 0].sort_values("start_ts")
t1 = c.end_ts.max()
last_mm = c[c.opcode == "MATMUL"].start_ts.max()
t = c[c.start_ts >= last_mm - 3000].copy()
t["t_us"] = (t.start_ts - last_mm) / 1e3
t = t[~t.opcode.isin(["LDWEIGHTS", "MATMUL"]) | (t.start_ts >= last_mm - 200)]
print(f"tail after last MATMUL start: {(t1 - last_mm) / 1e3:.2f} us")
print(t[["t_us", "duration_ns", "engine", "opcode", "operands"]].head(int(sys.argv[2]) if len(sys.argv) > 2 else 60).to_string())
