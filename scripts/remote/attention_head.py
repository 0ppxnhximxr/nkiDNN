"""커널 앞부분(첫 MATMUL 전)의 명령과 DMA를 시간 순으로 본다."""
import glob
import os
import sys

import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 90)
d = os.path.expanduser(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 60


def load(t):
    fs = sorted(glob.glob(f"{d}/{t}_*.parquet")) or sorted(glob.glob(f"{d}/{t}.parquet"))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)


inst = load("Instruction")
c = inst[inst.pcore_idx == 0].sort_values("start_ts")
t0 = c.start_ts.min()
first_mm = c[c.opcode == "MATMUL"].start_ts.min()
h = c[c.start_ts <= first_mm + 500].copy()
h["t_us"] = (h.start_ts - t0) / 1e3
h = h[(h.duration_ns > 300) | h.opcode.isin(["DMA_DIRECT2D", "MATMUL", "ACTIVATE", "MEMSET", "DMA_TRANSPOSE"])]
print(h[["t_us", "duration_ns", "engine", "opcode", "operands"]].head(n).to_string())
try:
    dp = load("DmaPacketAggregated")
    print(dp.columns.tolist()[:30])
except Exception as e:
    print("no dma packets", e)
