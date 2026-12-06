"""커널 시작과 끝에서 엔진이 일을 시작·마치는 시각을 본다(적재 지연, 꼬리)."""
import glob
import os
import sys

import pandas as pd

d = os.path.expanduser(sys.argv[1])
fs = sorted(glob.glob(f"{d}/Instruction_*.parquet")) or sorted(glob.glob(f"{d}/Instruction.parquet"))
inst = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
for core in sorted(inst.pcore_idx.unique()):
    c = inst[inst.pcore_idx == core]
    t0, t1 = c.start_ts.min(), c.end_ts.max()
    print(f"core {core}: span {(t1 - t0) / 1e3:.1f} us")
    for op in ["MATMUL", "ACTIVATE"]:
        o = c[c.opcode == op]
        if len(o):
            print(f"  {op}: first start +{(o.start_ts.min() - t0) / 1e3:.2f} us, last end -{(t1 - o.end_ts.max()) / 1e3:.2f} us")
