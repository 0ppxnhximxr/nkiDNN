"""ScalarE 활성 함수 표 다시 싣기(ACT_TABLE_LOAD)가 어떤 함수 바뀜에서 생기는지 센다.

    ~/venvs/anima/bin/python ~/nkidnn/remote/cross_half_act_tables.py <parquet 폴더>
"""
import glob, sys, os, pandas as pd
d = os.path.expanduser(sys.argv[1])
fs = sorted(glob.glob(f"{d}/Instruction*.parquet"))
inst = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
inst = inst[(inst.pcore_idx == 0) & (inst.engine == "Scalar")].sort_values("start_ts").reset_index(drop=True)
inst = inst[inst.opcode.isin(["ACTIVATE", "ACT_TABLE_LOAD"])].reset_index(drop=True)
print(inst[["opcode", "scalar_activation_fn", "activation_table"]].drop_duplicates().to_string())
prev = None
from collections import Counter
c = Counter()
for i, r in inst.iterrows():
    if r.opcode == "ACT_TABLE_LOAD":
        nxt = inst.iloc[i + 1].scalar_activation_fn if i + 1 < len(inst) else None
        c[(prev, nxt)] += 1
    else:
        prev = r.scalar_activation_fn
print(c.most_common(20))
