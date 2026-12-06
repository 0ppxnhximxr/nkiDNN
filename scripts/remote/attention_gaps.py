"""엔진별 유휴 구간(앞 명령 끝과 다음 명령 시작 사이)을 모아 무엇을 기다렸는지 본다.

    ~/venvs/anima/bin/python ~/nkidnn/remote/attention_gaps.py <parquet 폴더> [엔진] [최소 ns]
"""
import glob
import os
import sys

import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 110)
d = os.path.expanduser(sys.argv[1])
eng = sys.argv[2] if len(sys.argv) > 2 else "Tensor"
min_gap = int(sys.argv[3]) if len(sys.argv) > 3 else 150


def load(t):
    fs = sorted(glob.glob(f"{d}/{t}_*.parquet")) or sorted(glob.glob(f"{d}/{t}.parquet"))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)


inst = load("Instruction")
inst = inst[(inst.pcore_idx == 0) & (inst.engine == eng)].sort_values("start_ts").reset_index(drop=True)
end = inst.end_ts.cummax().shift(1)
inst["idle_before"] = inst.start_ts - end
big = inst[inst.idle_before > min_gap]
print(f"{eng}: idle gaps > {min_gap} ns: {len(big)}, total {big.idle_before.sum() / 1e3:.1f} us "
      f"(all idle {inst.idle_before.clip(lower=0).sum() / 1e3:.1f} us)")
print(big.groupby("opcode").idle_before.agg(["count", "sum", "median"]).to_string())
sem = big.operands.str.extract(r"(S\[\d+\] \([^)]*\))")[0]
print(big.groupby([big.opcode, sem]).idle_before.agg(["count", "sum", "median"]).sort_values("sum", ascending=False).head(15).to_string())
print(big[["start_ts", "idle_before", "opcode", "free_dimension", "operands"]].head(int(sys.argv[4]) if len(sys.argv) > 4 else 12).to_string())
