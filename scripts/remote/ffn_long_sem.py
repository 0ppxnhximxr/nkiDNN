"""K3-T4: 프로파일 parquet에서 엔진별로 "S[n] (엔진)>=k" 대기의 k 값을 모아, 어떤 세마포어의 기다림 값이 얼마나
커지는지(그리고 시간에 따라 어떻게 바뀌는지) 본다(칩 안 씀).

    ~/venvs/anima/bin/python ffn_long_sem.py <root> <이름>...
"""
import glob
import json
import os
import re
import sys

import pandas as pd

PAT = re.compile(r"S\[(\d+)\] \((\w+)\)>=(\d+)")


def load(pq, t):
    fs = sorted(glob.glob(f"{pq}/{t}_*.parquet")) or sorted(glob.glob(f"{pq}/{t}.parquet"))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True) if fs else None


def main():
    root = os.path.expanduser(sys.argv[1])
    for name in sys.argv[2:]:
        pq = os.path.join(root, "ne", "profiles", "global", f"{name}@latest")
        inst = load(pq, "Instruction")
        ic = inst[inst.pcore_idx == inst.pcore_idx.min()].sort_values("start_ts")
        t0 = ic.start_ts.min()
        out = {"name": name}
        for eng, g in ic.groupby(ic.engine.astype(str)):
            rows = []
            for ts, op, s in zip(g.start_ts, g.opcode.astype(str), g.operands.astype(str)):
                for sem, owner, k in PAT.findall(s):
                    rows.append((ts, op, int(sem), owner, int(k)))
            if not rows:
                continue
            df = pd.DataFrame(rows, columns=["ts", "op", "sem", "owner", "k"])
            agg = df.groupby(["sem", "owner"]).k.agg(["count", "min", "max"]).reset_index()
            out[eng] = agg.sort_values("count", ascending=False).head(12).to_dict("records")
            # Tensor 세마포어를 기다리는 명령: 시간 10등분마다 k의 최대값
            tw = df[df.owner == "Tensor"]
            if len(tw):
                span = ic.end_ts.max() - t0
                b = ((tw.ts - t0) * 10 // max(span, 1)).clip(0, 9)
                out[eng + "_tensor_k_by_decile"] = tw.groupby(b).k.max().astype(int).to_dict()
                out[eng + "_tensor_waits_ops"] = tw.op.value_counts().head(5).to_dict()
        print(json.dumps(out, default=str), flush=True)


if __name__ == "__main__":
    main()
