"""attention2_ubench.py 프로파일(parquet)에서 case별 명령 간격과 지속 시간을 뽑는다. 인스턴스에서 실행한다.

    ~/venvs/anima/bin/python ~/nkidnn/remote/attention2_uprof.py <parquet 폴더> <cases.json> <엔진> [opcode 접두어,...]

엔진의 명령을 시작 시각 순으로 늘어놓고 NKI 소스 줄별로 묶는다(줄 하나에 case가 여럿이면 순서대로 명령 수만큼
자른다). case마다 명령 수, 시작 간격 중앙값, (마지막 시작 - 첫 시작)/(n-1), 지속 시간 중앙값을 출력한다.
"""

import glob
import json
import os
import sys

import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 60)


def load(d, table):
    files = sorted(glob.glob(f"{d}/{table}_*.parquet")) or sorted(glob.glob(f"{d}/{table}.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def main():
    d = os.path.expanduser(sys.argv[1])
    cases = json.load(open(os.path.expanduser(sys.argv[2])))
    eng = sys.argv[3]
    ops = sys.argv[4].split(",") if len(sys.argv) > 4 and sys.argv[4] else None
    inst = load(d, "Instruction")
    inst = inst[(inst.pcore_idx == 0) & (inst.engine == eng)].sort_values("start_ts").reset_index(drop=True)
    if ops:
        inst = inst[inst.opcode.astype(str).str.startswith(tuple(ops))].reset_index(drop=True)
    loc = inst.nki_source_location.fillna("?").astype(str)
    order = list(dict.fromkeys(loc))
    print(f"{eng}: {len(inst)} instructions; opcodes {inst.opcode.value_counts().to_dict()}")
    print("[by source line, in order of first appearance: n, start-gap p50, duration p50]")
    for lo in order:
        g = inst[loc == lo]
        gap = g.start_ts.diff().dropna()
        print(f"  {lo[-34:]:>34s} n={len(g):4d} gap={gap.median() if len(gap) else float('nan'):8.1f} "
              f"dur={g.duration_ns.median():8.1f} ops={sorted(set(g.opcode.astype(str)))} "
              f"free={sorted(set(g.free_dimension.dropna().astype(int)))[:6]}")
    # case 나누기: 명령 수가 8 이상인 줄만 case 줄로 본다
    seq = inst[loc.map(lambda s: (loc == s).sum() >= 8)].reset_index(drop=True)
    rows = []
    i = 0
    for name, n in cases:
        g = seq.iloc[i:i + n]
        i += n
        if len(g) < 2:
            rows.append((name, len(g), None, None, None, None))
            continue
        st = g.start_ts.values
        gap = pd.Series(st).diff().dropna()
        rows.append((name, len(g), float(gap.median()), float((st[-1] - st[0]) / (len(g) - 1)),
                     float(g.duration_ns.median()), ",".join(sorted(set(g.opcode.astype(str))))))
    print(f"[cases] consumed {i} of {len(seq)} case instructions")
    print(pd.DataFrame(rows, columns=["case", "n", "gap_p50_ns", "gap_mean_ns", "dur_p50_ns", "opcodes"]).round(1).to_string())


if __name__ == "__main__":
    main()
