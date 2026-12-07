"""block_tail 프로파일(parquet) 분석. TE 명령 시간과 TE가 빈 시간을 단계(소스 위치를 감싼 함수)별로 나눈다.

    bash ~/nkidnn/remote/block_tail_ingest.sh <art 폴더> <이름>     # parquet 적재 + 이 분석
    ~/venvs/anima/bin/python ~/nkidnn/remote/block_tail_prof.py ~/nkidnn/prof_bt/profiles/global/<이름>@latest [코어] [큰 빈칸 수]

빈 시간 = TE 명령 시작 - 그 앞 TE 명령들의 끝(최대값). 그 빈 시간은 뒤 명령(TE가 기다린 일)의 단계에 넣는다.
"""
import glob
import os
import re
import sys

import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 60)

SRC = os.path.expanduser("~/nkidnn/src/nkidnn/kernels")


def load(d, t):
    fs = sorted(glob.glob(f"{d}/{t}_*.parquet")) or sorted(glob.glob(f"{d}/{t}.parquet"))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)


SRCS = {os.path.basename(p): open(p, encoding="utf-8").read().splitlines() for p in glob.glob(f"{SRC}/*.py")}
_cache = {}


def enclosing(f, line):
    key = (f, line)
    if key in _cache:
        return _cache[key]
    lines = SRCS.get(f)
    lab = f"{f}:{line}"
    if lines:
        for i in range(min(line, len(lines)) - 1, -1, -1):
            m = re.match(r"\s*def (\w+)", lines[i])
            if m:
                lab = f"{f[:-3]}.{m.group(1)}"
                break
    _cache[key] = lab
    return lab


def main():
    d = os.path.expanduser(sys.argv[1])
    core = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    ntop = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    inst = load(d, "Instruction")
    inst = inst[inst.pcore_idx == core].copy()
    t0 = inst.start_ts.min()
    t1 = inst.end_ts.max()
    inst["s"] = (inst.start_ts - t0) / 1e3
    inst["e"] = (inst.end_ts - t0) / 1e3
    loc = inst.nki_source_location.astype(str).str.extract(r"(\w+\.py):(\d+)")
    inst["label"] = [enclosing(f, int(n)) if isinstance(f, str) else "-" for f, n in zip(loc[0], loc[1])]
    print(f"core {core}: span {(t1 - t0) / 1e3:.1f} us, instructions {len(inst)}")
    act = load(d, "ActiveTime")
    act = act[act.pcore_idx == core]
    print("[engine active us] " + ", ".join(f"{k} {v / 1e3:.0f}" for k, v in act.groupby("engine").duration_ns.sum().items()))

    te = inst[(inst.engine == "Tensor") & (inst.opcode == "MATMUL")].sort_values("s").reset_index(drop=True)
    prev = te.e.cummax().shift(1)
    te["gap"] = (te.s - prev).clip(lower=0).fillna(te.s.iloc[0])
    first, last = te.s.iloc[0], te.e.max()
    print(f"TE matmuls {len(te)}: first start {first:.1f} us, last end {last:.1f} us, tail {(t1 - t0) / 1e3 - last:.1f} us; "
          f"busy {te.duration_ns.sum() / 1e3:.1f} us, gaps {te.gap.sum():.1f} us")
    g = te.groupby("label").agg(n=("s", "size"), busy_us=("duration_ns", lambda x: x.sum() / 1e3),
                                mean_ns=("duration_ns", "mean"), free=("free_dimension", "median"),
                                gap_us=("gap", "sum"), gap_n=("gap", lambda x: int((x > 0.3).sum())))
    print(g.sort_values("busy_us", ascending=False).round(2).to_string())

    # 시간 구간별 빈 시간(앞·중간·끝이 어디서 새는지)
    edges = [0, 25, 50, 100, 200] + list(range(400, int(last) + 400, 400))
    te["bin"] = pd.cut(te.s, edges)
    b = te.groupby("bin", observed=True).agg(gap_us=("gap", "sum"), busy_us=("duration_ns", lambda x: x.sum() / 1e3))
    print("[gap by time bin, us] " + " ".join(f"{iv.left:.0f}-{iv.right:.0f}:{r.gap_us:.1f}" for iv, r in b.iterrows()))

    big = te[te.gap > 0.3].sort_values("gap", ascending=False).head(ntop)
    for _, r in big.iterrows():
        w = inst[(inst.s < r.s) & (inst.e > r.s - r.gap) & inst.engine.isin(["Scalar", "Vector", "GpSimd", "Sync"])]
        w = w[~w.opcode.isin(["EVENT_SEMAPHORE"])]
        busy = ", ".join(f"{e}:{n}" for e, n in w.groupby("engine").label.agg(lambda x: x.value_counts().index[0]).items())
        print(f"  gap {r.gap:6.2f} us at {r.s:8.1f} before {r.label} (free {r.free_dimension}); others: {busy}")

    # 다른 엔진: 명령 시간 합과 명령당 대기
    oth = inst[inst.engine.isin(["Scalar", "Vector", "GpSimd"])]
    h = oth.groupby(["engine", "label"]).agg(n=("s", "size"), busy_us=("duration_ns", lambda x: x.sum() / 1e3),
                                             wait_us=("evt_wait_time_ns", lambda x: x.sum() / 1e3))
    print(h.sort_values("busy_us", ascending=False).round(1).head(30).to_string())


if __name__ == "__main__":
    main()
