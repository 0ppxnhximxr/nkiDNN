"""neuron-explorer로 적재한 프로파일(parquet)에서 엔진별·명령별 시간을 요약한다. 인스턴스에서 실행한다.

    neuron-explorer view -n kernel.neff -s profile.ntff --data-path ~/nkidnn/prof_attn --display-name <이름> --ingest-only
    ~/venvs/anima/bin/python ~/nkidnn/remote/attention_prof.py ~/nkidnn/prof_attn/profiles/global/<이름>@latest

물리 코어 0만 본다(두 코어는 같은 일을 나눠 한다). 명령 시간의 합은 겹침 때문에
벽시계 시간보다 클 수 있으므로 엔진 활성 시간은 ActiveTime 표에서 따로 읽는다.
"""

import glob
import os
import sys

import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 60)


def load(d, table):
    files = sorted(glob.glob(f"{d}/{table}_*.parquet")) or sorted(glob.glob(f"{d}/{table}.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def main():
    d = os.path.expanduser(sys.argv[1])
    core = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    inst = load(d, "Instruction")
    inst = inst[inst.pcore_idx == core]
    t0, t1 = inst.start_ts.min(), inst.end_ts.max()
    span = t1 - t0
    print(f"core {core}: span {span / 1e3:.1f} us, instructions {len(inst)}")

    act = load(d, "ActiveTime")
    act = act[act.pcore_idx == core]
    print("\n[engine active time, us]")
    print((act.groupby("engine").duration_ns.sum() / 1e3).round(1).to_string())

    cols = ["engine", "opcode"]
    g = inst.groupby(cols).agg(cnt=("duration_ns", "size"), tot_us=("duration_ns", lambda x: x.sum() / 1e3),
                               mean_ns=("duration_ns", "mean"), wait_us=("evt_wait_time_ns", lambda x: x.sum() / 1e3))
    print("\n[engine/opcode]")
    print(g.sort_values("tot_us", ascending=False).round(1).head(40).to_string())

    # 명령 크기별 평균 시간: 엔진의 고정 비용과 원소당 비용을 가늠한다.
    keys = ["engine", "opcode", "partition_dimension", "free_dimension", "src1_memory", "src1_dtype", "dst_memory", "dst_dtype"]
    keys = [k for k in keys if k in inst.columns]
    h = inst[inst.engine.isin(["Tensor", "Scalar", "Vector", "GpSimd", "Pool"])]
    g2 = h.groupby(keys, dropna=False).agg(cnt=("duration_ns", "size"), mean_ns=("duration_ns", "mean"),
                                           p50_ns=("duration_ns", "median"), tot_us=("duration_ns", lambda x: x.sum() / 1e3))
    print("\n[by shape]")
    print(g2.sort_values("tot_us", ascending=False).round(1).head(40).to_string())

    # 같은 엔진의 같은 종류·크기 명령 사이 간격(사이에 다른 명령이 끼어도 된다): 처리량을 보여 준다.
    print("\n[issue interval between successive same-opcode same-size instructions on an engine, ns]")
    rows = []
    for (eng, op, fd), g in inst.groupby(["engine", "opcode", "free_dimension"]):
        if op in ("EVENT_SEMAPHORE", "DRAIN", "NOTIFY", "WRITE") or len(g) < 3:
            continue
        gap = g.start_ts.sort_values().diff().dropna()
        rows.append((eng, op, fd, len(g), gap.median(), gap.quantile(0.1), gap.mean(), g.duration_ns.median()))
    print(pd.DataFrame(rows, columns=["engine", "opcode", "free", "n", "gap_p50", "gap_p10", "gap_mean", "dur_p50"]).round(1).to_string())

    if "scalar_activation_fn" in inst.columns:
        s = inst[inst.engine == "Scalar"]
        print("\n[scalar activation fn]")
        print(s.groupby(["opcode", "scalar_activation_fn"], dropna=False).agg(
            cnt=("duration_ns", "size"), mean_ns=("duration_ns", "mean")).round(1).to_string())
    if "performance_mode" in inst.columns:
        v = inst[inst.engine.isin(["Vector", "Tensor"])]
        print("\n[performance mode]")
        print(v.groupby(["engine", "opcode", "performance_mode"], dropna=False).agg(
            cnt=("duration_ns", "size"), mean_ns=("duration_ns", "mean")).round(1).head(30).to_string())


if __name__ == "__main__":
    main()
