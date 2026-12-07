"""ffn_glu_fm 프로파일(parquet)에서 Tensor Engine이 어디서 노는지 나눠 본다. 인스턴스에서 실행한다(칩 안 씀).

    bash ~/nkidnn/remote/run.sh ~/nkidnn/k3-glu/remote/act_table_probe.py analyze <폴더>   # 먼저 적재(<폴더>/prof)
    ~/venvs/anima/bin/python ~/nkidnn/k3-glu/remote/ffn_glu_prof.py <폴더> [물리 코어]

출력: 커널 길이(첫 명령 시작 ~ 마지막 명령 끝), Tensor Engine의 첫 행렬곱 전 시간, 마지막 행렬곱 뒤 시간, 그 사이의
유휴 합(200 ns 넘는 틈)과 큰 틈 목록(앞뒤 명령의 NKI 소스 줄), 행렬곱 명령 수와 중앙 간격, 엔진별 명령 시간 합,
ACT_TABLE_LOAD 수와 표, Throttle 표.
"""

import glob
import os
import sys

import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 80)


def load(d, t):
    fs = sorted(glob.glob(f"{d}/{t}_*.parquet")) or sorted(glob.glob(f"{d}/{t}.parquet"))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True) if fs else None


def main():
    root = os.path.expanduser(sys.argv[1])
    core = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    pq = sorted(glob.glob(f"{root}/prof/profiles/global/*@latest"))[0]
    inst = load(pq, "Instruction")
    inst = inst[inst.pcore_idx == core].sort_values("start_ts").reset_index(drop=True)
    t0, t1 = inst.start_ts.min(), inst.end_ts.max()
    span = t1 - t0
    print(f"core {core}: span {span / 1e3:.1f} us, instructions {len(inst)}")
    te = inst[inst.engine == "Tensor"].reset_index(drop=True)
    mm = te[te.opcode.astype(str).str.startswith("MATMUL")]
    print(f"Tensor: {len(te)} instr, matmul {len(mm)}; first matmul at {(mm.start_ts.min() - t0) / 1e3:.1f} us, "
          f"last matmul end {(t1 - mm.end_ts.max()) / 1e3:.1f} us before kernel end")
    gaps = mm.start_ts.diff().dropna()
    print(f"matmul start gap: median {gaps.median():.1f} ns, p90 {gaps.quantile(0.9):.1f} ns, "
          f"sum of gaps > 400 ns: {gaps[gaps > 400].sum() / 1e3:.1f} us over {int((gaps > 400).sum())} gaps")
    end = te.end_ts.cummax().shift(1)
    idle = (te.start_ts - end).fillna(0)
    te = te.assign(idle=idle, prev_loc=te.nki_source_location.shift(1))
    big = te[te.idle > 200]
    print(f"Tensor idle (>200 ns) inside: {big.idle.sum() / 1e3:.1f} us in {len(big)} gaps")
    loc = big.nki_source_location.fillna("?").astype(str).str[-40:]
    by = big.assign(loc=loc).groupby("loc").idle.agg(["count", "sum"]).sort_values("sum", ascending=False)
    print("idle by next instruction source line (top 12):")
    print((by.assign(sum_us=by["sum"] / 1e3).drop(columns="sum")).head(12).to_string())
    print("largest gaps:")
    cols = ["start_ts", "idle", "opcode", "nki_source_location", "prev_loc"]
    print(big.sort_values("idle", ascending=False).head(12)[cols].assign(
        start_ts=lambda x: ((x.start_ts - t0) / 1e3).round(1)).to_string())
    print("engine busy (sum of instruction durations, us):")
    for e, g in inst.groupby(inst.engine.astype(str)):
        print(f"   {e:8s} n={len(g):6d} busy {g.duration_ns.sum() / 1e3:9.1f}")
    ld = inst[inst.opcode.astype(str).str.contains("TABLE")]
    print(f"ACT_TABLE_LOAD: {len(ld)} {ld.activation_table.astype(str).value_counts().to_dict() if len(ld) else ''}")
    th = load(pq, "Throttle")
    if th is None:
        print("Throttle table: absent")
    else:
        th = th[th.pcore_idx == core] if "pcore_idx" in th.columns else th
        print("Throttle:", th.groupby("type").duration.sum().to_dict() if "type" in th.columns else len(th))


if __name__ == "__main__":
    main()
