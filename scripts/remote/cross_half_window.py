"""한 엔진의 명령 시간선 일부를 출력한다(cross_half 프로파일 분석용).

    ~/venvs/anima/bin/python ~/nkidnn/remote/cross_half_window.py <parquet 폴더> [엔진들, 쉼표] [시작 비율] [줄 수]
"""
import glob, sys, os, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
d = os.path.expanduser(sys.argv[1])
eng = sys.argv[2] if len(sys.argv) > 2 else "Tensor"
t_from = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5   # 시작 위치(전체 구간 비율)
n = int(sys.argv[4]) if len(sys.argv) > 4 else 80
fs = sorted(glob.glob(f"{d}/Instruction*.parquet"))
inst = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
inst = inst[inst.pcore_idx == 0]
t0, t1 = inst.start_ts.min(), inst.end_ts.max()
sel = inst[(inst.engine.isin(eng.split(","))) & (inst.start_ts >= t0 + (t1 - t0) * t_from)].sort_values("start_ts").head(n).copy()
sel["t_us"] = ((sel.start_ts - t0) / 1e3).round(3)
sel["gap"] = sel.start_ts.diff()
cols = ["t_us", "gap", "duration_ns", "engine", "opcode", "free_dimension", "evt_wait_time_ns", "scalar_activation_fn", "nki_source_location"]
cols = [c for c in cols if c in sel.columns]
sel["nki_source_location"] = sel["nki_source_location"].astype(str).str.extract(r"cross_half\.py:(\d+)")[0] if "nki_source_location" in sel else None
print(sel[cols].to_string(index=False))
