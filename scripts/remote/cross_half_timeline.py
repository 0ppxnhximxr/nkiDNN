import glob, sys, os, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
d = os.path.expanduser(sys.argv[1]); a = float(sys.argv[2]); b = float(sys.argv[3])
fs = sorted(glob.glob(f"{d}/Instruction*.parquet"))
inst = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
inst = inst[inst.pcore_idx == 0].copy()
t0 = inst.start_ts.min(); inst["s"] = (inst.start_ts - t0) / 1e3; inst["e"] = (inst.end_ts - t0) / 1e3
inst["line"] = inst.nki_source_location.astype(str).str.extract(r"cross_half\.py:(\d+)")[0]
w = inst[(inst.s >= a) & (inst.s < b) & ~inst.opcode.isin(["EVENT_SEMAPHORE", "NOP", "LDWEIGHTS"])].sort_values("s")
# 같은 엔진·줄·종류가 이어지면 한 줄로 묶는다
rows = []
for _, r in w.iterrows():
    key = (r.engine, r.opcode, r.line)
    if rows and rows[-1]["key"] == key:
        rows[-1]["n"] += 1; rows[-1]["e"] = max(rows[-1]["e"], r.e)
    else:
        rows.append({"key": key, "s": r.s, "e": r.e, "n": 1})
for x in rows:
    print(f"{x['s']:8.2f} {x['e']:8.2f} {x['key'][0]:7s} {x['key'][1]:22s} line {x['key'][2]} x{x['n']}")
