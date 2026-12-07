"""NEFF + NTFF를 parquet으로 바꿔(neuron-explorer view --ingest-only) 엔진·명령별 시간과 커널 소스 줄별 시간을 출력한다.
칩을 쓰지 않는다(CPU).

    python prof_breakdown.py <neff> <ntff> <이름> [--top 25]
"""
import argparse
import os
import subprocess

import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("neff")
p.add_argument("ntff")
p.add_argument("name")
p.add_argument("--top", type=int, default=25)
p.add_argument("--data", default=os.path.expanduser("~/.local/share/neuron-profile"))
a = p.parse_args()
d = os.path.join(a.data, "profiles", "global", f"{a.name}@latest")
import glob


def table(name):
    files = sorted(glob.glob(os.path.join(d, f"{name}.parquet")) + glob.glob(os.path.join(d, f"{name}_*.parquet")))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


if not glob.glob(os.path.join(d, "Instruction*.parquet")):
    subprocess.run(["neuron-explorer", "view", "-n", a.neff, "-s", a.ntff, "--data-path", a.data,
                    "--display-name", a.name, "--ingest-only"], check=True, capture_output=True)
inst = table("Instruction")
print("columns:", [c for c in inst.columns][:80])
dur = "duration_ns" if "duration_ns" in inst.columns else "duration"
keys = [c for c in ("nc_idx", "logical_nc", "physical_nc", "core_id") if c in inst.columns]
print("core key columns:", keys, {k: sorted(inst[k].dropna().unique().tolist())[:8] for k in keys})
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 90)
g = inst.groupby(["engine", "opcode"]).agg(n=(dur, "size"), total_us=(dur, lambda x: x.sum() / 1e3),
                                           mean_ns=(dur, "mean")).sort_values("total_us", ascending=False)
print(g.head(a.top).to_string())
if "tensor_instruction_type" in inst.columns:
    te = inst[inst["engine"].astype(str).str.contains("ensor|pe|PE", regex=True)]
    print(te.groupby(["opcode", "tensor_instruction_type"]).agg(n=(dur, "size"), total_us=(dur, lambda x: x.sum() / 1e3),
                                                                mean_ns=(dur, "mean")).to_string())
src = "bir_debug_info_source_location"
if src in inst.columns and inst[src].notna().any():
    s = inst[inst[src].notna()].groupby([src, "engine", "opcode"]).agg(
        n=(dur, "size"), total_us=(dur, lambda x: x.sum() / 1e3), mean_ns=(dur, "mean"))
    print(s.sort_values("total_us", ascending=False).head(a.top * 2).to_string())
else:
    print("no source locations")
