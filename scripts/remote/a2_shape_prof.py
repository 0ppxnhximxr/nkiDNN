"""attention2_fm 프로파일 비교(칩 안 씀): NEFF+NTFF를 parquet으로 적재해 엔진별 바쁜 시간과 Tensor Engine 명령을 나눈다.

    bash ~/nkidnn/remote/run.sh ~/nkidnn/k2-attn/remote/a2_shape_prof.py --root ~/nkidnn/out/k2-attn/t2/shape \
        q4096_k4096 q4224_k4096 q4096_k4224 q4224_k4224

<root>/<이름>/kernel.neff와 profile.ntff(a2_time.py --profile이 남긴 것)를 쓴다. 이름마다 적재(--ingest-only) 뒤
- 엔진별 명령 수와 바쁜 시간(같은 엔진의 겹치는 구간을 합친 값),
- Tensor Engine 명령을 opcode와 moving 열 수(operand 모양에서 읽을 수 있으면)로 나눈 수와 시간 합,
- 첫 명령부터 마지막 명령까지의 구간
을 출력한다. 스키마는 neuron-explorer 버전마다 다를 수 있어 열 이름을 먼저 찾는다.
"""

import argparse
import glob
import json
import os
import subprocess

import pandas as pd


def busy(df, s="start_ts", e="end_ts"):
    """겹치는 구간을 합친 길이."""
    iv = df[[s, e]].sort_values(s).to_numpy()
    tot, cs, ce = 0, None, None
    for a, b in iv:
        if cs is None:
            cs, ce = a, b
        elif a > ce:
            tot += ce - cs
            cs, ce = a, b
        else:
            ce = max(ce, b)
    if cs is not None:
        tot += ce - cs
    return tot


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--data", default=None, help="parquet 적재 폴더(기본 <root>/ne)")
    p.add_argument("names", nargs="+")
    args = p.parse_args()
    root = os.path.expanduser(args.root)
    data = os.path.expanduser(args.data or os.path.join(root, "ne"))
    out = {}
    for name in args.names:
        d = os.path.join(root, name)
        pq = os.path.join(data, "profiles", "global", f"{name}@latest")
        if not glob.glob(os.path.join(pq, "Instruction*.parquet")):
            subprocess.run(["neuron-explorer", "view", "-n", os.path.join(d, "kernel.neff"), "-s",
                            os.path.join(d, "profile.ntff"), "--data-path", data, "--display-name", name,
                            "--ingest-only"], check=True, capture_output=True)
        # 표가 Instruction_<n>.parquet 조각으로 나뉘어 있다
        inst = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(pq, "Instruction*.parquet")))],
                         ignore_index=True)
        cols = list(inst.columns)
        s_ = "start_ts" if "start_ts" in cols else [c for c in cols if "start" in c][0]
        e_ = "end_ts" if "end_ts" in cols else [c for c in cols if "end" in c][0]
        dur = "duration_ns" if "duration_ns" in cols else None
        span = int(inst[e_].max() - inst[s_].min())
        r = {"columns": cols[:60], "span_ns": span, "engines": {}}
        for eng, g in inst.groupby("engine"):
            r["engines"][str(eng)] = {"n": int(len(g)), "busy_ns": int(busy(g, s_, e_))}
        te = inst[inst["engine"].astype(str).str.lower().str.contains("pe|tensor")]
        keys = ["opcode"] + [c for c in ("tensor_instruction_type",) if c in cols]
        agg = te.groupby(keys).agg(n=(s_, "size"), dur=(dur, "sum") if dur else (s_, "size")).reset_index()
        r["te_opcodes"] = agg.sort_values("dur", ascending=False).head(12).to_dict("records")
        # MATMUL을 moving 열 수(symbolic_operands의 dst 모양 [N,1,1])로 나눈다: 512 = 점수(MM1), 129 = P^T x [V|1](MM2),
        # 그 밖 = 짧은 query unit·전치·오프셋 등
        mm = te[te["opcode"].astype(str).str.upper() == "MATMUL"].copy()
        mm["ncols"] = mm["symbolic_operands"].astype(str).str.extract(r"dst=PSUM[^\[]*\[[^\]]*\]\[(\d+),")[0]
        h = mm.groupby("ncols").agg(n=(s_, "size"), dur_ns=(dur, "sum"), mean_ns=(dur, "mean")).reset_index()
        h["mean_ns"] = h["mean_ns"].round(1)
        r["matmul_by_ncols"] = h.sort_values("dur_ns", ascending=False).head(12).to_dict("records")
        r["te_wait_ns"] = int(te["evt_wait_time_ns"].fillna(0).sum()) if "evt_wait_time_ns" in cols else None
        # 세마포어 대기: operands 앞의 "S[n] (엔진)>=k"(그 엔진의 세마포어를 기다린다). Tensor Engine이 자기 세마포어
        # (S[5] (Tensor))를 기다리는 명령 수가 긴 구간 문제(모듈 설명 "긴 구간이 통째로 느려지는 현상")의 표시다.
        ops = te["operands"].astype(str)
        waits = ops.str.findall(r"S\[\d+\] \((\w+)\)>=")
        cnt = {}
        for ws in waits:
            for w in set(ws):
                cnt[w] = cnt.get(w, 0) + 1
        r["te_sem_waits"] = dict(sorted(cnt.items(), key=lambda kv: -kv[1]))
        r["te_waits_self"] = int(cnt.get("Tensor", 0))
        out[name] = r
        print(json.dumps({name: {k: v for k, v in r.items() if k != "columns"}}, default=str), flush=True)
    print(json.dumps({"columns": out[args.names[0]]["columns"]}))


if __name__ == "__main__":
    main()
