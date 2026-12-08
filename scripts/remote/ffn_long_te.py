"""K3-T4: 적재된 프로파일(a2_shape_prof.py가 <root>/ne에 만든 parquet)에서 Tensor Engine 명령을 opcode별로 나눠
수·평균 길이·합을 내고, 첫 선형층 행렬곱(가중치 링을 읽는 명령)의 길이 분포와 Throttle 표를 비교한다(칩 안 씀).

    ~/venvs/anima/bin/python ffn_long_te.py <root> <이름>...
"""
import glob
import json
import os
import sys

import pandas as pd


def load(pq, t):
    fs = sorted(glob.glob(f"{pq}/{t}_*.parquet")) or sorted(glob.glob(f"{pq}/{t}.parquet"))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True) if fs else None


def main():
    root = os.path.expanduser(sys.argv[1])
    for name in sys.argv[2:]:
        pq = os.path.join(root, "ne", "profiles", "global", f"{name}@latest")
        inst = load(pq, "Instruction")
        out = {"name": name}
        for core, ic in inst.groupby("pcore_idx"):
            te = ic[ic.engine.astype(str) == "Tensor"]
            g = te.groupby(te.opcode.astype(str)).duration_ns.agg(["count", "mean", "sum"])
            g["sum"] = (g["sum"] / 1e3).round(1)
            g["mean"] = g["mean"].round(1)
            out[f"pcore{core}"] = g.sort_values("sum", ascending=False).head(6).to_dict("index")
            mm = te[te.opcode.astype(str).str.upper().str.startswith("MATMUL")]
            loc = mm.nki_source_location.astype(str).str.extract(r"(\w+\.py:\d+)")[0]
            q = mm.assign(loc=loc).groupby("loc").duration_ns.describe(percentiles=[0.1, 0.5, 0.9])
            out[f"pcore{core}_mm_by_line"] = q.round(1).to_dict("index")
            # Tensor Engine 틈: 명령 시작 - 앞선 명령들의 끝(누적 최대). 큰 틈 뒤 명령이 기다린 세마포어.
            t = te.sort_values("start_ts").reset_index(drop=True)
            idle = (t.start_ts - t.end_ts.cummax().shift(1)).fillna(0)
            t = t.assign(idle=idle)
            big = t[t.idle > 100]
            out["te_idle_us"] = round(float(big.idle.sum()) / 1e3, 1)
            out["te_gaps"] = {"n>100ns": int(len(big)), "n>1us": int((t.idle > 1000).sum()),
                              "median_gap_ns": float(big.idle.median()) if len(big) else 0}
            w = big.operands.astype(str).str.findall(r"S\[\d+\] \(\w+\)>=")
            cnt = {}
            for ws in w:
                for x in set(ws):
                    cnt[x] = cnt.get(x, 0) + 1
            out["gap_waits"] = dict(sorted(cnt.items(), key=lambda kv: -kv[1])[:8])
            out["gap_ops_sample"] = big.sort_values("idle", ascending=False).head(3)[
                ["opcode", "idle", "operands"]].astype(str).to_dict("records")
            # 행렬곱 사이 간격(시작 간격)의 분포
            s = t[t.opcode.astype(str).str.upper().str.startswith("MATMUL")].start_ts.diff().dropna()
            out["mm_start_gap"] = {"p50": float(s.median()), "p90": float(s.quantile(0.9)),
                                   "p99": float(s.quantile(0.99)), "mean": round(float(s.mean()), 1)}
            break       # 물리 코어 하나만
        th = load(pq, "Throttle")
        if th is not None:
            cols = [c for c in th.columns if c in ("type", "duration", "pcore_idx", "value", "limit")]
            out["throttle_cols"] = list(th.columns)[:20]
            if "type" in th.columns:
                out["throttle_by_type"] = {str(k): float(v) for k, v in th.groupby("type").duration.sum().items()}
            out["throttle_head"] = th[cols].head(5).to_dict("records") if cols else None
        print(json.dumps(out, default=str), flush=True)


if __name__ == "__main__":
    main()
