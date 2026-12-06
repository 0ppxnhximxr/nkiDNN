"""gemm 커널 프로파일(NEFF+NTFF)을 parquet으로 넣고 Tensor Engine이 무엇을 기다리는지 요약한다.

    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/gemm_prof.py <dir>   # <dir>/kernel.neff, <dir>/profile.ntff

물리 코어마다 다음을 낸다.
- 커널 구간, 첫/마지막 MATMUL, MATMUL 수와 이론 시간(512열 = 512 사이클 @ 2.4 GHz)
- MATMUL 사이 간격이 이론값보다 길었던 시간(정체)의 합과 가장 큰 정체들, 그 직전에 PE가 기다린 세마포어
- 스로틀(activity_1 = 50% 제한) 구간 수와 길이
- DMA 큐 종류별 패킷 수, 바이트, 시작/끝
"""

import glob
import json
import os
import shutil
import subprocess
import sys

import pandas as pd

PE_GHZ = 2.4
DATA = os.path.expanduser("~/nkidnn/prof")


def ingest(art_dir, name):
    out = os.path.join(DATA, "profiles", "global", f"{name}@latest")
    if os.path.exists(out):
        shutil.rmtree(out)
    proc = subprocess.run(
        ["neuron-explorer", "view", "-n", os.path.join(art_dir, "kernel.neff"),
         "-s", os.path.join(art_dir, "profile.ntff"), "--data-path", DATA,
         "--display-name", name, "--ingest-only"],
        capture_output=True, text=True,
    )
    if not os.path.exists(out):
        raise RuntimeError(proc.stdout[-2000:] + proc.stderr[-2000:])
    return out


def load(d, name):
    files = sorted(glob.glob(f"{d}/{name}.parquet")) + sorted(glob.glob(f"{d}/{name}_*.parquet"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def analyze(d, top=8):
    ins = load(d, "Instruction")
    thr = load(d, "Throttle")
    pk = load(d, "DmaPacket")
    res = {}
    for pc in sorted(ins.pcore_idx.unique()):
        r = {}
        a = ins[ins.pcore_idx == pc]
        r["span_us"] = round((a.end_ts.max() - a.start_ts.min()) / 1e3, 2)
        r["t_end_us"] = round(a.end_ts.max() / 1e3, 2)
        pe = a[a.engine == "Tensor"].sort_values("start_ts").reset_index(drop=True)
        mm = pe[pe.opcode == "MATMUL"].reset_index(drop=True)
        if len(mm):
            fd = mm.free_dimension.fillna(512).to_numpy()
            st = mm.start_ts.to_numpy()
            ideal = fd / PE_GHZ
            r["mm_count"] = int(len(mm))
            r["mm_first_us"] = round(st[0] / 1e3, 2)
            r["mm_last_end_us"] = round(mm.end_ts.max() / 1e3, 2)
            r["mm_ideal_us"] = round(ideal.sum() / 1e3, 2)
            gaps = st[1:] - st[:-1] - ideal[:-1]
            r["mm_window_us"] = round((st[-1] + ideal[-1] - st[0]) / 1e3, 2)
            r["mm_excess_us"] = round(gaps.sum() / 1e3, 2)
            import numpy as np
            r["ii_median_ns"] = float(np.median(st[1:] - st[:-1])) if len(st) > 1 else 0.0
            big = np.argsort(-gaps)[:top]
            stalls = []
            for i in big:
                if gaps[i] < 50:
                    continue
                t_prev, t_next = st[i], st[i + 1]
                between = pe[(pe.start_ts > t_prev) & (pe.start_ts <= t_next) & (pe.opcode != "MATMUL")]
                waits = [f"{o.opcode}:{str(o.operands)[:70]}" for o in between.itertuples()][:3]
                stalls.append({"at_us": round(t_next / 1e3, 2), "excess_ns": int(gaps[i]), "pe": waits})
            r["top_stalls"] = stalls
            r["stall_hist"] = {
                "50-200ns": int(((gaps >= 50) & (gaps < 200)).sum()),
                "200-1000ns": int(((gaps >= 200) & (gaps < 1000)).sum()),
                ">=1us": int((gaps >= 1000).sum()),
                "sum_ge50_us": round(gaps[gaps >= 50].sum() / 1e3, 2),
                "sum_lt50_us": round(gaps[gaps < 50].sum() / 1e3, 2),
            }
        lw = pe[pe.opcode == "LDWEIGHTS"]
        r["ldweights"] = int(len(lw))
        for eng in ("Scalar", "Vector", "GpSimd", "Sync"):
            e = a[a.engine == eng]
            busy = e[~e.opcode.isin(["EVENT_SEMAPHORE", "DRAIN", "NOP", "NOTIFY"])]
            r[f"{eng.lower()}_busy_us"] = round(busy.duration_ns.sum() / 1e3, 2)
            r[f"{eng.lower()}_ops"] = {k: int(v) for k, v in busy.opcode.value_counts().head(6).items()}
        if len(thr):
            t = thr[thr.pcore_idx == pc]
            t1 = t[t.type == "activity_1"]
            r["throttle_50pct"] = {"windows": int(len(t1)), "total_us": round(t1.duration.sum() / 1e3, 2),
                                   "starts_us": [round(x / 1e3, 1) for x in sorted(t1.timestamp)[:12]]}
        if len(pk):
            q = pk[pk.pcore_idx == pc]
            g = q.groupby("queue_type").agg(n=("start_ts", "size"), mib=("transfer_bytes", "sum"),
                                            t0=("start_ts", "min"), t1=("end_ts", "max"))
            r["dma"] = {k: {"n": int(v.n), "MiB": round(v.mib / 2**20, 2), "t0_us": round(v.t0 / 1e3, 2),
                            "t1_us": round(v.t1 / 1e3, 2)} for k, v in g.iterrows()}
            data = q[q.queue_type != "instruction"]
            if len(data):
                r["dma_data_first_us"] = round(data.start_ts.min() / 1e3, 2)
                r["dma_avg_pkt_bytes"] = int(data.transfer_bytes.mean())
        res[f"pcore{pc}"] = r
    return res


def main():
    art = os.path.abspath(os.path.expanduser(sys.argv[1]))
    name = sys.argv[2] if len(sys.argv) > 2 else os.path.basename(art.rstrip("/"))
    d = ingest(art, name)
    print(json.dumps(analyze(d), indent=1))


if __name__ == "__main__":
    main()
