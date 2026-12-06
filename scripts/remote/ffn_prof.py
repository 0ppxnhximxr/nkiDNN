"""ffn_half_fm 프로파일(NEFF+NTFF)을 parquet으로 넣고 Tensor Engine 시간이 어디로 가는지 나눈다. 인스턴스에서 실행한다.

    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/ffn_prof.py <dir>    # <dir>/kernel.neff, <dir>/profile.ntff (kbench --profile)

물리 코어마다 출력한다.
- 커널 구간, 첫 MATMUL까지의 시간, 마지막 MATMUL 뒤 꼬리
- MATMUL 이론 시간(열 수 / 2.4 GHz)과 그 합, 그중 LayerNorm 통계용(1 행렬 stationary) 몫
- MATMUL 사이 정체 합과 큰 정체, 정체 직전 PE가 기다린 세마포어(어느 엔진/큐를 기다렸는지)
- 스로틀(activity_1) 구간, 엔진별 바쁜 시간과 명령 종류, DMA 큐별 바이트
"""

import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

PE_GHZ = 2.4
DATA = os.path.expanduser("~/nkidnn/prof_ffn")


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


def analyze(d, top=10):
    ins = load(d, "Instruction")
    thr = load(d, "Throttle")
    pk = load(d, "DmaPacket")
    res = {}
    for pc in sorted(ins.pcore_idx.unique()):
        r = {}
        a = ins[ins.pcore_idx == pc]
        t0 = a.start_ts.min()
        r["span_us"] = round((a.end_ts.max() - t0) / 1e3, 2)
        pe = a[a.engine == "Tensor"].sort_values("start_ts").reset_index(drop=True)
        mm = pe[pe.opcode == "MATMUL"].reset_index(drop=True)
        fd = mm.free_dimension.fillna(512).to_numpy()
        st = mm.start_ts.to_numpy()
        ideal = fd / PE_GHZ
        r["mm_count"] = int(len(mm))
        r["mm_first_us"] = round((st[0] - t0) / 1e3, 2)
        r["tail_after_last_mm_us"] = round((a.end_ts.max() - mm.end_ts.max()) / 1e3, 2)
        r["mm_ideal_us"] = round(ideal.sum() / 1e3, 2)
        gaps = st[1:] - st[:-1] - ideal[:-1]
        r["mm_excess_us"] = round(gaps.sum() / 1e3, 2)
        r["ii_median_ns"] = float(np.median(st[1:] - st[:-1]))
        big = np.argsort(-gaps)[:top]
        stalls = []
        for i in big:
            if gaps[i] < 100:
                continue
            t_prev, t_next = st[i], st[i + 1]
            between = pe[(pe.start_ts > t_prev) & (pe.start_ts <= t_next) & (pe.opcode != "MATMUL")]
            waits = [f"{o.opcode}:{str(o.operands)[:60]}" for o in between.itertuples()][:2]
            stalls.append({"at_us": round((t_next - t0) / 1e3, 2), "excess_ns": int(gaps[i]), "pe": waits})
        r["top_stalls"] = stalls
        r["stall_hist"] = {
            "100-1000ns": int(((gaps >= 100) & (gaps < 1000)).sum()),
            ">=1us": int((gaps >= 1000).sum()),
            "sum_ge100_us": round(gaps[gaps >= 100].sum() / 1e3, 2),
            "sum_lt100_us": round(gaps[gaps < 100].sum() / 1e3, 2),
        }
        for eng in ("Scalar", "Vector", "GpSimd", "Sync"):
            e = a[a.engine == eng]
            busy = e[~e.opcode.isin(["EVENT_SEMAPHORE", "DRAIN", "NOP", "NOTIFY"])]
            r[f"{eng.lower()}_busy_us"] = round(busy.duration_ns.sum() / 1e3, 2)
            r[f"{eng.lower()}_ops"] = {k: int(v) for k, v in busy.opcode.value_counts().head(6).items()}
        if len(thr):
            t = thr[thr.pcore_idx == pc]
            t1 = t[t.type == "activity_1"]
            r["throttle_50pct"] = {"windows": int(len(t1)), "total_us": round(t1.duration.sum() / 1e3, 2)}
        if len(pk):
            q = pk[pk.pcore_idx == pc]
            g = q.groupby("queue_type").agg(n=("start_ts", "size"), mib=("transfer_bytes", "sum"))
            r["dma"] = {k: {"n": int(v.n), "MiB": round(v.mib / 2**20, 2)} for k, v in g.iterrows()}
            data = q[q.queue_type != "instruction"]
            if len(data):
                r["dma_data_first_us"] = round((data.start_ts.min() - t0) / 1e3, 2)
        res[f"pcore{pc}"] = r
    return res


def main():
    art = os.path.abspath(os.path.expanduser(sys.argv[1]))
    name = sys.argv[2] if len(sys.argv) > 2 else os.path.basename(art.rstrip("/"))
    print(json.dumps(analyze(ingest(art, name)), indent=1))


if __name__ == "__main__":
    main()
