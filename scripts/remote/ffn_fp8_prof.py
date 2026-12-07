"""ffn_half_fp8_fm 프로파일(NEFF+NTFF)을 parquet으로 넣고 Tensor Engine 시간이 어디로 가는지 나눈다. 인스턴스에서 실행한다.

    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/ffn_fp8_prof.py <dir> [이름]   # <dir>/kernel.neff, <dir>/profile.ntff

ffn_prof.py와 같은 분석이고, 데이터는 ~/nkidnn/out/ffn_fp8/prof 아래에 둔다. 물리 코어마다
- 커널 구간, 첫 MATMUL까지의 시간, 마지막 MATMUL 뒤 꼬리
- MATMUL 이론 시간(열 수 / 2.4 GHz, double_row도 같다)과 그 합, MATMUL 사이 정체의 합과 큰 정체
- 발행 간격의 중앙값(512열 MATMUL끼리), 엔진별 바쁜 시간과 명령 종류, 명령 종류별 평균 시간
- 스로틀(activity_1) 구간, DMA 큐별 바이트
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
TIMELINE_US = float(os.environ.get("TIMELINE_US", "0"))   # 0보다 크면 처음 이만큼(us)의 명령을 엔진별로 적는다
DATA = os.path.expanduser("~/nkidnn/out/ffn_fp8/prof")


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


def analyze(d, top=12):
    ins = load(d, "Instruction")
    thr = load(d, "Throttle")
    pk = load(d, "DmaPacket")
    res = {"columns": sorted(ins.columns.tolist())[:60]}
    for pc in sorted(ins.pcore_idx.unique())[:int(os.environ.get("PCORES", "2"))]:
        r = {}
        a = ins[ins.pcore_idx == pc]
        t0 = a.start_ts.min()
        r["span_us"] = round((a.end_ts.max() - t0) / 1e3, 2)
        pe = a[a.engine == "Tensor"].sort_values("start_ts").reset_index(drop=True)
        mm = pe[pe.opcode == "MATMUL"].reset_index(drop=True)
        fd = mm.free_dimension.fillna(512).to_numpy()
        # double_row(FP8) 행렬곱은 free_dimension이 열 수의 두 배(1024)로 찍힌다. 이론 시간은 열 수 / 2.4 GHz다.
        is_fp8 = mm.operands.astype(str).str.contains("fp8").to_numpy()
        cols = np.where(is_fp8, fd / 2, fd)
        st = mm.start_ts.to_numpy()
        ideal = cols / PE_GHZ
        r["mm_fp8_count"] = int(is_fp8.sum())
        r["mm_first_fp8_us"] = round((st[is_fp8][0] - t0) / 1e3, 2) if is_fp8.any() else None
        r["mm_count"] = int(len(mm))
        r["mm_first_us"] = round((st[0] - t0) / 1e3, 2)
        r["mm_last_end_us"] = round((mm.end_ts.max() - t0) / 1e3, 2)
        r["tail_after_last_mm_us"] = round((a.end_ts.max() - mm.end_ts.max()) / 1e3, 2)
        r["mm_ideal_us"] = round(ideal.sum() / 1e3, 2)
        gaps = st[1:] - st[:-1] - ideal[:-1]
        r["mm_excess_us"] = round(gaps.sum() / 1e3, 2)
        full = (cols[:-1] == 512) & (cols[1:] == 512) & is_fp8[:-1] & is_fp8[1:]
        ii = (st[1:] - st[:-1])[full]
        r["ii_fp8_512_mean_ns"] = float(ii.mean()) if len(ii) else None
        r["ii_512_median_ns"] = float(np.median(ii)) if len(ii) else None
        r["ii_512_p10_p90_ns"] = [float(np.percentile(ii, 10)), float(np.percentile(ii, 90))] if len(ii) else None
        big = np.argsort(-gaps)[:top]
        stalls = []
        for i in big:
            if gaps[i] < 100:
                continue
            t_prev, t_next = st[i], st[i + 1]
            between = pe[(pe.start_ts > t_prev) & (pe.start_ts <= t_next) & (pe.opcode != "MATMUL")]
            waits = [f"{o.opcode}:{str(o.operands)[:70]}" for o in between.itertuples()][:2]
            stalls.append({"at_us": round((t_next - t0) / 1e3, 2), "excess_ns": int(gaps[i]), "pe": waits})
        r["top_stalls"] = stalls
        # 모든 정체(>=150 ns)를 기다린 대상별로 묶는다. 두 MATMUL 사이 PE 명령의 대기 조건 "(엔진)"을 읽는다.
        import re
        by = {}
        pe_t = pe.start_ts.to_numpy()
        pe_ops = pe.operands.astype(str).to_numpy()
        pe_code = pe.opcode.to_numpy()
        for i in np.nonzero(gaps >= 150)[0]:
            lo_i, hi_i = np.searchsorted(pe_t, st[i], "right"), np.searchsorted(pe_t, st[i + 1], "right")
            why = "none"
            for j in range(lo_i, hi_i):
                if pe_code[j] == "MATMUL":
                    continue
                m = re.search(r"\(([A-Za-z]+)\)", pe_ops[j])
                if m:
                    why = m.group(1)
                    break
            if os.environ.get("STALL_LIST"):
                r.setdefault("stall_list", []).append([round((st[i + 1] - t0) / 1e3, 2), int(gaps[i]), why])
            e = by.setdefault(why, [0, 0.0])
            e[0] += 1
            e[1] += gaps[i] / 1e3
        r["stalls_by_wait"] = {k: {"n": v[0], "us": round(v[1], 2)} for k, v in sorted(by.items(), key=lambda kv: -kv[1][1])}
        r["stall_hist"] = {
            "100-1000ns": int(((gaps >= 100) & (gaps < 1000)).sum()),
            ">=1us": int((gaps >= 1000).sum()),
            "sum_ge100_us": round(gaps[gaps >= 100].sum() / 1e3, 2),
            "sum_lt100_us": round(gaps[gaps < 100].sum() / 1e3, 2),
        }
        # 시간 구간별 Tensor Engine 정체(시작/중간/끝)
        n = len(gaps)
        if n > 10:
            r["excess_by_tenth_us"] = [round(gaps[i * n // 10:(i + 1) * n // 10].sum() / 1e3, 2) for i in range(10)]
        for eng in ("Scalar", "Vector", "GpSimd", "Sync", "Tensor"):
            e = a[a.engine == eng]
            busy = e[~e.opcode.isin(["EVENT_SEMAPHORE", "DRAIN", "NOP", "NOTIFY"])]
            r[f"{eng.lower()}_busy_us"] = round(busy.duration_ns.sum() / 1e3, 2)
            vc = busy.groupby("opcode").duration_ns.agg(["size", "mean", "sum"]).sort_values("sum", ascending=False)
            r[f"{eng.lower()}_ops"] = {k: {"n": int(v["size"]), "mean_ns": int(v["mean"]),
                                           "sum_us": round(v["sum"] / 1e3, 1)} for k, v in vc.head(8).iterrows()}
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
        if TIMELINE_US > 0:
            w = a[(a.start_ts - t0) < TIMELINE_US * 1e3].sort_values("start_ts")
            r["timeline"] = [f"{(o.start_ts - t0) / 1e3:7.2f} {(o.end_ts - o.start_ts):6d}ns {o.engine[:6]:6s} {o.opcode}"
                             f" {str(o.operands)[:60]}" for o in w.itertuples()
                             if o.opcode not in ("NOP",)]
        res[f"pcore{pc}"] = r
    return res


def main():
    art = os.path.abspath(os.path.expanduser(sys.argv[1]))
    name = sys.argv[2] if len(sys.argv) > 2 else "f8_" + os.path.basename(art.rstrip("/"))
    print(json.dumps(analyze(ingest(art, name)), indent=1))


if __name__ == "__main__":
    main()
