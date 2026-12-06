"""적재된 프로파일들의 요약(시간, MFU, 엔진 활성 비율, DMA, 스로틀)을 한 줄씩 출력한다.

    ~/venvs/anima/bin/python ~/nkidnn/remote/attention_summary.py <표시 이름>...
"""
import glob
import os
import sys

import pandas as pd

for name in sys.argv[1:]:
    d = os.path.expanduser(f"~/nkidnn/prof_attn/profiles/global/{name}@latest")
    try:
        s = pd.read_parquet(f"{d}/Summary.parquet").iloc[0]
        th = pd.read_parquet(f"{d}/ThrottleSummary.parquet") if os.path.exists(f"{d}/ThrottleSummary.parquet") else None
    except Exception as e:  # noqa: BLE001
        print(name, "missing", e)
        continue
    lim = None
    if th is not None and len(th):
        a = th[th.throttle_type == "all"]
        lim = round(float(a.max_achievable_util_with_throttling_percent.min()), 3) if len(a) else 1.0
    pick = lambda k: round(float(s[k]), 3) if k in s and pd.notna(s[k]) else None
    print(name, {"total_ms": round(float(s.total_time) * 1e3, 4), "mfu": pick("mfu_estimated_percent"),
                 "te": pick("tensor_engine_active_time_percent"), "act": pick("scalar_engine_active_time_percent"),
                 "dve": pick("vector_engine_active_time_percent"), "pool": pick("gpsimd_engine_active_time_percent"),
                 "dma": pick("dma_active_time_percent"), "throttle_limit": lim})
