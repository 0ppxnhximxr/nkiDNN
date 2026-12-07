"""잔차 bf16 판과 fp32 판의 프로파일을 나란히 놓는다. 인스턴스에서 실행한다.

    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/res32_prof.py <bf16 art> <fp32 art> [이름]

각 art 폴더에는 res32_bench.py가 남긴 kernel.neff와 profile.ntff(kbench --profile)가 있어야 한다. 분석은
ffn_fp8_prof.py의 analyze(물리 코어마다 첫 행렬곱까지의 시간, 행렬곱 사이 정체와 그 대기 대상, 엔진별 바쁜 시간,
DMA 큐별 바이트)를 그대로 쓰고, parquet은 ~/nkidnn/out/res32/prof 아래에 둔다.
"""

import importlib.util
import json
import os
import sys

KEYS = ("span_us", "mm_first_us", "mm_last_end_us", "tail_after_last_mm_us", "mm_count", "mm_ideal_us", "mm_excess_us",
        "ii_512_median_ns", "stall_hist", "stalls_by_wait", "excess_by_tenth_us", "scalar_busy_us", "vector_busy_us",
        "gpsimd_busy_us", "tensor_busy_us", "sync_busy_us", "throttle_50pct", "dma", "dma_data_first_us", "top_stalls")


def main():
    spec = importlib.util.spec_from_file_location("ffn_fp8_prof", os.path.expanduser("~/nkidnn/remote/ffn_fp8_prof.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.DATA = os.path.expanduser("~/nkidnn/out/res32/prof")
    tag = sys.argv[3] if len(sys.argv) > 3 else "r32"
    out = {}
    for label, art in (("bf16", sys.argv[1]), ("fp32", sys.argv[2])):
        art = os.path.abspath(os.path.expanduser(art))
        res = m.analyze(m.ingest(art, f"{tag}_{label}"))
        out[label] = {pc: {k: v for k, v in r.items() if k in KEYS}
                      for pc, r in res.items() if pc.startswith("pcore")}
        for pc, r in res.items():
            if pc.startswith("pcore"):
                out[label][pc]["ops"] = {e: r.get(f"{e}_ops") for e in ("vector", "scalar", "gpsimd", "tensor")}
                out[label][pc]["top_stalls"] = (r.get("top_stalls") or [])[:8]
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
