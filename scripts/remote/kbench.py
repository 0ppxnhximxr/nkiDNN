"""컴파일된 커널(NEFF)의 디바이스 실행 시간을 재고 프로파일 요약을 뽑는다. 인스턴스에서 실행한다.

    NKI_ARTIFACTS_DIR=<dir> 로 커널을 한 번 실행하면 <dir>/kernel.neff 가 남는다.
    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/kbench.py <dir>/kernel.neff --gflop 34.36 --profile

시간은 nrtpy의 device 모드로 잰다. NeuronCore 실행 시간만 들어가고 호스트와의
입출력 복사는 빠진다. 커널 변형의 순위는 이 값으로 매긴다.
"""

import argparse
import json
import os
import subprocess
import sys

import ml_dtypes
import numpy as np
from nrtpy import NrtpyModel, NrtpyTensor

# Trn2 물리 코어 하나의 Tensor Engine BF16 피크. 128x128 PE x 2 FLOP x 2.4 GHz.
PEAK_TFLOPS_PER_CORE = 78.6

DTYPES = {
    "bfloat16": ml_dtypes.bfloat16,
    "float32": np.float32,
    "float16": np.float16,
    "int32": np.int32,
    "int64": np.int64,
    "uint32": np.uint32,
    "uint8": np.uint8,
    "int8": np.int8,
}


def random_inputs(model, seed):
    rng = np.random.default_rng(seed)
    inputs = {}
    for name, meta in model.input_tensors_info.items():
        dtype = DTYPES[meta.dtype]
        if np.issubdtype(np.dtype(dtype), np.integer):
            arr = rng.integers(0, 2, size=meta.shape).astype(dtype)
        else:
            arr = rng.standard_normal(meta.shape).astype(np.float32).astype(dtype)
        inputs[name] = NrtpyTensor.from_numpy(arr, name=name)
    return inputs


def pick_metrics(summary):
    """요약 JSON에서 활용률·시간 관련 항목만 고른다. 스키마가 버전마다 달라 이름으로 거른다."""
    wanted = ("mfu", "hfu", "mbu", "hbu", "util", "active", "busy", "idle", "total_time",
              "latency", "flops", "throttl", "dma", "spill", "transpose", "instruction_count")
    out = {}

    def walk(node, prefix):
        if isinstance(node, dict):
            for key, value in node.items():
                walk(value, f"{prefix}.{key}" if prefix else key)
        elif isinstance(node, list):
            for i, value in enumerate(node[:4]):
                walk(value, f"{prefix}[{i}]")
        elif isinstance(node, (int, float, str)):
            name = prefix.lower()
            if any(w in name for w in wanted):
                out[prefix] = node

    walk(summary, "")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("neff")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--gflop", type=float, default=0.0, help="커널이 하는 행렬곱 연산량(GFLOP). 주면 피크 대비 비율을 계산한다")
    p.add_argument("--cores", type=int, default=2, help="커널이 쓰는 물리 코어 수(LNC)")
    p.add_argument("--profile", action="store_true", help="트레이스를 뜨고 neuron-explorer 요약을 출력한다")
    p.add_argument("--all-metrics", action="store_true", help="요약 JSON 전체를 파일로 남긴다")
    args = p.parse_args()

    neff = os.path.abspath(os.path.expanduser(args.neff))
    model = NrtpyModel.load_from_neff(neff)
    inputs = random_inputs(model, seed=0)

    stats = model.benchmark(inputs=inputs, warmup_iter=args.warmup, benchmark_iter=args.iters, mode="device")
    result = {
        "neff": neff,
        "inputs": {k: v.shape for k, v in model.input_tensors_info.items()},
        "device_ms_mean": round(stats.mean_ms, 4),
        "device_ms_min": round(stats.min_ms, 4),
        "device_ms_max": round(stats.max_ms, 4),
        "device_ms_std": round(stats.std_dev_ms, 4),
        "iterations": args.iters,
    }
    if args.gflop > 0:
        tflops = args.gflop / stats.min_ms            # GFLOP/ms == TFLOP/s
        peak = PEAK_TFLOPS_PER_CORE * args.cores
        result["tflops_at_min"] = round(tflops, 2)
        result["peak_tflops"] = peak
        result["pct_of_peak"] = round(100 * tflops / peak, 1)
        result["ideal_ms"] = round(args.gflop / peak, 4)

    if args.profile:
        ntff = os.path.join(os.path.dirname(neff), "profile.ntff")
        for stale in (ntff,):
            if os.path.exists(stale):
                os.remove(stale)
        model(inputs=inputs, save_trace=True, ntff_name=ntff)
        result["ntff"] = ntff if os.path.exists(ntff) else "(not written)"
        if os.path.exists(ntff):
            proc = subprocess.run(
                ["neuron-explorer", "view", "--output-format", "summary-json", "-n", neff, "-s", ntff],
                capture_output=True, text=True,
            )
            text = proc.stdout
            start = text.find("{")
            try:
                summary = json.loads(text[start:]) if start >= 0 else None
            except json.JSONDecodeError:
                summary = None
            if summary is None:
                result["explorer_error"] = (proc.stderr or text)[-800:]
            else:
                if args.all_metrics:
                    with open(os.path.join(os.path.dirname(neff), "summary.json"), "w") as f:
                        json.dump(summary, f, indent=1)
                result["profile"] = pick_metrics(summary)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    sys.exit(main())
