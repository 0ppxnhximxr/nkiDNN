#!/usr/bin/env bash
# FP8 double_row 행렬곱과 BF16 행렬곱의 발행 간격을 칩에서 잰다. 인스턴스에서 실행한다.
#
#   NEURON_RT_VISIBLE_CORES=1 bash ~/nkidnn/remote/fp8_bench.sh [reps ...]
#
# 수축 길이가 같은(4096) 누산 그룹을 reps x 8번 도는 커널을 mode별로 컴파일하고 kbench.py로
# 디바이스 시간을 잰다. reps 둘의 시간 차이를 행렬곱 수 차이로 나누면 명령 하나의 간격이다.
# 두 물리 코어가 같은 프로그램을 각자 돌므로 연산량은 코어 하나 기준으로 넘긴다(--cores 1).
set -uo pipefail
OUT=~/nkidnn/out/fp8
RUN="bash $HOME/nkidnn/remote/run.sh"
REPS="${*:-32 96}"
mkdir -p "$OUT"
for mode in fp8 bf16; do
    for reps in $REPS; do
        dir="$OUT/bench_${mode}_${reps}"
        mkdir -p "$dir"
        NKI_ARTIFACTS_DIR="$dir" $RUN ~/nkidnn/remote/31_fp8_probe.py --case bench --mode device \
            --bench-mode "$mode" --reps "$reps" > "$dir/run.log" 2>&1
        gflop=$(python3 -c "print(round(2*4096*128*512*8*$reps/1e9, 4))")
        echo "== $mode reps=$reps gflop/core=$gflop"
        grep -E '"rel_l2"|"matmuls"|"finite"|NCC_|Reason' "$dir/run.log" | cut -c1-200
        $RUN ~/nkidnn/remote/kbench.py "$dir/kernel.neff" --gflop "$gflop" --cores 1 --iters 30 --profile \
            > "$dir/kbench.json" 2> "$dir/kbench.err"
        python3 - "$dir/kbench.json" <<'PY'
import json, sys
t = open(sys.argv[1]).read()
i = t.find("{")
try:
    d = json.loads(t[i:])
except Exception as e:
    print("  kbench parse failed:", e, t[-300:])
    sys.exit(0)
print("  device_ms_min", d.get("device_ms_min"), "pct_of_bf16_peak", d.get("pct_of_peak"))
prof = d.get("profile") or {}
for k, v in prof.items():
    if any(s in k.lower() for s in ("mfu", "tensor", "throttle", "flops", "pe_", "active")):
        print("   ", k, v)
PY
    done
done
