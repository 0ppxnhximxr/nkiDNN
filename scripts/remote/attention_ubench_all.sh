#!/usr/bin/env bash
# attention_ubench.py의 여러 case를 차례로 돌리고 핵심 줄만 모은다.
set -uo pipefail
export NEURON_RT_VISIBLE_CORES=3
for spec in "$@"; do
    case_="${spec%%:*}"; rest="${spec#*:}"; n="${rest%%:*}"; reps="${rest#*:}"
    name="ub_${case_}_${n}"
    d=~/nkidnn/out/art/$name
    echo "=================== $case_ n=$n reps=$reps"
    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/attention_ubench.py --case "$case_" --n "$n" --reps "$reps" --out "$d" > "$d.log" 2>&1 || { tail -20 "$d.log"; continue; }
    bash ~/nkidnn/remote/attention_bench.sh "$d" "$name" 0 5 > "$d.bench" 2>&1
    grep -E "device_ms_min" "$d.bench"
    sed -n '/issue interval/,/scalar activation/p' "$d.bench" | grep -v -E "EVENT|DRAIN|TENSOR_LOAD|scalar activation"
    grep -E "^(Scalar|Vector|GpSimd|Tensor|Pool) +[A-Z_]+ +128" "$d.bench" | head -6
done
