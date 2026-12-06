#!/usr/bin/env bash
# 어텐션 커널 변형들을 칩에서 검증하고 잰다. 변형마다 "이름|08_attention_check.py 인자".
#   NEURON_RT_VISIBLE_CORES=3 bash ~/nkidnn/remote/attention_runs.sh "v2|--heads 16 --tq 4096 --tk 4096" ...
# NOBENCH=1이면 검증만 하고 시간은 재지 않는다.
set -uo pipefail
export NEURON_RT_VISIBLE_CORES="${NEURON_RT_VISIBLE_CORES:-3}"
for spec in "$@"; do
    name="${spec%%|*}"; args="${spec#*|}"
    d=~/nkidnn/out/art/$name
    rm -rf "$d"; mkdir -p "$d"
    echo "=================== $name: $args"
    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/08_attention_check.py --mode device --art "$d" $args > "$d/check.log" 2>&1
    rc=$?
    grep -E '"(rel_l2|worst_head_rel_l2|torch_bf16_rel_l2|ratio_to_torch_bf16|pass|gflop|score_max)"' "$d/check.log" | tr -d ' \n'; echo
    if [ $rc -ne 0 ] && ! grep -q '"pass": false' "$d/check.log"; then tail -15 "$d/check.log"; continue; fi
    grep -E '"(per_query_cs_gap_max|max_abs|finite)"' "$d/check.log" | tr -d ' 
'; echo
    if [ -n "${NOBENCH:-}" ]; then continue; fi
    gflop=$(grep '"gflop"' "$d/check.log" | grep -o '[0-9.]*' | head -1)
    bash ~/nkidnn/remote/attention_bench.sh "$d" "$name" "$gflop" 20 > "$d/bench.log" 2>&1
    grep -E '"device_ms_(min|mean)"|pct_of_peak|mfu_estimated_percent"|throttle_avg_util_limit_nc0|(tensor|scalar|vector|gpsimd)_engine_active_time_percent"|"dma_active_time_percent"' "$d/bench.log" | sed 's/device_profile_profile.//' | tr -d ' \n'; echo
    sed -n '/engine active time/,/engine\/opcode/p' "$d/bench.log" | grep -v -E "engine/opcode|^$" | tr '\n' ' '; echo
done
