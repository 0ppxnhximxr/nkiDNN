#!/usr/bin/env bash
# 기준값 없이 커널만 컴파일·실행하고 디바이스 시간을 잰다(논리 코어 2). 변형마다 "이름|attention2_time.py 인자".
#   QUIET=90 bash ~/nkidnn/remote/attention2_time.sh "seg_none|--tq 9216 --tk 9216 --kw seg_tiles=none" ...
# PROF=1이면 프로파일 요약(엔진 활성, 스로틀)도 낸다.
set -uo pipefail
. ~/nkidnn/remote/attention2_quiet.sh
export NEURON_RT_VISIBLE_CORES=${NEURON_RT_VISIBLE_CORES:-2}
base=~/nkidnn/out/attention2/time
mkdir -p "$base"
for spec in "$@"; do
    name="${spec%%|*}"; args="${spec#*|}"
    d=$base/$name
    rm -rf "$d"; mkdir -p "$d"
    echo "=================== $name: $args"
    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/attention2_time.py --art "$d" $args > "$d/run.log" 2>&1 || { tail -15 "$d/run.log"; continue; }
    tail -1 "$d/run.log"
    gflop=$(tail -1 "$d/run.log" | python3 -c "import json,sys; print(json.loads(sys.stdin.read())['gflop'])")
    [ -n "${QUIET:-}" ] && wait_quiet
    extra=""
    [ -n "${PROF:-}" ] && extra="--profile"
    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/kbench.py "$d/kernel.neff" --gflop "$gflop" --cores "${KCORES:-2}" --iters 20 $extra > "$d/bench.log" 2>&1
    grep -E '"device_ms_(min|mean)"|pct_of_peak|mfu_estimated_percent"|(tensor|scalar|vector|gpsimd)_engine_active_time_percent"|throttle_activity_[0-9]_(active_time|avg_util_limit)_nc2' "$d/bench.log" | sed 's/device_profile_profile.//' | tr -d ' \n'; echo
    grep -m1 "Inputs to alloc_semaphores" "$d/log-neuron-cc.txt" 2>/dev/null | grep -o "instructions=.*"
done
