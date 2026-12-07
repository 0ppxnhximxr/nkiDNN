#!/usr/bin/env bash
# gdn 커널 NEFF들을 같은 세션에서 번갈아 nrtpy device로 잰다. 인스턴스에서 잠금 래퍼 안에서 부른다:
#   bash ~/nkidnn/remote/corerun.sh [--perf] 2 bash ~/nkidnn/te/remote/gdn_bench.sh <폴더> <접미사> [--profile] [이름 ...]
# 기본 비교 대상은 gdn, cte(<폴더>/<이름>_<접미사>/kernel.neff, gdn_check.py chip [--nkilib]이 남긴 것).
# --profile이면 마지막에 이름마다 프로파일도 뜬다(NTFF는 NEFF 옆 profile.ntff).
set -uo pipefail
O="$1"; SFX="$2"; shift 2
PROF=""
if [ "${1:-}" = "--profile" ]; then PROF=1; shift; fi
NAMES=("$@")
[ ${#NAMES[@]} -eq 0 ] && NAMES=(gdn cte)
KB=~/nkidnn/remote/kbench.py
R=~/nkidnn/remote/run.sh
for rep in 1 2 3; do
    for k in "${NAMES[@]}"; do
        echo "=== rep $rep $k"
        bash "$R" "$KB" "$O/${k}_${SFX}/kernel.neff" --iters 30 --warmup 5 --cores 2 2>&1 | grep -E "device_ms_(min|mean)"
    done
done
if [ -n "$PROF" ]; then
    for k in "${NAMES[@]}"; do
        echo "=== profile $k"
        bash "$R" "$KB" "$O/${k}_${SFX}/kernel.neff" --iters 10 --warmup 3 --cores 2 --profile 2>&1 | grep -v "^$" | tail -40
    done
fi
