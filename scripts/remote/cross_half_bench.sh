#!/usr/bin/env bash
# cross_half 칩 검증 + 디바이스 시간 측정. 인자: <tag> <tokens> <batch> <gflop> [검증 스크립트 추가 인자...]
# 예: bash ~/nkidnn/remote/cross_half_bench.sh _d3 4096 1 85.90 --set epi_engine=vector
set -e
tag=$1; T=$2; B=$3; G=$4; shift 4
export NEURON_RT_VISIBLE_CORES=${NEURON_RT_VISIBLE_CORES:-0}
R=~/nkidnn/remote
bash $R/run.sh $R/19_cross_half_check.py --mode device --tokens $T --batch $B --blocks ${BLOCKS:-13,0,27} --f32 --tag $tag "$@" 2>&1 | grep -v nrtpy | grep -E "FUSED|THREE|fused vs|wrong|all_pass|Error|error" || true
art=~/nkidnn/out/cross_half/art_T${T}_B${B}${tag}_fused
sleep ${REST:-0}
bash $R/run.sh $R/kbench.py $art/kernel.neff --gflop $G --cores 2 --iters 30 --profile 2>&1 | grep -v nrtpy > $art/bench.json
grep -E '"device_ms_(mean|min)"|pct_of_peak|tensor_engine_active_time_percent|vector_engine_active_time_percent|scalar_engine_active_time_percent|gpsimd_engine_active_time_percent|throttle_avg_util_limit_nc4|throttle_activity_1_active_time_nc4|mfu_estimated_percent' $art/bench.json
