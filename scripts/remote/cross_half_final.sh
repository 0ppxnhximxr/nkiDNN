#!/usr/bin/env bash
# cross_half_fm 최종 측정: 컴파일(검증 포함) 뒤 90 s 쉬고 kbench(device 모드, --profile). 세 커널 경로도 같은 방식.
set -u
export NEURON_RT_VISIBLE_CORES=${NEURON_RT_VISIBLE_CORES:-0}
R=~/nkidnn/remote
O=~/nkidnn/out/cross_half
for spec in "4096 1 85.90 34.36 17.18" "8192 2 171.80 68.72 34.36"; do
  set -- $spec; T=$1; B=$2; G=$3; GP=$4; GA=$5
  bash $R/run.sh $R/19_cross_half_check.py --mode device --tokens $T --batch $B --blocks 13 --tag _final 2>&1 | grep -E "FUSED|rror"
  sleep ${REST:-90}
  echo "== fused T=$T B=$B"
  bash $R/run.sh $R/kbench.py $O/art_T${T}_B${B}_final_fused/kernel.neff --gflop $G --cores 2 --iters 50 --profile 2>&1 | grep -v nrtpy > $O/bench_final_T${T}_B${B}_fused.json
  grep -E '"device_ms_(mean|min|max|std)"|pct_of_peak|ideal_ms|tensor_engine_active_time_percent|vector_engine_active_time_percent|scalar_engine_active_time_percent|gpsimd_engine_active_time_percent|throttle_avg_util_limit_nc4|throttle_activity_1_active_time_nc4|mfu_estimated_percent"' $O/bench_final_T${T}_B${B}_fused.json
  for k in "front $GP" "attn $GA" "back $GP"; do
    set -- $k
    sleep 30
    echo "== three-kernel $1 T=$T B=$B"
    bash $R/run.sh $R/kbench.py $O/art_T${T}_B${B}_val_three_$1/kernel.neff --gflop $2 --cores 2 --iters 50 2>&1 | grep -v nrtpy > $O/bench_final_T${T}_B${B}_three_$1.json
    grep -E '"device_ms_(mean|min)"|pct_of_peak' $O/bench_final_T${T}_B${B}_three_$1.json
  done
done
