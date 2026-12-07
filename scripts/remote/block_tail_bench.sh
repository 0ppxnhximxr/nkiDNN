#!/usr/bin/env bash
# block_tail_fm 측정: 검증 겸 컴파일(실제 입력, 블록 BLK) -> REST초 쉬고 kbench(device 모드, --profile) -> 프로파일 분석.
#   SPECS="T:B:GFLOP:last ..." (last는 0/1), TAG=_이름, SET="--set k=v ...", REST=90, PROF=1
# 연산량(모델 행렬곱, D=F=2048, H=8192, N=512): 토큰당 121.6 MFLOP(마지막 블록 판 96.47).
#   4096:1:498.1:0  4096:1:395.1:1  8192:2:996.2:0  3952:1:480.6:0
set -u
export NEURON_RT_VISIBLE_CORES=${NEURON_RT_VISIBLE_CORES:-0}
R=~/nkidnn/remote
O=~/nkidnn/out/block_tail
TAG=${TAG:-_b}
for spec in ${SPECS:-4096:1:498.1:0}; do
  IFS=: read -r T B G LAST <<< "$spec"
  ext=""; var=fused; sfx=""
  if [ "$LAST" = 1 ]; then ext="--last"; var=fused_last; sfx="_last"; fi
  bash $R/run.sh $R/block_tail_check.py --mode device --tokens $T --batch $B --blocks ${BLK:-13} --no-attn $ext \
      --tag $TAG ${SET:-} 2>&1 | grep -E "FUSED|rror|NOTE|compiled"
  art=$O/art_T${T}_B${B}${sfx}${TAG}_${var}
  sleep ${REST:-90}
  echo "== T=$T B=$B last=$LAST tag=$TAG"
  out=$O/bench_T${T}_B${B}${sfx}${TAG}.json
  bash $R/run.sh $R/kbench.py $art/kernel.neff --gflop $G --cores 2 --iters ${ITERS:-30} --profile 2>&1 | grep -v nrtpy > $out
  grep -E '"device_ms_(mean|min)"|pct_of_peak|tensor_engine_active_time_percent|vector_engine_active_time_percent|scalar_engine_active_time_percent|gpsimd_engine_active_time_percent|throttle_avg_util_limit_nc4|throttle_activity_1_active_time_nc4|mfu_estimated_percent"' $out
  if [ "${PROF:-1}" = 1 ]; then
    bash $R/block_tail_ingest.sh $art bt_T${T}_B${B}${sfx}${TAG} 0 ${NTOP:-10}
  fi
done
