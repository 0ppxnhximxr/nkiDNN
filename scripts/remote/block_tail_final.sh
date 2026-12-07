#!/usr/bin/env bash
# block_tail_fm 최종 측정: shape마다 컴파일(실제 입력 블록 13 검증 포함) -> 90 s 쉼 -> kbench(device 모드, --profile)
# -> 프로파일 분석. 앞 두 shape는 네 커널 경로(attn_back, cross_half, ffn_half, attn_front)도 같은 방식으로 잰다.
#   spec = T:B:GFLOP:last[:back:cross:ffn:front GFLOP]
set -u
export NEURON_RT_VISIBLE_CORES=${NEURON_RT_VISIBLE_CORES:-0}
R=~/nkidnn/remote
O=~/nkidnn/out/block_tail
TAG=${TAG:-_final}
KEYS='"device_ms_(mean|min)"|pct_of_peak|tensor_engine_active_time_percent|vector_engine_active_time_percent|scalar_engine_active_time_percent|gpsimd_engine_active_time_percent|throttle_avg_util_limit_nc4|throttle_activity_1_active_time_nc4|mfu_estimated_percent'
for spec in ${SPECS:-4096:1:498.1:0:34.36:85.90:274.9:103.1 8192:2:996.2:0:68.72:171.8:549.8:206.2 4096:1:395.1:1 3952:1:480.6:0}; do
  IFS=: read -r T B G LAST GB GC GF GN <<< "$spec"
  ext=""; var=fused; sfx=""; four=""
  if [ "$LAST" = 1 ]; then ext="--last"; var=fused_last; sfx="_last"; fi
  if [ -n "${GB:-}" ]; then four="--four"; fi
  bash $R/run.sh $R/block_tail_check.py --mode device --tokens $T --batch $B --blocks 13 --no-attn $ext $four \
      --tag $TAG ${SET:-} 2>&1 | grep -E "FUSED|FOUR|fused vs|rror|NOTE"
  art=$O/art_T${T}_B${B}${sfx}${TAG}
  sleep ${REST:-90}
  echo "== fused T=$T B=$B last=$LAST"
  out=$O/bench_T${T}_B${B}${sfx}${TAG}.json
  bash $R/run.sh $R/kbench.py ${art}_${var}/kernel.neff --gflop $G --cores 2 --iters ${ITERS:-50} --profile 2>&1 \
      | grep -v nrtpy > $out
  grep -E "$KEYS" $out
  bash $R/block_tail_ingest.sh ${art}_${var} bt_T${T}_B${B}${sfx}${TAG} 0 ${NTOP:-8}
  if [ -n "$four" ]; then
    for k in back:$GB cross:$GC ffn:$GF front:$GN; do
      IFS=: read -r nm g <<< "$k"
      sleep 30
      echo "== four-kernel $nm T=$T B=$B"
      bash $R/run.sh $R/kbench.py ${art}_four_${nm}/kernel.neff --gflop $g --cores 2 --iters ${ITERS:-50} 2>&1 \
          | grep -v nrtpy > $O/bench_T${T}_B${B}${TAG}_four_${nm}.json
      grep -E '"device_ms_(mean|min)"|pct_of_peak' $O/bench_T${T}_B${B}${TAG}_four_${nm}.json
    done
  fi
done
