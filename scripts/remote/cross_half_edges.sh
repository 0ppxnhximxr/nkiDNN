#!/usr/bin/env bash
# cross_half_fm 경계 shape 칩 검증(시뮬레이터 먼저, 그다음 칩).
set -u
export NEURON_RT_VISIBLE_CORES=${NEURON_RT_VISIBLE_CORES:-0}
R=~/nkidnn/remote/19_cross_half_check.py
for mode in ${MODES:-sim device}; do
  run() { bash ~/nkidnn/remote/run.sh $R --mode $mode --f32 "$@" 2>&1 | grep -v nrtpy | grep -E "FUSED|THREE|fused vs|wrong|rror|offset" ; }
  echo "== [$mode] T=1000 B=2(샘플 경계가 블록 안, 16의 배수 아님), context 300(부분 key 타일)"
  run --tokens 1000 --batch 2 --ctx 300 --three --tag _edge "$@"
  echo "== [$mode] T=600 B=1, context 77"
  run --tokens 600 --batch 1 --ctx 77 --blocks 13 --tag _edge "$@"
  echo "== [$mode] 작은 모델 D=1024, 8 head(dh 128), context 77, T=1000 B=2"
  run --tokens 1000 --batch 2 --synthetic 1024,1024,128,77 --three --tag _edge "$@"
  echo "== [$mode] 작은 모델 D=1024, 16 head(dh 64), context 600(key 단계 둘), T=1100 B=2"
  run --tokens 1100 --batch 2 --synthetic 1024,1024,64,600 --tag _edge "$@"
done
