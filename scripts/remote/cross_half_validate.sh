#!/usr/bin/env bash
# cross_half_fm 최종 검증(칩). 논리 코어 0에서 실제 활성값과 경계 shape, 세 커널 경로 비교, 일부러 틀린 변형.
#   bash ~/nkidnn/remote/cross_half_validate.sh [추가 --set 인자...]
# 결과 JSON은 ~/nkidnn/out/cross_half/check_device_*_val*.json 에 남는다.
set -u
export NEURON_RT_VISIBLE_CORES=${NEURON_RT_VISIBLE_CORES:-0}
R=~/nkidnn/remote/19_cross_half_check.py
run() { bash ~/nkidnn/remote/run.sh $R --mode device --f32 "$@" 2>&1 | grep -v nrtpy | grep -E "FUSED|THREE|fused vs|wrong|all_pass|rror" ; }
echo "== 실제 활성값 T=4096 B=1 (블록 0/13/27), 세 커널 비교, 틀린 변형"
run --tokens 4096 --batch 1 --three --wrong --tag _val "$@"
echo "== 실제 활성값 T=8192 B=2 (블록 0/13/27), 세 커널 비교, 틀린 변형"
run --tokens 8192 --batch 2 --three --wrong --tag _val "$@"
echo "== 경계: T=1000 B=2(샘플 경계가 블록 안), context 300(부분 key 타일)"
run --tokens 1000 --batch 2 --ctx 300 --three --tag _val "$@"
echo "== 경계: T=600 B=1, context 77"
run --tokens 600 --batch 1 --ctx 77 --blocks 13 --tag _val "$@"
echo "== 작은 모델: D=1024, 8 head(dh 128), context 77, T=1000 B=2"
run --tokens 1000 --batch 2 --synthetic 1024,1024,128,77 --three --tag _val "$@"
echo "== 작은 모델: D=1024, 16 head(dh 64), context 600(key 단계 둘), T=1100 B=2"
run --tokens 1100 --batch 2 --synthetic 1024,1024,64,600 --tag _val "$@"
