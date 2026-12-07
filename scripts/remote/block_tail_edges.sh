#!/usr/bin/env bash
# block_tail_fm 경계 shape 검증(시뮬레이터: 합성 입력, 칩: 실제 입력과 합성 입력). MODES="sim device"
#   - 블록 안 샘플 경계, 512의 배수가 아닌 T(코어당 마지막 부분 블록), 512가 아닌 context(부분 key 타일)
#   - 작은 모델(D=1024), head_dim 64, 마지막 블록 판(블록 27, fp32 출력), 일부러 틀린 변형
set -u
export NEURON_RT_VISIBLE_CORES=${NEURON_RT_VISIBLE_CORES:-0}
R=~/nkidnn/remote/block_tail_check.py
for mode in ${MODES:-sim device}; do
  run() { bash ~/nkidnn/remote/run.sh $R --mode $mode --no-attn --four "$@" 2>&1 | grep -v nrtpy | grep -E "FUSED|FOUR|fused vs|wrong|fp32 out|rror|NOTE|all_pass" ; }
  if [ "$mode" = sim ]; then
    echo "== [sim] D=512 F=512 H=2048 dh128 N77, T=1000 B=2(샘플 경계가 블록 안), tok_block 128(블록 여럿)"
    run --synthetic 512,512,2048,128,77 --tokens 1000 --batch 2 --set tok_block=128 --wrong --tag _edge
    echo "== [sim] dh 64, N=300(부분 key 타일, 묶음 둘), T=1100 B=2"
    run --synthetic 512,512,2048,64,300 --tokens 1100 --batch 2 --set tok_block=128 --tag _edge
    echo "== [sim] 마지막 블록 판, fp32 출력"
    run --synthetic 512,512,2048,128,77 --tokens 1000 --batch 2 --set tok_block=128 --last --f32 --tag _edge
    echo "== [sim] D=256, T=600 B=1(LN 통계 타일 2개)"
    bash ~/nkidnn/remote/run.sh $R --mode sim --no-attn --synthetic 256,256,1024,128,77 --tokens 600 --batch 1 \
        --set tok_block=128 --tag _edge 2>&1 | grep -E "FUSED|all_pass"
  else
    echo "== [device] 실제 입력 블록 13, T=1000 B=2, context 300"
    run --tokens 1000 --batch 2 --ctx 300 --blocks 13 --wrong --tag _edge
    echo "== [device] 실제 입력 블록 0, T=3952 B=1(512의 배수 아님), context 77"
    run --tokens 3952 --batch 1 --ctx 77 --blocks 0 --tag _edge
    echo "== [device] 실제 입력 블록 27(마지막 블록 판), T=1000 B=2, fp32 출력"
    run --tokens 1000 --batch 2 --blocks 27 --f32 --tag _edge
    echo "== [device] 작은 모델 D=1024 F=1024 H=4096 dh128 N77, T=1000 B=2"
    run --synthetic 1024,1024,4096,128,77 --tokens 1000 --batch 2 --tag _edge
    echo "== [device] D=1024, dh 64, N=600, T=1100 B=2"
    run --synthetic 1024,1024,4096,64,600 --tokens 1100 --batch 2 --tag _edge
  fi
done
