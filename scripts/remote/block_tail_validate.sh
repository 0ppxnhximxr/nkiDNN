#!/usr/bin/env bash
# block_tail_fm 실제 입력 검증(칩): 블록 0/13/27(27은 마지막 블록 판, fp32 출력도), 네 커널 경로와 직접 비교,
# 일부러 틀린 변형, q/k/v로 FP32 SDPA를 돌린 셀프 어텐션 출력 오차까지.
set -u
export NEURON_RT_VISIBLE_CORES=${NEURON_RT_VISIBLE_CORES:-0}
R=~/nkidnn/remote/block_tail_check.py
f() { grep -v nrtpy | grep -E "FUSED|FOUR|fused vs|wrong|fp32 out|rror|NOTE|all_pass" | cut -c1-500; }
echo "== T=8192 B=2 blocks 0,13,27 (+ wrong variants on block 0)"
bash ~/nkidnn/remote/run.sh $R --mode device --tokens 8192 --batch 2 --blocks 0,13,27 --four --wrong --f32 --tag _val 2>&1 | f
echo "== T=4096 B=1 blocks 0,13,27"
bash ~/nkidnn/remote/run.sh $R --mode device --tokens 4096 --batch 1 --blocks 0,13,27 --four --f32 --tag _val 2>&1 | f
