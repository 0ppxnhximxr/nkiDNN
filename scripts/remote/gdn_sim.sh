#!/usr/bin/env bash
# gdn 커널 시뮬레이터 검증 묶음. WSL에서 저장소 루트 기준으로:  bash scripts/remote/gdn_sim.sh
# 핵심(gdn_chunk_fm): 케이스 전부를 LNC 1·2로, 묶음 크기 3(마지막 묶음이 덜 찬다)으로, 틀린 변형(코어당 묶음이 둘인
# grp2 포함). 인자 경계(guards): 코어당 묶음이 하나인 구성의 깊은 엇갈림과 d_k ≠ d_v가 "통과 또는 assert"인지.
# 앞뒤 단계까지(gdn_fused_fm): 케이스 전부를 rstd 두 방식으로, 틀린 변형.
#
# fsim·fchip의 conv 경우(fconv, fconv_d64, fchip --conv)는 회귀 필수다. 청크 경계 conv를 한 토큰 덜 읽는 변형은
# 실행기 게이트(te_check full, 1.5 × C16)를 통과하고 fconv 대조만 잡는다(T-T6 리뷰어 측정 rel 0.065, fwrong의
# conv_halo_one_short). conv 경로를 고친 뒤에는 이 경우들을 빼고 돌리지 않는다.
set -uo pipefail
cd "$(dirname "$0")/../.."
run() { NEURON_LOGICAL_NC_CONFIG=$1 OMP_NUM_THREADS=1 bash scripts/sim.sh scripts/remote/gdn_check.py "${@:2}"; }
echo "=== emul (NumPy, 커널과 같은 계산 순서)"
run 1 emul
for lnc in 1 2; do
    echo "=== LNC=$lnc sim --cases all"
    run $lnc sim --cases all
done
echo "=== LNC=2 sim --hg 3"
run 2 sim --cases small,rep4,pad --hg 3
echo "=== LNC=2 sim --hg 4 --depth 1 / --hg 4 --depth 2 / --hg 1 --depth 8"
run 2 sim --cases small,pad --hg 4 --depth 1
run 2 sim --cases small,rep1 --hg 4 --depth 2
run 2 sim --cases small,rep4,long --hg 1 --depth 8
for lnc in 1 2; do
    echo "=== LNC=$lnc guards"
    run $lnc guards
done
echo "=== LNC=2 wrong"
run 2 wrong
for rstd in lnexp gpsimd; do
    echo "=== LNC=2 fsim --rstd $rstd"
    run 2 fsim --rstd $rstd
done
echo "=== LNC=1 fsim --hg 3"
run 1 fsim --cases fsmall,fpad --hg 3
echo "=== LNC=2 fwrong"
run 2 fwrong
