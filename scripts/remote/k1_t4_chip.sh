#!/usr/bin/env bash
# K1-T4 칩 확인: 예전 NaN이던 cross_half_fm 구성(bench edges의 xfail 5줄)과 짧은 단계 구성을 bench chip 모드로 판정한다.
# 구성 하나 = 잠금 래퍼 호출 하나.   bash k1_t4_chip.sh <소스 트리> [문제 ...]   (문제를 주지 않으면 아래 목록)
# LNC 1 구성은 칩 전체를 독점하는 corerun.sh --perf 안에서만 돌린다. LNC 1의 코어 번호는 물리 코어라서(코어 0 = 물리 코어 0,
# LNC 2의 논리 코어 3에 속한다) 논리 코어 잠금(corerun.sh 0)으로는 그 물리 코어를 지키지 못한다. K1_SKIP_LNC1=1이면 뺀다.
set -u
src=$1
shift
out=~/nkidnn/out/k1-common/t4_chip.jsonl
core=${K1_CORE:-0}
if [ "$#" -gt 0 ]; then
    probs=("$@")
else
    probs=(
        "cross:D=256,F=256,N=512,L=600,B=1,out=fp32"
        "cross:D=256,F=256,N=512,L=4173,B=1,out=fp32,lnc=1"
        "cross:D=512,F=256,N=512,L=600,B=1,out=fp32"
        "cross:D=512,N=512,L=256,B=1,lnc=1"
        "cross:D=512,N=512,L=512,B=1"
        "cross:D=256,F=128,N=512,L=1100,B=2,out=fp32"
        "cross:D=512,F=256,N=512,L=1100,B=1,res=fp32,out=fp32"
        "cross:D=512,N=512,L=300,B=2,out=fp32"
        "cross:D=512,F=256,N=512,L=600,B=1,out=fp32,apply_lag=20,epi_lag=6,rms_lag=5,evac_lag=3"
    )
fi
for prob in "${probs[@]}"; do
    lnc=2
    lock=("$core")
    case $prob in *lnc=1*) lnc=1 ;; esac
    if [ "$lnc" = 1 ]; then
        if [ "${K1_SKIP_LNC1:-0}" = 1 ]; then
            echo "skip (LNC 1): $prob"
            continue
        fi
        lock=(--perf "$core")
    fi
    NEURON_LOGICAL_NC_CONFIG=$lnc PYTHONPATH=$src bash ~/nkidnn/remote/corerun.sh "${lock[@]}" bash ~/nkidnn/remote/run.sh \
        -m nkidnn.bench run "$prob" --mode chip --out "$out"
done
echo "k1_t4_chip done"
