#!/usr/bin/env bash
# K1-T4 칩 확인: 예전 NaN이던 cross_half_fm 구성(bench edges의 xfail 5줄)과 짧은 단계 구성을 bench chip 모드로 판정한다.
# 구성 하나 = 잠금 래퍼 호출 하나.   bash k1_t4_chip.sh <소스 트리> [문제 ...]   (문제를 주지 않으면 아래 목록)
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
    case $prob in *lnc=1*) lnc=1 ;; esac
    NEURON_LOGICAL_NC_CONFIG=$lnc PYTHONPATH=$src bash ~/nkidnn/remote/corerun.sh "$core" bash ~/nkidnn/remote/run.sh \
        -m nkidnn.bench run "$prob" --mode chip --out "$out"
done
echo "k1_t4_chip done"
