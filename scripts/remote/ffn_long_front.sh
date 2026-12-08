#!/usr/bin/env bash
# K3-T4 4번: MOSS 꼴 앞단(q·k·v)과 뒷단이 긴 길이에서 같은 절벽을 보이는지(고치기 전 트리 = main). 일반 잠금 시간(참고값).
#   bash ~/nkidnn/ffn-long/remote2/ffn_long_front.sh <코어> <결과 jsonl> [src]
set -uo pipefail
CORE=$1
OUT=$2
SRC=${3:-$HOME/nkidnn/ffn-long/base/src}
R=$(cd "$(dirname "$0")" && pwd)
export NKIDNN_SRC=$SRC
date -u +"%F %T front start"
for p in "front:D=3072,L=10240,B=1,norm=rms,res=fp32" "front:D=3072,L=16512,B=1,norm=rms,res=fp32" \
         "front:D=3072,L=20480,B=1,norm=rms,res=fp32" "back:D=3072,L=16512,B=1,res=fp32,out=fp32" \
         "back:D=3072,L=20480,B=1,res=fp32,out=fp32"; do
    bash ~/nkidnn/remote/corerun.sh "$CORE" bash ~/nkidnn/remote/run.sh "$R/bench.py" run "$p" --mode perf --prepare \
        --out "$OUT" 2>&1 | tail -2 | cut -c1-300
    bash ~/nkidnn/remote/corerun.sh "$CORE" bash ~/nkidnn/remote/run.sh "$R/bench.py" run "$p" --mode perf --iters 10 \
        --rounds 2 --out "$OUT" 2>&1 | tail -2 | cut -c1-400
done
date -u +"%F %T all done"
