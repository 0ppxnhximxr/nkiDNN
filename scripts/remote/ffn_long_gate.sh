#!/usr/bin/env bash
# K3-T4 칩 정확성: 고친 트리로 long_chip 묶음, 변이 두 개(구간 경계를 틀리게 한 판, 칩에서 FAIL이어야 한다), 그다음
# 기존 chip·text_chip 묶음. 문제 하나가 잠금 호출 하나다(ffn_glu_gate.sh).
#   bash ~/nkidnn/ffn-long/remote2/ffn_long_gate.sh <코어> <결과 폴더>
set -uo pipefail
CORE=$1
O=$2
R=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$O"
export R
date -u +"%F %T gate start"
NKIDNN_SRC=$HOME/nkidnn/ffn-long/v1/src bash "$R/ffn_glu_gate.sh" "$CORE" "$O/long_chip.jsonl" long_chip
for m in stale_hn skip_block; do
    line=$(NKIDNN_SRC=$HOME/nkidnn/ffn-long/mut_$m/src bash ~/nkidnn/remote/corerun.sh "$CORE" \
           bash ~/nkidnn/remote/run.sh "$R/ffn_glu_check.py" run --mode chip --expect fail \
           "ffn_glu:D=3072,H=8192,L=11264,act=situ,ga=6.0,ua=15.0" --out "$O/mut_$m.jsonl" 2>&1 | grep "^OK \|^BAD ")
    echo "[mut $m] $line"
done
date -u +"%F %T mut done"
NKIDNN_SRC=$HOME/nkidnn/ffn-long/v1/src bash "$R/ffn_glu_gate.sh" "$CORE" "$O/chip.jsonl" chip text_chip
date -u +"%F %T all done"
