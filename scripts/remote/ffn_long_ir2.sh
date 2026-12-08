#!/usr/bin/env bash
# K3-T4: 최종 트리(주석·문서만 바꾼 판)의 IR이 칩에서 검증한 트리(v1)와 같은지(칩 안 씀).
#   bash ~/nkidnn/ffn-long/remote2/ffn_long_ir2.sh <IR 결과 폴더(ffn_long_ir.sh의 것)> <최종 src>
set -uo pipefail
O=$1
SRC=$2
R=$(cd "$(dirname "$0")" && pwd)
NKIDNN_SRC=$SRC bash ~/nkidnn/remote/run.sh "$R/ffn_glu_check.py" ir --suite sim --suite text_sim --suite chip \
    --suite text_chip --suite perf --suite long_chip --out "$O/glu_c.jsonl" -j 3 2>&1 | grep "SUMMARY\|error\|crash"
bash ~/nkidnn/remote/run.sh "$R/ffn_glu_check.py" irdiff "$O/glu_b.jsonl" "$O/glu_c.jsonl" 2>&1 | tail -3
NKIDNN_SRC=$SRC bash ~/nkidnn/remote/run.sh "$R/k1_ir_key_probe.py" run moss:4224 --reps 1 2>&1 | grep -o '"sha": "[0-9a-f]\{16\}'
date -u +"%F %T all done"
