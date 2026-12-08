#!/usr/bin/env bash
# K3-T4 IR 대조(칩 안 씀): 고치기 전 트리와 고친 트리에서 ffn_glu_fm 묶음의 IR sha와 MOSS 결합 블록(block_gen_fm)의
# IR sha(장벽 검사 기록 키의 앞부분)를 뽑아 비교한다.
#   bash ~/nkidnn/ffn-long/remote2/ffn_long_ir.sh <결과 폴더> <고치기 전 src> <고친 src>
set -uo pipefail
O=$1
A=$2
B=$3
R=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$O"
date -u +"%F %T ir start"
for t in a b; do
    src=$A; [ "$t" = b ] && src=$B
    NKIDNN_SRC=$src bash ~/nkidnn/remote/run.sh "$R/ffn_glu_check.py" ir --suite sim --suite text_sim --suite chip \
        --suite text_chip --suite perf --suite long_chip --out "$O/glu_$t.jsonl" -j 3 2>&1 | grep "SUMMARY\|error\|crash"
done
bash ~/nkidnn/remote/run.sh "$R/ffn_glu_check.py" irdiff "$O/glu_a.jsonl" "$O/glu_b.jsonl" 2>&1 | tail -40
date -u +"%F %T glu ir done"
for t in a b; do
    src=$A; [ "$t" = b ] && src=$B
    # 케이스마다 한 줄(IRP 기록). 덮어써서 지난 실행의 줄이 섞이지 않게 한다.
    NKIDNN_SRC=$src bash ~/nkidnn/remote/run.sh "$R/k1_ir_key_probe.py" run moss:4224 moss:8192 moss:8793 anima:1:bf16 \
        --reps 1 2>&1 | grep '"rep": ' > "$O/block_$t.jsonl"
    python3 -c "
import json,sys
for l in open(sys.argv[1]):
    d=json.loads(l)
    print('$t', d.get('case'), (d.get('sha') or '')[:16], d.get('trace_s'), d.get('error','')[:200])" "$O/block_$t.jsonl"
done
python3 - "$O/block_a.jsonl" "$O/block_b.jsonl" <<'EOF'
import json, sys
a = {json.loads(l)["case"]: json.loads(l).get("sha") for l in open(sys.argv[1])}
b = {json.loads(l)["case"]: json.loads(l).get("sha") for l in open(sys.argv[2])}
for k in a:
    print("BLOCKIR", k, "SAME" if a[k] and a[k] == b.get(k) else "DIFF", (a[k] or "")[:16], (b.get(k) or "")[:16])
EOF
date -u +"%F %T all done"
