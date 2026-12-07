#!/usr/bin/env bash
# ffn_glu_fm 칩 게이트: 묶음의 문제마다 잠금 래퍼 호출 하나(호출 하나가 10분 안에 끝난다). 인스턴스에서 실행한다.
#   bash ~/nkidnn/k3-glu/remote/ffn_glu_gate.sh <코어> <결과 jsonl> <묶음>...     (예: 3 .../gate.jsonl chip text_chip)
# 끝에 묶음별 "SUMMARY 맞음/전체"를 낸다. 소스는 NKIDNN_SRC(기본 ~/nkidnn/k3-glu/src).
set -uo pipefail
core=$1
out=$2
shift 2
R=${R:-$HOME/nkidnn/k3-glu/remote}
export NKIDNN_SRC=${NKIDNN_SRC:-$HOME/nkidnn/k3-glu/src}
for suite in "$@"; do
    n=$(python3 -c "import sys; sys.path.insert(0, '$R'); import ffn_glu_check as c; print(len(c.SUITES['$suite']))")
    ok=0
    for i in $(seq 0 $((n - 1))); do
        line=$(bash ~/nkidnn/remote/corerun.sh "$core" bash ~/nkidnn/remote/run.sh "$R/ffn_glu_check.py" run \
               --suite "$suite" --mode chip --index "$i" --out "$out" 2>&1 | grep "^OK \|^BAD ")
        echo "[$suite $i] $line"
        case "$line" in OK*) ok=$((ok + 1)) ;; esac
    done
    echo "SUMMARY $suite $ok/$n as expected"
done
