#!/usr/bin/env bash
# T-T6 실행기 검증: 잠금 래퍼(논리 코어 2)로 te_check.py를 부른다. 인스턴스에서:
#   bash ~/nkidnn/te/remote/te_t6_check.sh <full|wrong|bucket|layers> [추가 인자]
# 각 호출은 따로 잠금을 잡는다(일반 호출 하나 10분 안).
set -uo pipefail
cmd="$1"; shift
export NKIDNN_SRC=~/nkidnn/te/src
bash ~/nkidnn/remote/corerun.sh 2 bash ~/nkidnn/remote/run.sh ~/nkidnn/te/remote/te_check.py "$cmd" "$@"
