#!/usr/bin/env bash
# 여러 작업이 Trn2의 논리 코어를 차례로 쓰게 하는 잠금 래퍼. 인스턴스에서 실행한다.
#
#   corerun.sh <코어> <명령...>          정확성 확인·컴파일용. 그 코어를 독점하고, 칩 잠금은 여럿이 같이 쥔다.
#   corerun.sh --perf <코어> <명령...>   성능 측정용. 칩 전체를 독점하고, 쉰 뒤(기본 90초)에 실행한다.
#
# <코어>는 논리 코어 번호 하나("1")나 이어진 구간("0-2")이다. NEURON_RT_VISIBLE_CORES로 그대로 넘긴다.
# 같은 코어를 쓰려는 작업은 줄을 선다(잠금 없이 겹치면 "cores busy, ret=-16"으로 죽는다).
# --perf는 돌고 있는 작업이 모두 끝나기를 기다리고, 기다리는 동안 새 작업이 끼어들지 못하게 문을 잡는다.
# 그래서 --perf 안의 측정은 다른 코어의 부하가 없는 칩에서 돈다(같은 die의 부하는 스로틀을 건다).
#
#   NKIDNN_SRC=~/nkidnn/<트랙>/src bash ~/nkidnn/remote/corerun.sh 1 bash ~/nkidnn/remote/run.sh <스크립트> [인자]
#
# 환경 변수: NKIDNN_PERF_REST(--perf에서 쉬는 초, 기본 90), NKIDNN_LOCK_DIR(잠금 파일 폴더).
set -euo pipefail

perf=0
if [ "${1:-}" = "--perf" ]; then
    perf=1
    shift
fi
if [ "$#" -lt 2 ]; then
    echo "usage: corerun.sh [--perf] <core|a-b> <command...>" >&2
    exit 2
fi
cores="$1"
shift
if ! [[ "$cores" =~ ^[0-9]+(-[0-9]+)?$ ]]; then
    echo "corerun.sh: bad core spec '$cores'" >&2
    exit 2
fi
first="${cores%%-*}"
last="${cores##*-}"
if [ "$first" -gt "$last" ]; then
    echo "corerun.sh: bad core range '$cores'" >&2
    exit 2
fi

locks="${NKIDNN_LOCK_DIR:-$HOME/nkidnn/locks}"
mkdir -p "$locks"

# 문(gate): 칩 잠금을 얻을 때까지만 쥔다. --perf가 기다리는 동안 새 작업이 먼저 들어가지 못한다.
exec 7>"$locks/gate.lock"
flock -x 7
exec 8>"$locks/chip.lock"
if [ "$perf" = 1 ]; then
    flock -x 8
else
    flock -s 8
fi
flock -u 7
exec 7>&-

# 코어 잠금은 번호 순서로 잡는다(구간끼리 서로 기다리다 멈추지 않게).
fd=20
for c in $(seq "$first" "$last"); do
    eval "exec $fd>\"$locks/core$c.lock\""
    flock -x "$fd"
    fd=$((fd + 1))
done

if [ "$perf" = 1 ]; then
    sleep "${NKIDNN_PERF_REST:-90}"
fi

export NEURON_RT_VISIBLE_CORES="$cores"
"$@"
