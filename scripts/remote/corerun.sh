#!/usr/bin/env bash
# 여러 작업이 Trn2의 논리 코어를 차례로 쓰게 하는 잠금 래퍼. 인스턴스에서 실행한다.
#
#   corerun.sh <코어> <명령...>          정확성 확인·컴파일용. 그 코어를 독점하고, 칩 잠금은 여럿이 같이 쥔다.
#   corerun.sh --perf <코어> <명령...>   성능 측정용. 칩 전체를 독점하고, 칩이 쉰 뒤(기본 90초)에 실행한다.
#
# <코어>는 논리 코어 번호 하나("1")나 이어진 구간("0-2")이다. NEURON_RT_VISIBLE_CORES로 그대로 넘긴다.
# 같은 코어를 쓰려는 작업은 줄을 선다(잠금 없이 겹치면 "cores busy, ret=-16"으로 죽는다).
#
# 성능 측정은 창에서만 시작한다. 창은 30분마다 10분씩 열린다(매시 0~10분, 30~40분). 창 밖에서 부른 --perf는
# 다음 창까지 기다린다. 창에서 --perf가 줄을 서면 새 일반 작업은 그 측정들이 끝날 때까지 시작하지 않는다.
# 돌고 있던 일반 작업이 모두 끝나면 측정들이 차례로 돈다. 그래서 측정은 다른 코어의 부하가 없는 칩에서 돌고
# (같은 die의 부하는 스로틀을 건다), 일반 작업이 멈추는 것은 30분에 한 번으로 묶인다.
# 일반 작업 하나를 짧게(10분 안쪽으로) 나누면 측정이 기다리는 시간과 다른 작업이 멈추는 시간이 함께 준다.
#
#   NKIDNN_SRC=~/nkidnn/<트랙>/src bash ~/nkidnn/remote/corerun.sh 1 bash ~/nkidnn/remote/run.sh <스크립트> [인자]
#
# 환경 변수: NKIDNN_PERF_REST(마지막 일반 작업이 끝난 뒤 쉬는 초, 기본 90), NKIDNN_PERF_PERIOD(창 주기 초, 기본 1800),
# NKIDNN_PERF_WINDOW(창 길이 초, 기본 600), NKIDNN_PERF_NOW=1(창을 기다리지 않는다), NKIDNN_LOCK_DIR(잠금 폴더).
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
period="${NKIDNN_PERF_PERIOD:-1800}"
window="${NKIDNN_PERF_WINDOW:-600}"
rest="${NKIDNN_PERF_REST:-90}"
marker="$locks/perf.$$.q"

in_window() {
    [ $(( $(date +%s) % period )) -lt "$window" ]
}

# 줄 선 성능 측정이 있는가. 죽은 프로세스가 남긴 표시는 지운다.
perf_pending() {
    local f pid
    for f in "$locks"/perf.*.q; do
        [ -e "$f" ] || continue
        pid="${f##*/perf.}"
        pid="${pid%.q}"
        if kill -0 "$pid" 2>/dev/null; then
            return 0
        fi
        rm -f "$f"
    done
    return 1
}

cleanup() {
    if [ "$perf" = 1 ]; then
        rm -f "$marker"
    elif [ "${held:-0}" = 1 ]; then
        date +%s > "$locks/last_normal"
    fi
}
trap cleanup EXIT

if [ "$perf" = 1 ]; then
    if [ "${NKIDNN_PERF_NOW:-0}" != 1 ]; then
        until in_window; do sleep 5; done
    fi
    : > "$marker"
else
    while perf_pending; do sleep 5; done
fi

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
held=1

# 코어 잠금은 번호 순서로 잡는다(구간끼리 서로 기다리다 멈추지 않게).
fd=20
for c in $(seq "$first" "$last"); do
    eval "exec $fd>\"$locks/core$c.lock\""
    flock -x "$fd"
    fd=$((fd + 1))
done

if [ "$perf" = 1 ]; then
    # 마지막 일반 작업이 끝난 때부터 rest초가 지나야 잰다. 측정끼리는 이어서 돈다.
    t_last=0
    [ -s "$locks/last_normal" ] && t_last="$(cat "$locks/last_normal")"
    wait_s=$(( t_last + rest - $(date +%s) ))
    if [ "$wait_s" -gt 0 ]; then
        sleep "$wait_s"
    fi
fi

export NEURON_RT_VISIBLE_CORES="$cores"
set +e
"$@"
rc=$?
set -e
exit "$rc"
