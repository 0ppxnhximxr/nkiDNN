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
# 측정은 "지금 돌고 있는" 일반 작업(코어마다 많아야 하나)이 끝나면 바로 돈다. 코어 줄에 서 있기만 한 일반 작업은
# 칩 잠금을 쥐지 않으므로 측정을 막지 않는다. 그래서 측정은 다른 코어의 부하가 없는 칩에서 돌고(같은 die의 부하는
# 스로틀을 건다), 측정이 기다리는 시간은 일반 작업 하나의 길이로 묶인다.
# 일반 작업 하나를 짧게(10분 안쪽으로) 나누면 측정이 기다리는 시간과 다른 작업이 멈추는 시간이 함께 준다.
#
#   NKIDNN_SRC=~/nkidnn/<트랙>/src bash ~/nkidnn/remote/corerun.sh 1 bash ~/nkidnn/remote/run.sh <스크립트> [인자]
#
# 잠금 순서(서로 기다리다 멈추지 않게):
#   일반: 코어 잠금 -> 문 -> 칩 잠금(공유). 문이나 칩 잠금을 바로 못 잡으면 코어 잠금을 놓고 다시 줄을 선다.
#         코어를 쥔 채로 칩을 기다리지 않으므로, 칩을 독점한 측정과 서로 기다리는 일이 없다.
#   측정: 문 -> 칩 잠금(독점). 코어 잠금은 잡지 않는다(칩을 독점하면 도는 일반 작업이 없다).
#
# 호스트 CPU: 잠금은 칩만 비운다. 다른 작업의 컴파일은 측정 중에도 호스트 CPU를 쓴다(부하 평균 30~50이던 때가 있다).
# 그래서 측정은 물리 코어 둘(기본 CPU 0,1,6,7)을 따로 쓴다. 측정이 도는 동안 이 사용자의 다른 프로세스는 나머지 CPU로
# 옮기고(taskset. 새로 뜨는 프로세스도 10초마다 옮긴다), 측정이 끝나면 되돌린다. 멈추는 프로세스는 없다.
#
# 환경 변수: NKIDNN_PERF_REST(마지막 일반 작업이 끝난 뒤 쉬는 초, 기본 90), NKIDNN_PERF_PERIOD(창 주기 초, 기본 1800),
# NKIDNN_PERF_WINDOW(창 길이 초, 기본 600), NKIDNN_PERF_NOW=1(창을 기다리지 않는다), NKIDNN_LOCK_DIR(잠금 폴더),
# NKIDNN_PERF_CPUS(측정이 쓸 CPU 목록, 기본 "0,1,6,7". 빈 값이면 CPU를 나누지 않는다),
# NKIDNN_OTHER_CPUS(그동안 다른 프로세스가 쓸 CPU 목록, 기본 "2-5,8-11"),
# NKIDNN_PERF_PGREP(옮길 프로세스를 이 pgrep -f 패턴으로 좁힌다. 시험용).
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
perf_cpus="${NKIDNN_PERF_CPUS-0,1,6,7}"
other_cpus="${NKIDNN_OTHER_CPUS:-2-5,8-11}"
n_cpu="$(nproc --all)"
all_cpus="0-$(( n_cpu - 1 ))"
watcher=""

# CPU 목록("0,1,6-7") -> taskset -p가 찍는 16진 마스크
cpu_mask() {
    local m=0 part a b c
    for part in ${1//,/ }; do
        a="${part%%-*}"; b="${part##*-}"
        for c in $(seq "$a" "$b"); do m=$(( m | (1 << c) )); done
    done
    printf '%x' "$m"
}

user_pids() {
    if [ -n "${NKIDNN_PERF_PGREP:-}" ]; then
        pgrep -u "$(id -u)" -f "$NKIDNN_PERF_PGREP" || true
    else
        pgrep -u "$(id -u)" || true
    fi
}

# 마스크가 from인 이 사용자의 프로세스를 to 목록으로 옮긴다. 측정 명령의 프로세스(마스크가 측정용)는 건드리지 않는다.
move_cpus() {
    local from="$1" to="$2" p cur
    for p in $(user_pids); do
        cur="$(taskset -p "$p" 2>/dev/null | awk '{print $NF}')" || continue
        if [ "$cur" = "$from" ]; then
            taskset -a -p -c "$to" "$p" >/dev/null 2>&1 || true
        fi
    done
}

reserve_cpus() {
    [ -n "$perf_cpus" ] || return 0
    local full; full="$(cpu_mask "$all_cpus")"
    move_cpus "$full" "$other_cpus"
    # 측정 중에 새로 뜬 프로세스도 옮긴다.
    ( while :; do sleep 10; move_cpus "$full" "$other_cpus"; done ) &
    watcher=$!
}

release_cpus() {
    [ -n "$perf_cpus" ] || return 0
    if [ -n "$watcher" ]; then kill "$watcher" 2>/dev/null || true; wait "$watcher" 2>/dev/null || true; fi
    move_cpus "$(cpu_mask "$other_cpus")" "$all_cpus"
}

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
        if [ "${reserved:-0}" = 1 ]; then release_cpus; fi
        rm -f "$marker"
    elif [ "${held:-0}" = 1 ]; then
        date +%s > "$locks/last_normal"
    fi
}
trap cleanup EXIT

core_lock() {
    # 코어 잠금은 번호 순서로 잡는다(구간끼리 서로 기다리다 멈추지 않게).
    local fd=20 c
    for c in $(seq "$first" "$last"); do
        eval "exec $fd>\"$locks/core$c.lock\""
        flock -x "$fd"
        fd=$((fd + 1))
    done
}

core_unlock() {
    local fd=20 c
    for c in $(seq "$first" "$last"); do
        eval "exec $fd>&-"
        fd=$((fd + 1))
    done
}

if [ "$perf" = 1 ]; then
    if [ "${NKIDNN_PERF_NOW:-0}" != 1 ]; then
        until in_window; do sleep 5; done
    fi
    : > "$marker"
    # 문(gate): 칩 잠금을 얻을 때까지만 쥔다. 측정이 기다리는 동안 새 일반 작업이 칩 잠금을 먼저 잡지 못한다.
    exec 7>"$locks/gate.lock"
    flock -x 7
    exec 8>"$locks/chip.lock"
    flock -x 8
    flock -u 7
    exec 7>&-
    held=1
    reserved=1
    reserve_cpus
    # 마지막 일반 작업이 끝난 때부터 rest초가 지나야 잰다. 측정끼리는 이어서 돈다.
    t_last=0
    [ -s "$locks/last_normal" ] && t_last="$(cat "$locks/last_normal")"
    wait_s=$(( t_last + rest - $(date +%s) ))
    if [ "$wait_s" -gt 0 ]; then
        sleep "$wait_s"
    fi
else
    while :; do
        while perf_pending; do sleep 5; done
        core_lock
        # 코어를 쥔 채로 칩을 오래 기다리지 않는다. 문이나 칩 잠금이 바로 안 잡히면(측정이 줄을 섰거나 도는 중)
        # 코어를 놓고 다시 줄을 선다.
        exec 7>"$locks/gate.lock"
        if flock -w 2 -x 7; then
            exec 8>"$locks/chip.lock"
            if flock -w 2 -s 8; then
                flock -u 7
                exec 7>&-
                break
            fi
            exec 8>&-
            flock -u 7
        fi
        exec 7>&-
        core_unlock
        sleep 3
    done
    held=1
fi

export NEURON_RT_VISIBLE_CORES="$cores"
set +e
if [ "$perf" = 1 ] && [ -n "$perf_cpus" ]; then
    taskset -c "$perf_cpus" "$@"
else
    "$@"
fi
rc=$?
set -e
exit "$rc"
