#!/usr/bin/env bash
# source해서 쓴다. wait_quiet [최대 초]: 다른 프로세스가 /dev/neuron0을 잡고 있지 않을 때까지 기다린 뒤 QUIET초(기본 90)
# 더 쉬고, 그동안에도 조용했으면 돌아온다. 칩 전체 전력 스로틀이 다른 작업(다른 코어)에도 걸리기 때문이다.
_neuron_busy() {
    local p
    for p in $(pgrep -f python); do
        if ls -l /proc/$p/fd 2>/dev/null | grep -q neuron; then return 0; fi
    done
    return 1
}
wait_quiet() {
    local maxs=${1:-1800} t=0
    while :; do
        if ! _neuron_busy; then
            sleep "${QUIET:-90}"
            if ! _neuron_busy; then return 0; fi
        fi
        sleep 10; t=$((t + 10))
        if [ $t -ge $maxs ]; then echo "(wait_quiet: gave up after ${maxs}s)"; return 1; fi
    done
}
