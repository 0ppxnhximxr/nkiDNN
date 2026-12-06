#!/usr/bin/env bash
# gemm_fm 정확성 묶음을 칩에서 돌린다. 줄마다 PASS/FAIL과 상대 L2를 낸다.
# EXPECT_FAIL 줄은 일부러 틀린 변형(K 타일 하나 빼먹기)이라 FAIL이어야 검사가 동작하는 것이다.
#   NEURON_RT_VISIBLE_CORES=2 NEURON_LOGICAL_NC_CONFIG=2 bash ~/nkidnn/remote/gemm_devcheck.sh
set -u
R="bash $HOME/nkidnn/remote/run.sh $HOME/nkidnn/remote/gemm_run.py --no-bench"
run() {
    local expect="$1"; shift
    local tag="dc_$RANDOM"
    out=$(flock /tmp/gemm_core2.lock $R --tag "$tag" "$@" 2>&1)
    echo "$out" | python3 -c "
import json, sys
t = sys.stdin.read()
try:
    r = json.loads(t[t.find('{'):])
    c = r['check']
    ok = 'PASS' if c['pass'] else 'FAIL'
    print(('EXPECT_FAIL ' if '$expect' == 'fail' else '') + ok, round(c['rel_l2'], 5), c['d_in'], c['d_out'], c['tokens'], 'bias' if c['bias'] else '', c['opts'], 'lnc=' + c['lnc'])
except Exception:
    print('ERROR', t[-800:])
"
    rm -rf "$HOME/nkidnn/out/art/$tag"
}
run pass --d-in 256 --d-out 384 --tokens 1300
run pass --d-in 256 --d-out 384 --tokens 1300 --bias
run pass --d-in 320 --d-out 200 --tokens 77 --bias
run pass --d-in 128 --d-out 128 --tokens 1
run fail --d-in 256 --d-out 384 --tokens 1300 --skip-k 1
run pass --d-in 2048 --d-out 2048 --tokens 4096 --bias
run pass --d-in 2048 --d-out 2048 --tokens 4096 --opt w_layout=tiles
run fail --d-in 2048 --d-out 2048 --tokens 4096 --skip-k 5
run pass --d-in 2048 --d-out 2048 --tokens 3952 --bias
run pass --d-in 8192 --d-out 2048 --tokens 1300 --bias
run pass --d-in 2048 --d-out 8192 --tokens 2600
