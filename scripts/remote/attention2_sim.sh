#!/usr/bin/env bash
# attention2_fm 시뮬레이터 검증 묶음(작은 크기, 경계 shape, 일반 경로, 틀린 변형). 인스턴스에서(칩을 쓰지 않는다).
#   bash ~/nkidnn/remote/attention2_sim.sh
set -uo pipefail
run() {
    lnc="$1"; shift
    echo "=== LNC=$lnc $*"
    NEURON_LOGICAL_NC_CONFIG=$lnc timeout 1200 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/29_attention2_check.py --mode sim "$@" 2>&1 \
        | grep -E '"(rel_l2|torch_bf16_rel_l2|a2_ratio_to_torch_bf16|den_check|den_rel_err_max|pass|a2_vs_fm_rel_l2|finite)"|Error|error' | tr -d ' \n'
    echo
}
run 1 --heads 3 --tq 300 --tk 200 --check --ref-fm
run 1 --heads 3 --tq 300 --tk 200 --score-max none --check --ref-fm
run 1 --heads 2 --tq 1100 --tk 1500 --check --ref-fm
run 2 --heads 3 --tq 700 --tk 645 --check --ref-fm
run 2 --heads 3 --tq 700 --tk 645 --score-max none --ref-fm
run 1 --heads 2 --tq 513 --tk 129 --v-layout feature --ref-fm
run 1 --heads 2 --tq 384 --tk 640 --case adversarial --score-max none --ref-fm
run 1 --heads 2 --dh 64 --tq 600 --tk 700 --ref-fm
run 1 --heads 2 --tq 1024 --tk 2048 --kw kblock=4 --kw gp_cols=0 --ref-fm
run 1 --heads 3 --tq 300 --tk 200 --wrong scale
run 1 --heads 3 --tq 300 --tk 1000 --wrong bias --check
