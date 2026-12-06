#!/usr/bin/env bash
# LNC=1(물리 코어 하나)에서 attention_fm을 검증하고 잰다. 논리 코어 3(LNC=2)의 물리 코어 6만 쓴다.
#   bash ~/nkidnn/remote/attention_lnc1.sh
set -uo pipefail
export NEURON_LOGICAL_NC_CONFIG=1 NEURON_RT_VISIBLE_CORES=6 NOBENCH=1
bash ~/nkidnn/remote/attention_runs.sh "lnc1_s|--heads 3 --tq 300 --tk 200" "lnc1_self|--heads 16 --tq 4096 --tk 4096" "lnc1_cross|--heads 16 --tq 4096 --tk 512"
for n in lnc1_self lnc1_cross; do
    [ -f ~/nkidnn/out/art/$n/kernel.neff ] || continue
    g=$([ $n = lnc1_self ] && echo 137.44 || echo 17.18)
    echo "== $n"
    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/kbench.py ~/nkidnn/out/art/$n/kernel.neff --gflop $g --cores 1 --iters 20 2>&1 \
        | grep -E 'device_ms|pct_of_peak'
done
