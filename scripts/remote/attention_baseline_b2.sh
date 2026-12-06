#!/usr/bin/env bash
# 내장 SDPA(nkilib 커널 치환)의 배치 2 기준선을 셀프·크로스 어텐션 크기에서 잰다. 인스턴스에서 실행한다.
#   NEURON_RT_VISIBLE_CORES=1 bash ~/nkidnn/remote/attention_baseline_b2.sh
set -uo pipefail
cd ~
for spec in "4096 4096 sdpa_self_b2" "4096 512 sdpa_cross_b2"; do
    set -- $spec
    echo "=================== $3"
    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/07_sdpa_baseline.py --tokens "$1" --keys "$2" --batch 2 \
        --out ~/nkidnn/out/art/"$3" 2>&1 | grep -E '"gflop"|rel_l2'
    neff=$(ls -S ~/nkidnn/out/art/"$3"/*/*/*.neff | head -1)
    mkdir -p ~/nkidnn/out/art/"$3"_prof
    cp "$neff" ~/nkidnn/out/art/"$3"_prof/kernel.neff
    gflop=$(python3 -c "print(round(4 * 2 * 16 * $1 * $2 * 128 / 1e9, 2))")
    bash ~/nkidnn/remote/attention_bench.sh ~/nkidnn/out/art/"$3"_prof "$3" "$gflop" 20 > ~/nkidnn/out/art/"$3"_prof/bench.log 2>&1
    grep -E 'device_ms_m|pct_of_peak|mfu_estimated_percent"|throttle_avg_util_limit_nc0|engine_active_time_percent"' ~/nkidnn/out/art/"$3"_prof/bench.log
done
