#!/usr/bin/env bash
# T-T5a 확정 측정. --perf 잠금 하나 안에서(칩 독점, 측정 창) 잰다. 인스턴스에서:
#   bash ~/nkidnn/remote/corerun.sh --perf 2 bash ~/nkidnn/te/remote/te_t5a_perf.sh
# 같은 실행기(같은 올린 가중치)에서 층 입력 RMSNorm + 투영 경로를 번갈아(fused, compiler, ...) 잰다.
# 버킷 128·512·2048·4096, GDN은 우리 커널.
set -uo pipefail
export NKIDNN_SRC=~/nkidnn/te/src
R=~/nkidnn/remote/run.sh
echo "=== te_time --proj both"
bash $R ~/nkidnn/te/remote/te_time.py --proj both --gdn ours --buckets 128,512,2048,4096 --reps 5 --rounds 2 \
    --tag _t5a_perf
