#!/usr/bin/env bash
# T-T6 확정 측정 묶음. --perf 잠금 하나 안에서(칩 독점, 측정 창) 차례로 잰다. 인스턴스에서:
#   bash ~/nkidnn/remote/corerun.sh --perf 2 bash ~/nkidnn/te/remote/te_t6_perf.sh [gdn NEFF 이름]
# 1) 전체 통과: 같은 실행기에서 GDN 경로(ours, nkilib)를 번갈아, 버킷 128·512·2048·4096 (te_time.py --gdn both)
# 2) GDN 핵심 커널: 우리 NEFF(핵심만, 앞뒤 단계와 conv까지)와 nkilib gdn_cte NEFF를 번갈아 nrtpy device로
#    (gdn_bench.sh), 프로파일 포함
set -uo pipefail
NAME="${1:-gdn}"
FUSED="${2:-fused_conv_S4096_lnexp}"
export NKIDNN_SRC=~/nkidnn/te/src
R=~/nkidnn/remote/run.sh
echo "=== te_time --gdn both"
bash $R ~/nkidnn/te/remote/te_time.py --gdn both --buckets 128,512,2048,4096 --reps 5 --rounds 2 --tag _t6_perf
echo "=== gdn_bench $NAME vs cte"
bash ~/nkidnn/te/remote/gdn_bench.sh ~/nkidnn/out/te/gdn S4096_real --profile "$NAME" "$FUSED" cte
