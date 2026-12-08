#!/usr/bin/env bash
# K3-T4 2라운드: 가중치 링의 읽기 수(R)와 쓰기 수(W)를 따로 움직여 문턱의 꼴을 가른다(고치기 전 커널).
#   bash ~/nkidnn/ffn-long/remote1/ffn_long_r2.sh <결과 루트> <코어>
set -uo pipefail
ROOT=$1
CORE=${2:-0}
R=$(cd "$(dirname "$0")" && pwd)
BASE=$HOME/nkidnn/ffn-long/base/src
mkdir -p "$ROOT"
date -u +"%F %T build start"
NKIDNN_SRC=$BASE bash ~/nkidnn/remote/run.sh "$R/ffn_long.py" build --root "$ROOT" -j 3 \
  "wc8_9216|T=9216,kw.w_chunk=8" "wc8_10240|T=10240,kw.w_chunk=8" "wc4_6144|T=6144,kw.w_chunk=4" \
  "wc24_11264|T=11264,kw.w_chunk=24" "wc24_12288|T=12288,kw.w_chunk=24" \
  "bD2k_17408|D=2048,T=17408" "bD2k_20480|D=2048,T=20480" "wc4_4096|T=4096,kw.w_chunk=4"
date -u +"%F %T build done"
dirs=()
for n in wc8_9216 wc8_10240 wc4_6144 wc4_4096 wc24_11264 wc24_12288 bD2k_17408 bD2k_20480; do
    [ -f "$ROOT/$n/kernel.neff" ] && dirs+=("$ROOT/$n")
done
bash ~/nkidnn/remote/corerun.sh "$CORE" bash ~/nkidnn/remote/run.sh "$R/act_table_probe.py" bench "${dirs[@]}" --iters 10 \
  2>&1 | grep "^== \|error"
date -u +"%F %T all done"
