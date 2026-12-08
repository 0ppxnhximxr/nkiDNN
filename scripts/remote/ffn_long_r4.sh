#!/usr/bin/env bash
# K3-T4 4라운드: 다른 꼴에서도 고친 판이 문턱을 넘는 곳만 나누고 제 속도를 내는지(고치기 전/후, 일반 잠금 시간).
#   bash ~/nkidnn/ffn-long/remote2/ffn_long_r4.sh <결과 루트> <코어>
set -uo pipefail
ROOT=$1
CORE=${2:-0}
R=$(cd "$(dirname "$0")" && pwd)
BASE=$HOME/nkidnn/ffn-long/base/src
V1=$HOME/nkidnn/ffn-long/v1/src
mkdir -p "$ROOT"
date -u +"%F %T build start"
NKIDNN_SRC=$BASE bash ~/nkidnn/remote/run.sh "$R/ffn_long.py" build --root "$ROOT" -j 2 \
  "b_te8192|D=4096,H=12288,T=8192,act=swiglu,mod=0" "b_te4224|D=4096,H=12288,T=4224,act=swiglu,mod=0"
NKIDNN_SRC=$V1 bash ~/nkidnn/remote/run.sh "$R/ffn_long.py" build --root "$ROOT" -j 3 \
  "f_te8192|D=4096,H=12288,T=8192,act=swiglu,mod=0" "f_te4224|D=4096,H=12288,T=4224,act=swiglu,mod=0" \
  "f_H4k_21504|H=4096,T=21504" "f_D2k_20480|D=2048,T=20480" "f_bf16_16512|T=16512,res=bf16" \
  "f_B2_11264|T=11264,B=2"
date -u +"%F %T build done"
dirs=()
for n in b_te8192 f_te8192 b_te4224 f_te4224 f_H4k_21504 f_D2k_20480 f_bf16_16512 f_B2_11264; do
    [ -f "$ROOT/$n/kernel.neff" ] && dirs+=("$ROOT/$n")
done
bash ~/nkidnn/remote/corerun.sh "$CORE" bash ~/nkidnn/remote/run.sh "$R/act_table_probe.py" bench "${dirs[@]}" --iters 10 \
  2>&1 | grep "^== \|error"
date -u +"%F %T all done"
