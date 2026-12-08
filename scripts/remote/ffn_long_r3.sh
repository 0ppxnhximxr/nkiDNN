#!/usr/bin/env bash
# K3-T4 3라운드(고친 판 v1): 컴파일(코어 안 씀) -> 출력 바이트 대조(고치기 전 NEFF와 같은 seed) -> 일반 잠금 시간.
#   bash ~/nkidnn/ffn-long/remote2/ffn_long_r3.sh <결과 루트> <고치기 전 결과 루트(r1)> <코어>
# 변이 noseg(구간 나누기를 끈 판)의 NEFF도 만들어 시간을 잰다(절벽이 다시 보여야 한다).
set -uo pipefail
ROOT=$1
BASE_ROOT=$2
CORE=${3:-0}
R=$(cd "$(dirname "$0")" && pwd)
V1=$HOME/nkidnn/ffn-long/v1/src
MUT=$HOME/nkidnn/ffn-long/mut_noseg/src
mkdir -p "$ROOT"
date -u +"%F %T build start"
NKIDNN_SRC=$V1 bash ~/nkidnn/remote/run.sh "$R/ffn_long.py" build --root "$ROOT" -j 3 \
  "f4096|T=4096" "f8192|T=8192" "f10240|T=10240" "f11264|T=11264" "f16512|T=16512" "f20480|T=20480"
NKIDNN_SRC=$MUT bash ~/nkidnn/remote/run.sh "$R/ffn_long.py" build --root "$ROOT" -j 2 \
  "m_noseg_11264|T=11264" "m_noseg_16512|T=16512"
date -u +"%F %T build done"
# 출력 바이트 대조는 ffn_long_outs.sh(같은 seed로 고치기 전 b*와 고친 f*).
bash "$R/ffn_long_outs.sh" "$ROOT" "$BASE_ROOT" "$CORE"
dirs=()
for n in f4096 f8192 f10240 f11264 f16512 f20480 m_noseg_11264 m_noseg_16512; do
    [ -f "$ROOT/$n/kernel.neff" ] && dirs+=("$ROOT/$n")
done
bash ~/nkidnn/remote/corerun.sh "$CORE" bash ~/nkidnn/remote/run.sh "$R/act_table_probe.py" bench "${dirs[@]}" --iters 10 \
  2>&1 | grep "^== \|error"
date -u +"%F %T all done"
