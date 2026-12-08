#!/usr/bin/env bash
# K3-T4 확정 시간(조용한 칩): 고치기 전(b*)과 고친 판(f*), 변이 noseg를 번갈아 세 바퀴(nrtpy device, 20회).
# 잠금 래퍼의 --perf 안에서 한 번에 부른다:
#   bash ~/nkidnn/remote/corerun.sh --perf 0 bash ~/nkidnn/ffn-long/remote2/ffn_long_perf.sh <고친 루트> <고치기 전 루트>
set -uo pipefail
ROOT=$1
BASE_ROOT=$2
R=$(cd "$(dirname "$0")" && pwd)
date -u +"%F %T perf start"
dirs=()
for t in 4096 8192 10240 11264 16512 20480; do
    dirs+=("$BASE_ROOT/b$t" "$ROOT/f$t")
done
dirs+=("$ROOT/m_noseg_11264" "$ROOT/m_noseg_16512")
bash ~/nkidnn/remote/run.sh "$R/act_table_probe.py" bench "${dirs[@]}" --rounds 3 --iters 20 2>&1 | grep "^== \|error"
date -u +"%F %T perf done"
