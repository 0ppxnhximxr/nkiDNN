#!/usr/bin/env bash
# K3-T4 출력 바이트 대조: 같은 seed의 입력으로 고치기 전 NEFF(b*)와 고친 NEFF(f*)를 한 번씩 돌려 출력 sha를 비교한다.
#   bash ~/nkidnn/ffn-long/remote2/ffn_long_outs.sh <고친 루트> <고치기 전 루트> <코어> [seed]
set -uo pipefail
ROOT=$1
BASE_ROOT=$2
CORE=${3:-0}
SEED=${4:-7}
R=$(cd "$(dirname "$0")" && pwd)
# 입력 만들기(타일 배치 도우미)만 쓴다. 두 트리에서 같은 함수다.
export NKIDNN_SRC=$HOME/nkidnn/ffn-long/v1/src
bash ~/nkidnn/remote/corerun.sh "$CORE" bash ~/nkidnn/remote/run.sh "$R/ffn_long.py" outs --seed "$SEED" --root "$ROOT" \
  f4096 f8192 f10240 f11264 f16512 f20480 2>&1 | grep "^OUTS\|Error"
bash ~/nkidnn/remote/corerun.sh "$CORE" bash ~/nkidnn/remote/run.sh "$R/ffn_long.py" outs --seed "$SEED" --root "$BASE_ROOT" \
  b4096 b8192 b10240 b11264 b16512 b20480 2>&1 | grep "^OUTS\|Error"
for t in 4096 8192 10240 11264 16512 20480; do
    bash ~/nkidnn/remote/run.sh "$R/ffn_long.py" cmp --seed "$SEED" "$BASE_ROOT/b$t" "$ROOT/f$t"
done
for t in 4096 8192 10240; do
    a=$(sha256sum "$BASE_ROOT/b$t/kernel.neff" | cut -c1-16); b=$(sha256sum "$ROOT/f$t/kernel.neff" | cut -c1-16)
    echo "NEFF b$t $a f$t $b $([ "$a" = "$b" ] && echo SAME || echo DIFF)"
done
date -u +"%F %T outs done"
