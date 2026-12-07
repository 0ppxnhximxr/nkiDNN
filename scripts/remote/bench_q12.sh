#!/usr/bin/env bash
# 스펙 Q12: 추적 캐시가 트랙별 소스 사본을 따로 다루는가. 인스턴스에서 잠금 래퍼 안에서 돈다.
#
#   NKIDNN_SRC=~/nkidnn/bench/src bash ~/nkidnn/remote/corerun.sh 0 bash ~/nkidnn/bench/remote/bench_q12.sh
#
# 같은 커널(같은 내용의 소스)을 두 경로(NKIDNN_SRC와 그 사본 <NKIDNN_SRC>_q12)에서 eager 호출로 한 번씩 부른다.
# 추적 캐시는 새 폴더(NKI_TRACE_CACHE_URL)만 쓰게 해서 공유 캐시와 섞지 않는다. 순서:
#   A: 원본 경로(처음, 캐시 없음)  B: 원본 경로(다시)  C: 사본 경로(처음)  D: 사본 경로(다시)
# 단계마다 새 프로세스다. 단계별 걸린 시간, 추적 캐시 로그의 hit/miss 줄, 끝난 뒤 캐시 목록을 출력한다.
set -euo pipefail

SRC="${NKIDNN_SRC:?set NKIDNN_SRC}"
SRC="$(cd "$SRC" && pwd)"
COPY="${SRC}_q12"
OUT="${NKIDNN_Q12_OUT:-$HOME/nkidnn/out/bench/q12}"
PROB="${NKIDNN_Q12_PROBLEM:-gemm:D=256,O=384,T=600}"
rm -rf "$OUT" "$COPY"
mkdir -p "$OUT"
cp -r "$SRC" "$COPY"
find "$COPY" -name __pycache__ -prune -exec rm -rf {} +
export NKI_TRACE_CACHE_URL="$OUT/trace_cache"
export NKI_TRACE_CACHE_VERBOSE=1
export NKI_ENABLE_TRACE_CACHE=1
BENCH="$(dirname "$0")/bench.py"

step() {
    local name="$1" src="$2"
    local t0 t1
    t0=$(date +%s%N)
    NKIDNN_SRC="$src" bash "$HOME/nkidnn/remote/run.sh" "$BENCH" run "$PROB" --mode chip --no-record \
        > "$OUT/$name.log" 2>&1 || true
    t1=$(date +%s%N)
    echo "$name src=$src wall=$(( (t1 - t0) / 1000000 )) ms"
    grep -iE "trace.?cache|cache (hit|miss)|PASS|FAIL|ERROR" "$OUT/$name.log" | grep -v Warning | head -8 | sed 's/^/    /'
}

step A_src "$SRC"
step B_src "$SRC"
step C_copy "$COPY"
step D_copy "$COPY"
echo "== trace cache list ($NKI_TRACE_CACHE_URL)"
bash "$HOME/nkidnn/remote/run.sh" -m nki.compiler._trace_cache list 2>&1 | grep -v Warning | head -40
