#!/usr/bin/env bash
# V-T2 칩 확인을 차례로 돈다. 인스턴스에서 잠금 래퍼 밖에서 부른다(호출마다 스스로 corerun.sh를 건다).
#
#   NKIDNN_SRC=~/nkidnn/bench/src bash ~/nkidnn/bench/remote/bench_vt2.sh [코어(기본 0)]
#
# 일반 잠금 호출 하나가 10분 안에 끝나게 묶음을 조각으로 나눈다(nkidnn/bench/__main__.py의 잠금 래퍼 규칙):
#   1) gate edges --mode chip --part k/4 (k = 1..4)       칩 정확성, LNC 2 사례(LNC 1은 SKIP), 분모 대조 포함
#   2) gate wrong --mode chip                             틀린 변형이 칩에서도 걸러지는가
#   3) gate known --mode perf --prepare --part k/4        NEFF 만들기와 검증(nki.execute, 독점 아님)
#   4) corerun.sh --perf: gate known --mode perf          알려진 시간 재현(측정 창에서 칩 독점, 90초 쉼)
# 조각마다 종료 코드를 출력하고 끝에 모은다. 결과 기록: $NKIDNN_BENCH_OUT(기본 ~/nkidnn/out/bench)/results.jsonl.
set -u
CORE="${1:-0}"
SRC="${NKIDNN_SRC:?set NKIDNN_SRC}"
B="$(dirname "$0")/bench.py"
RUN="$HOME/nkidnn/remote/run.sh"
CR="$HOME/nkidnn/remote/corerun.sh"
rcs=()

call() {
    local tag="$1"
    shift
    echo "== $tag  $(date -u +%H:%M:%S)"
    NKIDNN_SRC="$SRC" bash "$CR" "$@" 2>&1 | grep -v -E "Warning|warnings.warn|_warn_trace_cache_once|Interpreting as bytes"
    local rc=${PIPESTATUS[0]}
    echo "== $tag rc=$rc  $(date -u +%H:%M:%S)"
    rcs+=("$tag=$rc")
}

for k in 1 2 3 4; do
    call "edges-$k/4" "$CORE" bash "$RUN" "$B" gate edges --mode chip --part "$k/4"
done
call "wrong" "$CORE" bash "$RUN" "$B" gate wrong --mode chip
for k in 1 2 3 4; do
    call "known-prepare-$k/4" "$CORE" bash "$RUN" "$B" gate known --mode perf --prepare --part "$k/4"
done
call "known-perf" --perf "$CORE" bash "$RUN" "$B" gate known --mode perf
echo "== summary: ${rcs[*]}"
