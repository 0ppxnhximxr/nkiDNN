#!/usr/bin/env bash
# 걸음을 나눈 칩 게이트(--mode neff, nkidnn/bench/staged.py). 인스턴스에서 잠금 래퍼 밖에서 부른다.
#
#   NKIDNN_SRC=<트랙 사본> NKIDNN_COMMIT=<커밋> bash ~/nkidnn/bench/remote/bench_staged.sh <묶음> [코어(기본 0)] [gate 인자 ...]
#
#   1) prep   잠금 없이: 컴파일(NEFF)만. 호스트 부하가 높아도 칩 잠금을 쥐지 않는다.
#   2) run    corerun.sh <코어> 안: NEFF 적재와 실행, 출력 저장만. 잠금 안의 명령을 timeout RUN_CAP초(기본 570)로 묶고,
#             잠금을 쥔 시간을 "== lock held <초>"로 출력한다.
#   3) judge  잠금 없이: fp64 기준, BF16 모사, torch 분모 대조, 판정, 기록. 게이트의 종료 코드는 이 걸음의 것이다.
# gate 인자(--filter, --part, --out, --torch-check, --golden-save 등)는 세 걸음에 같이 넘긴다(--golden 계열은 judge만 쓴다).
set -u
SUITE="${1:?suite}"
CORE="${2:-0}"
shift 2 2>/dev/null || shift $#
EXTRA=("$@")
SRC="${NKIDNN_SRC:?set NKIDNN_SRC}"
B="$(cd "$(dirname "$0")" && pwd)/bench.py"
RUN="$HOME/nkidnn/remote/run.sh"
CR="$HOME/nkidnn/remote/corerun.sh"
CAP="${RUN_CAP:-570}"
F="Warning|warnings.warn|_warn_trace_cache_once|Interpreting as bytes"
stage_extra=()
for a in "${EXTRA[@]}"; do
    case "$a" in --golden*|--skip-golden-only) ;; *) stage_extra+=("$a") ;; esac
done

echo "== prep  $(date -u +%H:%M:%S)"
NKIDNN_SRC="$SRC" bash "$RUN" "$B" gate "$SUITE" --mode neff --stage prep "${stage_extra[@]}" 2>&1 | grep --line-buffered -v -E "$F"
rc_prep=${PIPESTATUS[0]}
echo "== prep rc=$rc_prep  $(date -u +%H:%M:%S)"

echo "== run  $(date -u +%H:%M:%S)"
NKIDNN_SRC="$SRC" bash "$CR" "$CORE" bash -c 't0=$(date +%s); timeout "$0" "${@}"; rc=$?; echo "== lock held $(( $(date +%s) - t0 ))s"; exit $rc' \
    "$CAP" bash "$RUN" "$B" gate "$SUITE" --mode neff --stage run "${stage_extra[@]}" 2>&1 | grep --line-buffered -v -E "$F"
rc_run=${PIPESTATUS[0]}
echo "== run rc=$rc_run  $(date -u +%H:%M:%S)"

echo "== judge  $(date -u +%H:%M:%S)"
NKIDNN_SRC="$SRC" bash "$RUN" "$B" gate "$SUITE" --mode neff --stage judge "${EXTRA[@]}" 2>&1 | grep --line-buffered -v -E "$F"
rc_judge=${PIPESTATUS[0]}
echo "== judge rc=$rc_judge  $(date -u +%H:%M:%S)"
echo "== summary: prep=$rc_prep run=$rc_run judge=$rc_judge"
exit "$rc_judge"
