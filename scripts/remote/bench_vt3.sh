#!/usr/bin/env bash
# V-T3 칩 확인을 차례로 돈다. 인스턴스에서 잠금 래퍼 밖에서 부른다(호출마다 스스로 corerun.sh를 건다).
#
#   NKIDNN_SRC=~/nkidnn/bench/src NKIDNN_COMMIT=<커밋> bash ~/nkidnn/bench/remote/bench_vt3.sh <golden 이름> [코어(기본 0)] \
#       [단계 ...(기본 save golden moss edges wrong compare)]
#
# 일반 잠금 호출 하나가 10분 안에 끝나게 묶음을 조각으로 나눈다(nkidnn/bench/__main__.py의 잠금 래퍼 규칙):
#   save    gate anima --mode chip --part k/12 --golden-save <이름>   Anima 형상, 출력 해시를 golden/<이름>에 기록
#   golden  gate anima --mode chip --part k/12 --golden <이름>        다시 돌려 바이트 대조(결정성), golden_only 변형 포함
#   moss    gate moss --mode chip --filter <문제>                      MOSS 형상, todo 목록. 문제 하나씩 부른다(MOSS
#           형상은 크다: 2026-12-08 칩에서 attn G 24, 8192^2 하나가 torch 분모 대조 포함 568초. 호스트의 fp64 기준과
#           모사만 8192^2 40초, 12377^2 90초). 분모 대조는 첫 호출에서만 하고 나머지는 --torch-check none. 잠금 안의
#           명령을 timeout MOSS_CAP초(기본 570)로 묶어 호출 하나가 10분을 넘지 않게 한다(넘으면 rc 124).
#           MOSS_SKIP(이미 돈 문제), MOSS_HOLD(부르지 않을 문제): 정규형 앞부분, 공백으로 나눈다.
#   edges   gate edges --mode chip --part k/4                          fp32 잔차 줄과 갱신항 판정
#   wrong   gate wrong --mode chip --part k/2
#   compare compare --suite anima --mode chip                         save와 golden의 기록 대조(칩 불필요)
# 조각마다 종료 코드를 출력하고 끝에 모은다(조각 규칙: 0 또는 5면 통과, nkidnn/bench/gate.py "종료 코드").
# 결과 기록: $NKIDNN_BENCH_OUT(기본 ~/nkidnn/out/bench).
set -u
GOLD="${1:?golden name}"
CORE="${2:-0}"
shift 2 2>/dev/null || shift $#
STAGES="${*:-save golden moss edges wrong compare}"
SRC="${NKIDNN_SRC:?set NKIDNN_SRC}"
B="$(cd "$(dirname "$0")" && pwd)/bench.py"
RUN="$HOME/nkidnn/remote/run.sh"
CR="$HOME/nkidnn/remote/corerun.sh"
MOSS_HOLD="${MOSS_HOLD:-}"
MOSS_SKIP="${MOSS_SKIP:-}"
MOSS_CAP="${MOSS_CAP:-570}"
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

has() { [[ " $STAGES " == *" $1 "* ]]; }

if has save; then
    for k in $(seq 1 12); do
        call "anima-save-$k/12" "$CORE" bash "$RUN" "$B" gate anima --mode chip --part "$k/12" --golden-save "$GOLD"
    done
fi
if has golden; then
    for k in $(seq 1 12); do
        call "anima-golden-$k/12" "$CORE" bash "$RUN" "$B" gate anima --mode chip --part "$k/12" --golden "$GOLD"
    done
fi
if has moss; then
    first=1
    while read -r prob; do
        skip=0
        for h in $MOSS_SKIP; do [[ "$prob" == "$h"* ]] && skip=1; done
        if [ "$skip" = 1 ]; then
            echo "== moss skip (already run): $prob"
            continue
        fi
        for h in $MOSS_HOLD; do [[ "$prob" == "$h"* ]] && skip=1; done
        if [ "$skip" = 1 ]; then
            echo "== moss hold: $prob"
            rcs+=("moss-hold")
            continue
        fi
        tc=(--torch-check none)
        [ "$first" = 1 ] && tc=()
        first=0
        call "moss ${prob%%,seed*}" "$CORE" timeout "$MOSS_CAP" bash "$RUN" "$B" gate moss --mode chip --filter "$prob" \
            "${tc[@]}"
    done < <(NKIDNN_SRC="$SRC" bash "$RUN" "$B" list moss 2>/dev/null | awk '/^ *[0-9]+ / {print $2}')
fi
if has edges; then
    for k in $(seq 1 4); do
        call "edges-$k/4" "$CORE" bash "$RUN" "$B" gate edges --mode chip --part "$k/4"
    done
fi
if has wrong; then
    for k in $(seq 1 2); do
        call "wrong-$k/2" "$CORE" bash "$RUN" "$B" gate wrong --mode chip --part "$k/2"
    done
fi
if has compare; then
    echo "== compare"
    NKIDNN_SRC="$SRC" bash "$RUN" "$B" compare --suite anima --mode chip 2>&1 | grep -v Warning
fi
echo "== summary: ${rcs[*]}"
