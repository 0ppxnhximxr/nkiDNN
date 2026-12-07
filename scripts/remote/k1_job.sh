#!/usr/bin/env bash
# K1 칩 확인을 차례로 건다(트랙 실행자가 trn2.sh job으로 부른다). 일반 잠금 호출은 모두 구성 하나씩이다.
#   bash k1_job.sh bytecmp <목록> <태그>:<트리> ...      바이트 대조(k1_chip.sh)
#   bash k1_job.sh rms <트리> <구성>...                  RMS 경로 칩 확인(구성·변형 하나 = 잠금 호출 하나)
#   bash k1_job.sh time <태그,태그,...> [filter]          고치기 전·뒤 NEFF 시간(--perf 한 번)
set -u
here=$(dirname "$(readlink -f "$0")")
out=~/nkidnn/out/k1-common
core=${K1_CORE:-0}
cmd=$1
shift
case "$cmd" in
bytecmp)
    which=$1
    shift
    bash "$here/k1_chip.sh" "$out/bytecmp" "$which" "$@"
    ;;
rms)
    src=$1
    shift
    for c in "$@"; do
        for v in base mean eps100; do
            NKIDNN_SRC=$src bash ~/nkidnn/remote/corerun.sh "$core" bash ~/nkidnn/remote/run.sh "$here/k1_rms_check.py" \
                --mode chip "$c" --variants "$v" --out "$out/rms_chip.jsonl"
        done
    done
    ;;
time)
    tags=$1
    filt=${2:-}
    bash ~/nkidnn/remote/corerun.sh --perf "$core" bash ~/nkidnn/remote/run.sh "$here/k1_time.py" --dir "$out/bytecmp" \
        --tags "$tags" ${filt:+--filter "$filt"} --out "$out/time.jsonl"
    ;;
*)
    echo "unknown command $cmd" >&2
    exit 2
    ;;
esac
