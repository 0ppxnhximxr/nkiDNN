#!/usr/bin/env bash
# K1 바이트 대조를 칩에서 돌린다. 구성 하나 = 잠금 래퍼(corerun.sh) 호출 하나라 호출마다 10분 안에 끝난다.
# 구성마다 트리를 번갈아 돌리므로(구성 순서 바깥) 앞 구성부터 바로 비교할 수 있다. 이미 기록된 (트리, 구성)은 건너뛴다.
#
#   bash k1_chip.sh <결과 폴더> <목록: chip | anima | 구성 이름> <태그>:<소스 트리> [<태그>:<소스 트리> ...]
#   python k1_bytecmp.py diff <결과 폴더>/<태그1>.jsonl <결과 폴더>/<태그2>.jsonl
# 환경: K1_CORE(논리 코어, 기본 0).
set -u
dir=$1
which=$2
shift 2
here=$(dirname "$(readlink -f "$0")")
core=${K1_CORE:-0}
mkdir -p "$dir"
first_src=${1#*:}
cases=$(mktemp)
NKIDNN_SRC=$first_src bash ~/nkidnn/remote/run.sh "$here/k1_bytecmp.py" list $which > "$cases"
while IFS= read -r c; do
    for spec in "$@"; do
        tag=${spec%%:*}
        src=${spec#*:}
        if [ -f "$dir/$tag.jsonl" ] && grep -qF "\"case\": \"$c\"" "$dir/$tag.jsonl"; then
            continue
        fi
        NKIDNN_SRC=$src bash ~/nkidnn/remote/corerun.sh "$core" bash ~/nkidnn/remote/run.sh "$here/k1_bytecmp.py" run "$c" \
            --tag "$tag" --dir "$dir"
    done
done < "$cases"
rm -f "$cases"
echo "k1_chip done"
