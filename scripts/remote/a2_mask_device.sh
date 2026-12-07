#!/usr/bin/env bash
# K2-T1 키 마스크 칩 판정(정확성). 칩 잠금을 짧게 쥐도록 나눈다(일반 corerun 호출 하나는 10분 안에):
#   1) 경우마다 기준값(fp64, BF16 모사, torch BF16)을 칩 잠금 밖에서 만들어 캐시에 둔다(--refs-only).
#   2) (경우, 경로, 마스크)마다 corerun 호출 하나. none 호출이 정확한 길이 커널과 마스크 없는 출력을 캐시에 남기고,
#      bias·vcol 호출이 그것을 읽는다(그래서 none을 먼저 돈다). 틀린 변형 ones는 같은 NEFF(마스크 입력만 다름),
#      tail은 mask_tail이 달라 다시 컴파일하므로 c1·c5에서만 한다(시뮬레이터는 전부).
#   3) 마스크 없는 경로의 비트 동일(main의 attention2.py 사본 BASE와 대조)은 구성마다 호출 하나.
#   NKIDNN_SRC=~/nkidnn/k2-attn/src bash ~/nkidnn/k2-attn/remote/a2_mask_device.sh [경우[:경로] ... | base]
# 결과: ~/nkidnn/out/k2-attn/device/<이름>.log, 판정 JSONL ~/nkidnn/out/k2-attn/device.jsonl,
# NEFF ~/nkidnn/out/k2-attn/neff/<경우>/<마스크>_<경로>/kernel.neff(시간 비교 a2_mask_time.py가 쓴다). CORE(기본 1).
set -uo pipefail
: "${NKIDNN_SRC:?set NKIDNN_SRC}"
R=$(dirname "$(readlink -f "$0")")
OUT=${OUT:-$HOME/nkidnn/out/k2-attn}
BASE=${BASE:-$HOME/nkidnn/k2-attn/base/attention2.py}
CORE=${CORE:-1}
CACHE=$OUT/cache
mkdir -p "$OUT/device" "$CACHE"
probe() {   # 이름, corerun 여부(1/0), 탐침 인자...
    local name=$1 chip=$2; shift 2
    local t0
    t0=$(date +%s)
    if [ "$chip" = 1 ]; then
        bash ~/nkidnn/remote/corerun.sh "$CORE" bash ~/nkidnn/remote/run.sh "$R/a2_mask_probe.py" --mode device \
            "$@" > "$OUT/device/$name.log" 2>&1
    else
        bash ~/nkidnn/remote/run.sh "$R/a2_mask_probe.py" --mode device "$@" > "$OUT/device/$name.log" 2>&1
    fi
    echo "$name exit=$? $(( $(date +%s) - t0 ))s $(tail -1 "$OUT/device/$name.log")"
}
declare -A PATHS=([c1]="fast general" [c2]=fast [c3]=fast [c4]="fast general" [c5]=fast [t1]=fast [t2]=fast
                  [adv]=general [adv100]=general [ones]="fast general")
items=("$@")
[ ${#items[@]} -eq 0 ] && items=(c1 c2 c3 c4 c5 t1 t2 adv adv100 ones base)
for it in "${items[@]}"; do
    if [ "$it" = base ]; then
        for cfg in self cross gen moss check; do
            probe "base_$cfg" 1 --case base --base-file "$BASE" --heads 16 --base-cfg "$cfg" --art "$OUT/neff/base" \
                --out "$OUT/device.jsonl"
        done
        continue
    fi
    c=${it%%:*}
    paths=${PATHS[$c]}
    [ "$it" != "$c" ] && paths=${it#*:}
    probe "${c}_refs" 0 --case "$c" --refs-only --cache "$CACHE"
    wrong="--wrong ones"
    [ "$c" = c1 ] || [ "$c" = c5 ] && wrong="--wrong ones,tail"
    [ "$c" = ones ] && wrong=""
    # head 24, key 128 한 타일(t1)에서는 기본 n_kv(3)가 마스크와 무관하게 "K/V buffer reuse" assert다(main도 같다). 6으로.
    kw=""
    [ "$c" = t1 ] && kw="--kw n_kv=6"
    for path in $paths; do
        for m in none bias vcol; do
            w=$wrong
            [ "$m" = none ] && w=""
            probe "${c}_${path}_$m" 1 --case "$c" --path "$path" --mask "$m" $w $kw --cache "$CACHE" \
                --art "$OUT/neff/$c" --out "$OUT/device.jsonl"
        done
    done
done
