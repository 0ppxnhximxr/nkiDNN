#!/usr/bin/env bash
# attention2_fm 키 마스크 칩 판정(정확성, K2-T1·T2). 칩 잠금을 짧게 쥐도록 나눈다(일반 corerun 호출 하나는 10분 안에):
#   1) 경우마다 기준값(fp64, BF16 모사, torch BF16)을 칩 잠금 밖에서 만들어 캐시에 둔다(--refs-only).
#   2) (경우, 경로, 마스크)마다 corerun 호출 하나. none 호출이 정확한 길이 커널과 마스크 없는 출력을 캐시에 남기고,
#      mask 호출이 그것을 읽는다(그래서 none을 먼저 돈다). 틀린 변형 kv(계약 위반)와 ones(마스크 무시)는 같은 NEFF에
#      입력만 바꿔 nrtpy로 돌린다. tail은 mask_tail이 달라 다시 컴파일하므로 c1·c5·c1u에서만 한다(시뮬레이터는 전부).
#   3) 마스크 없는 경로의 비트 동일(main의 attention2.py 사본 BASE와 대조)은 구성마다 호출 하나.
#   b4u(샘플 넷, head 6, K2 픽서)는 두 단계로 돈다: --mode compile이 칩 잠금 밖에서 NEFF를 다 만들고, 잠금 안의
#   --mode device --prebuilt가 그 NEFF를 nrtpy로 돌린다(잠금을 쥔 동안 컴파일하지 않는다). 틀린 변형에 코드 변이
#   reuse_noreset(분모 열 재설정 분기를 지운 사본)을 넣는다.
# 빼면 안 되는 경우: adv·adv100(일반 경로의 최대값 제외와 꼬리 오프셋을 잡는 유일한 경우), b4u(분모 열 재설정 분기를
# 지나는 유일한 칩 경우. 코어마다 샘플이 둘 이상이어야 한다).
#   NKIDNN_SRC=~/nkidnn/k2-attn/src bash ~/nkidnn/k2-attn/remote/a2_mask_device.sh [경우[:경로] ... | base]
# 결과: ~/nkidnn/out/k2-attn/device/<이름>.log, 판정 JSONL ~/nkidnn/out/k2-attn/device.jsonl,
# NEFF ~/nkidnn/out/k2-attn/neff/<경우>/<마스크>_<경로>/kernel.neff(시간 비교 a2_time.py가 쓴다). CORE(기본 1).
set -uo pipefail
: "${NKIDNN_SRC:?set NKIDNN_SRC}"
R=$(dirname "$(readlink -f "$0")")
OUT=${OUT:-$HOME/nkidnn/out/k2-attn}
BASE=${BASE:-$HOME/nkidnn/k2-attn/base/attention2.py}
CORE=${CORE:-1}
CACHE=$OUT/cache
mkdir -p "$OUT/device" "$CACHE"
probe() {   # 이름, corerun 여부(1/0), 탐침 인자...(뒤에 --mode를 다시 주면 그것이 쓰인다)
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
                  [adv]=general [adv100]=general [ones]="fast general" [c1u]="fast general" [c4u]=fast [t2u]=fast
                  [b4u]="fast general")
declare -A HEADS=([b4u]=6)
declare -A TWO_PHASE=([b4u]=1)
items=("$@")
[ ${#items[@]} -eq 0 ] && items=(c1 c2 c3 c4 c5 t1 t2 adv adv100 ones c1u c4u t2u base)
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
    hd=()
    [ -n "${HEADS[$c]:-}" ] && hd=(--heads "${HEADS[$c]}")
    probe "${c}_refs" 0 --case "$c" --refs-only --cache "$CACHE" "${hd[@]}"
    wrong="--wrong kv,ones"
    if [ "$c" = c1 ] || [ "$c" = c5 ] || [ "$c" = c1u ]; then wrong="--wrong kv,ones,tail"; fi
    if [ "$c" = b4u ]; then wrong="--wrong kv,ones,tail,reuse_noreset"; fi
    if [ "$c" = ones ]; then wrong=""; fi
    pre=()
    [ -n "${TWO_PHASE[$c]:-}" ] && pre=(--prebuilt)
    for path in $paths; do
        for m in none mask; do
            w=$wrong
            [ "$m" = none ] && w=""
            if [ -n "${TWO_PHASE[$c]:-}" ]; then
                probe "${c}_${path}_${m}_compile" 0 --case "$c" --path "$path" --mask "$m" $w "${hd[@]}" \
                    --art "$OUT/neff/$c" --cache "$CACHE" --mode compile
            fi
            probe "${c}_${path}_$m" 1 --case "$c" --path "$path" --mask "$m" $w --cache "$CACHE" "${hd[@]}" \
                "${pre[@]}" --art "$OUT/neff/$c" --out "$OUT/device.jsonl"
        done
    done
done
