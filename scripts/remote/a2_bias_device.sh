#!/usr/bin/env bash
# K2-T3 칩 판정: score_bias(실행 중 exp 오프셋) 판과 컴파일 시점 상수 판의 출력 바이트 대조. corerun 호출 하나는 10분 안:
# 구성마다 실행 중 판 한 번(컴파일 1번, 상수마다 같은 NEFF를 nrtpy로) 뒤에 상수 판을 셋씩 나눠 부른다.
#   NKIDNN_SRC=~/nkidnn/k2-attn/src bash ~/nkidnn/k2-attn/remote/a2_bias_device.sh [구성 ...]
# 결과: ~/nkidnn/out/k2-attn/t3/{log/<이름>.log, bias.jsonl}, NEFF ~/nkidnn/out/k2-attn/t3/neff/<구성>/{runtime,const_<C>}/
# 게이트에서 빼면 안 되는 것: 상수 판과의 바이트 대조(--what const). score_bias를 GpSimd 몫(gp_bias)에 쓰지 않는
# 변이는 정확도로는 걸리지 않고(기준 대비 BF16 모사의 1.11배, 적대 리뷰 측정) 바이트 대조만 잡는다.
set -uo pipefail
: "${NKIDNN_SRC:?set NKIDNN_SRC}"
R=$(dirname "$(readlink -f "$0")")
OUT=${OUT:-$HOME/nkidnn/out/k2-attn/t3}
CORE=${CORE:-1}
mkdir -p "$OUT/log"
call() {    # 이름, 탐침 인자...
    local name=$1; shift
    local t0
    t0=$(date +%s)
    bash ~/nkidnn/remote/corerun.sh "$CORE" bash ~/nkidnn/remote/run.sh "$R/a2_bias_probe.py" --mode device "$@" \
        --cache "$OUT/cache" --out "$OUT/bias.jsonl" > "$OUT/log/$name.log" 2>&1
    echo "$name exit=$? $(( $(date +%s) - t0 ))s $(tail -1 "$OUT/log/$name.log")"
}
L=0.6931471805599453
anima_consts=$(python3 -c "print(','.join(repr(m * 8 * $L) for m in range(1, 11)))")
items=("$@")
[ ${#items[@]} -eq 0 ] && items=(anima anima_check moss moss_mask)
for c in "${items[@]}"; do
    art="$OUT/neff/$c"
    case "$c" in
    anima)
        call "${c}_runtime" --config anima --what runtime --consts "$anima_consts" --art "$art"
        IFS=, read -ra A <<< "$anima_consts"
        for i in 0 3 6 9; do
            sub=$(IFS=,; echo "${A[*]:$i:3}")
            [ -n "$sub" ] && call "${c}_const_$i" --config anima --what const --consts "$sub" --art "$art"
        done ;;
    anima_check)
        C=$(python3 -c "print(repr(5 * 8 * $L))")
        call "${c}_runtime" --config anima_check --what runtime --consts "$C" --art "$art"
        call "${c}_const" --config anima_check --what const --consts "$C" --art "$art" ;;
    moss|moss_mask)
        call "${c}_runtime" --config "$c" --what runtime --art "$art"
        call "${c}_const" --config "$c" --what const --art "$art" ;;
    esac
done
