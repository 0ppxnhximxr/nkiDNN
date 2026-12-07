#!/usr/bin/env bash
# attention2_fm 키 마스크 시뮬레이터 추가 판정(K2-T1·T2): 일정 인자를 바꾼 경우(구간 나누기, key 블록 여럿, check, egroup, k_first, GpSimd 끔,
# LNC 1). 작업 트리 루트에서:
#   wsl.exe -d Ubuntu -- bash -lc "cd /mnt/d/Claude_Project/nkiDNN-wt/k2-attn && bash scripts/remote/a2_mask_sim_extra.sh"
set -uo pipefail
ROOT=$(pwd)
OUT=${OUT:-$ROOT/out/k2-attn/sim_extra}
JOBS=${JOBS:-6}
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 NKIDNN_SRC=$ROOT
run() {   # 이름 LNC 인자...
    local name=$1 lnc=$2; shift 2
    NEURON_LOGICAL_NC_CONFIG=$lnc bash scripts/sim.sh scripts/remote/a2_mask_probe.py --mode sim "$@" \
        > "$OUT/$name.log" 2>&1
    echo "$name exit=$? $(tail -1 "$OUT/$name.log")"
}
M="--mask none,mask --wrong kv,ones,tail"
specs=(
    "c1_seg|2|--case c1 $M --kw seg_tiles=40"
    "c1_kblock8|2|--case c1 $M --kw kblock=8"
    "c1_check|2|--case c1 $M --kw check=true"
    "c1_egroup3|2|--case c1 --path fast $M --kw egroup=3"
    "c1_nokfirst|2|--case c1 --path fast $M --kw k_first=false"
    "c1_gp0|2|--case c1 --path fast $M --kw gp_cols=0"
    "c5_kblock8|2|--case c5 $M --kw kblock=8"
    "c3_seg|2|--case c3 --path fast $M --kw seg_tiles=40"
    "c1_lnc1|1|--case c1 $M"
    "t2_lnc1|1|--case t2 $M"
    "b2_seg|2|--case b2 $M --kw seg_tiles=10"
    "c1_h3|2|--case c1 $M --heads 3"
    # head 24, key 128: main의 attention2.py는 기본 n_kv(3)에서 "K/V buffer reuse" assert였다. K2-T2부터 자동으로 늘린다
    "t1_h24|2|--case t1 $M --heads 24"
    "t2_h24|2|--case t2 $M --heads 24"
)
t0=$(date +%s)
i=0
for s in "${specs[@]}"; do
    IFS='|' read -r name lnc args <<< "$s"
    run "$name" "$lnc" $args &
    i=$((i + 1))
    if [ $((i % JOBS)) -eq 0 ]; then wait; fi
done
wait
echo "total $(( $(date +%s) - t0 )) s"
