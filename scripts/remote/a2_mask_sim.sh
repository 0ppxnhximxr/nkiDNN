#!/usr/bin/env bash
# attention2_fm 키 마스크 시뮬레이터 판정 전부(WSL, K2-T1·T2). 작업 트리 루트에서:
#   wsl.exe -d Ubuntu -- bash -lc "cd /mnt/d/Claude_Project/nkiDNN-wt/k2-attn && bash scripts/remote/a2_mask_sim.sh"
# 경우마다 하위 프로세스 하나(병렬 JOBS개). 결과: out/k2-attn/sim/<이름>.log, 요약 out/k2-attn/sim/summary.txt
# 마스크 없는 경로의 비트 동일 판정은 main의 attention2.py 사본(BASE, 기본 out/k2-attn/base_attention2.py)과 대조한다.
# 빼면 안 되는 경우(다른 경우로는 대신 잡히지 않는다):
#   adv·adv100   일반 경로의 query별 최대값에서 채운 키를 빼는 일과 꼬리 오프셋 -m. 보통 입력에서는 둘을 지워도 통과한다.
#   b4u·b2u_lnc1 다른 샘플의 head가 K/V 버퍼를 다시 쓸 때 분모 열을 다시 쓰는 분기. 코어마다 샘플이 둘 이상이어야 지난다
#                (b2·b2u_lnc2는 코어 경계가 샘플 경계와 겹쳐 지나지 않는다). 변이 reuse_noreset이 여기서 걸려야 한다.
set -uo pipefail
ROOT=$(pwd)
OUT=${OUT:-$ROOT/out/k2-attn/sim}
BASE=${BASE:-$ROOT/out/k2-attn/base_attention2.py}
JOBS=${JOBS:-6}
mkdir -p "$OUT"
[ -f "$BASE" ] || git show main:nkidnn/kernels/attention2.py > "$BASE"
export OMP_NUM_THREADS=1 NKIDNN_SRC=$ROOT
run() {   # 이름 LNC 인자...
    local name=$1 lnc=$2; shift 2
    NEURON_LOGICAL_NC_CONFIG=$lnc bash scripts/sim.sh scripts/remote/a2_mask_probe.py --mode sim "$@" \
        > "$OUT/$name.log" 2>&1
    echo "$name exit=$? $(tail -1 "$OUT/$name.log")"
}
specs=(
    "c1|2|--case c1 --mask none,mask --wrong kv,ones,tail"
    "c2|2|--case c2 --mask none,mask --wrong kv,ones,tail"
    "c3|2|--case c3 --mask none,mask --wrong kv,ones,tail"
    "c4|2|--case c4 --mask none,mask --wrong kv,ones,tail"
    "c5|2|--case c5 --mask none,mask --wrong kv,ones,tail"
    "t1|2|--case t1 --mask none,mask --wrong kv,ones,tail"
    "t2|2|--case t2 --mask none,mask --wrong kv,ones,tail"
    "adv|2|--case adv --mask none,mask --wrong kv,ones,tail"
    "adv100|2|--case adv100 --mask none,mask --wrong kv,ones,tail"
    "ones|2|--case ones --mask none,mask"
    "b2|2|--case b2 --mask none,mask --wrong kv,ones,tail"
    "b4u|2|--case b4u --mask none,mask --wrong kv,ones,tail,reuse_noreset"
    "b2u_lnc1|1|--case b2u --mask none,mask --wrong kv,ones,tail,reuse_noreset"
    "b2u_lnc2|2|--case b2u --mask none,mask --wrong reuse_noreset"
    "c1u|2|--case c1u --mask none,mask --wrong kv,ones,tail"
    "c4u|2|--case c4u --mask none,mask --wrong kv,ones,tail"
    "t2u|2|--case t2u --mask none,mask --wrong kv,ones,tail"
    "d1_lnc1|1|--case d1 --mask none,mask --wrong kv,ones,tail"
    "ones_lnc1|1|--case ones --mask none,mask"
    "base_lnc2|2|--case base --base-file $BASE --base-cfg self,cross,gen,odd,short_gen,check,seg,moss"
    "base_lnc1|1|--case base --base-file $BASE --base-cfg self,cross,gen,odd,short_gen,check"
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
