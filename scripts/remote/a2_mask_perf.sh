#!/usr/bin/env bash
# K2-T2 확정 측정(조용한 칩, corerun --perf 한 번): 키 마스크 비용과 N 4224 빠른 경로의 사용률 원인.
#   NKIDNN_SRC=~/nkidnn/k2-attn/src bash ~/nkidnn/remote/corerun.sh --perf 1 bash ~/nkidnn/k2-attn/remote/a2_mask_perf.sh
# NEFF: a2_mask_device.sh(OUT=~/nkidnn/out/k2-attn/t2)가 남긴 것, K2-T1의 (나) NEFF(~/nkidnn/out/k2-attn/neff, 커널 안에서
# K·V를 고치던 판), 모양 연구 NEFF(attention2_time.py로 head 24, (Tq, Tk) = 4096/4224 넷, ~/nkidnn/out/k2-attn/t2/shape).
set -uo pipefail
R=$(dirname "$(readlink -f "$0")")
T2=${T2:-$HOME/nkidnn/out/k2-attn/t2}
args=(
    --spec "c1f/none=neff/c1/none_fast" --spec "c1f/mask=neff/c1/mask_fast,valid=4158"
    --spec "c1f/t1vcol=../neff/c1/vcol_fast,valid=4158"
    --spec "c3f/none=neff/c3/none_fast" --spec "c3f/mask=neff/c3/mask_fast,valid=4158"
    --spec "c4f/none=neff/c4/none_fast" --spec "c4f/mask=neff/c4/mask_fast,valid=6145"
    --spec "c4f/t1vcol=../neff/c4/vcol_fast,valid=6145"
    --spec "t1f/none=neff/t1/none_fast" --spec "t1f/mask=neff/t1/mask_fast,valid=62"
    --spec "t2f/none=neff/t2/none_fast" --spec "t2f/mask=neff/t2/mask_fast,valid=300"
    --spec "t2f/t1vcol=../neff/t2/vcol_fast,valid=300"
    --spec "c1g/none=neff/c1/none_general" --spec "c1g/mask=neff/c1/mask_general,valid=4158"
    --spec "c4g/none=neff/c4/none_general" --spec "c4g/mask=neff/c4/mask_general,valid=6145"
    --spec "shape/q4096_k4096=shape/q4096_k4096" --spec "shape/q4224_k4096=shape/q4224_k4096"
    --spec "shape/q4096_k4224=shape/q4096_k4224" --spec "shape/q4224_k4224=shape/q4224_k4224"
)
bash ~/nkidnn/remote/run.sh "$R/a2_time.py" --root "$T2" "${args[@]}" --reps 3 \
    --profile "shape/q4096_k4096,shape/q4224_k4224,shape/q4224_k4096,shape/q4096_k4224,c4f/mask" \
    --out "$T2/time.jsonl"
