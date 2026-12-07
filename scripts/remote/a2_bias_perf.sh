#!/usr/bin/env bash
# K2-T3 확정 측정(조용한 칩, corerun --perf 한 번): exp 오프셋 컴파일 시점 상수 판 대 실행 중 입력(score_bias) 판.
#   NKIDNN_SRC=~/nkidnn/k2-attn/src bash ~/nkidnn/remote/corerun.sh --perf 1 bash ~/nkidnn/k2-attn/remote/a2_bias_perf.sh
# NEFF는 a2_bias_device.sh가 남긴 것(~/nkidnn/out/k2-attn/t3/neff/<구성>/{runtime,const_<C>}).
# anima: head 16, 4096^2, C = 5 x 8ln2. moss: head 24, N 4224, C = 7 x 8ln2. moss_mask: 같은 크기에 키 마스크(버킷 128).
set -uo pipefail
R=$(dirname "$(readlink -f "$0")")
T3=${T3:-$HOME/nkidnn/out/k2-attn/t3}
A=$(python3 -c "import math; print(f'{5 * 8 * math.log(2.0):.6f}')")
M=$(python3 -c "import math; print(f'{7 * 8 * math.log(2.0):.6f}')")
args=(
    --spec "anima/const=neff/anima/const_$A" --spec "anima/runtime=neff/anima/runtime,sb=-$A"
    --spec "moss/const=neff/moss/const_$M" --spec "moss/runtime=neff/moss/runtime,sb=-$M"
    --spec "mossm/const=neff/moss_mask/const_$M,valid=4158" --spec "mossm/runtime=neff/moss_mask/runtime,valid=4158,sb=-$M"
)
bash ~/nkidnn/remote/run.sh "$R/a2_time.py" --root "$T3" "${args[@]}" --reps 3 --profile "moss/const,moss/runtime" \
    --out "$T3/time.jsonl"
