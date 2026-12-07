#!/usr/bin/env bash
# FP8 모의의 두 번째 이미지 묶음: 프롬프트를 5개에서 12개로 늘리고 FFN만 FP8로 내린 구성을 더한다.
# GPU 인스턴스에서 실행한다. fp8_img_plan.sh가 만든 중요도 파일(fp8_importance.pt)을 그대로 쓴다.
#
#   bash ~/nkidnn/remote/fp8_img_plan2.sh
#
#   linear, ffn   회복 기법 없음(새 프롬프트의 기준선)
#   linprevp16/8  선형층 전부, 직전 스텝 평균 빼기 + 미리 정한 보호 특징 1/16, 1/8
#   ffnprevp16/8  FFN만, 같은 회복 기법
set -euo pipefail
PY=~/venvs/anima/bin/python
Q=~/nkidnn/remote/23_quality_set.py
IMP=~/nkidnn/out/fp8_importance.pt
LIN="ffn,sproj,cproj"
MORE="--set quality_set_more.json"
cd ~/ComfyUI

opts() { echo "{\"center\": \"prev\", \"protect\": $1, \"protect_file\": \"$IMP\"}"; }

$PY $Q --where gpu $MORE                                   # 새 프롬프트의 FP32, BF16 기준
$PY $Q --where gpu $MORE --fp8 "linear=$LIN;ffn=ffn"
for set in "" "$MORE"; do
  $PY $Q --where gpu $set --fp8 "ffnprevp8=ffn" --fp8-opts "$(opts 0.125)"
  $PY $Q --where gpu $set --fp8 "ffnprevp16=ffn" --fp8-opts "$(opts 0.0625)"
done
$PY $Q --where gpu $MORE --fp8 "linprevp8=$LIN" --fp8-opts "$(opts 0.125)"
$PY $Q --where gpu $MORE --fp8 "linprevp16=$LIN" --fp8-opts "$(opts 0.0625)"
$PY ~/nkidnn/remote/33_fp8_image_compare.py
