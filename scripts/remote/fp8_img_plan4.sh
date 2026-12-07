#!/usr/bin/env bash
# FP8 모의의 네 번째 이미지 묶음: 칩에서 돌린 구성(FFN만 FP8, 직전 스텝 평균 빼기, 미리 정한 잔차 특징
# 1/4의 활성값 보호)을 샘플링의 일부 스텝에만 걸어 본다. GPU 인스턴스에서 실행한다.
#
#   bash ~/nkidnn/remote/fp8_img_plan4.sh
#
#   f1          30스텝 전부(칩의 trn2_fp8ffn_c_x512와 같은 구성)
#   f1s20, f1s10   뒤쪽 스텝만(20번째부터, 10번째부터). 앞쪽은 BF16
#   f1e10       앞쪽 10스텝만
# 스텝마다의 오차가 최종 이미지에 얼마나 남는지 보는 용도다. 앞쪽 스텝이 구도를 정하므로 뒤쪽만 FP8로
# 돌리면 차이가 작을 것으로 기대한다.
set -euo pipefail
PY=~/venvs/anima/bin/python
Q=~/nkidnn/remote/23_quality_set.py
IMP=~/nkidnn/out/fp8_importance.pt
OPTS="{\"center\": \"prev\", \"protect\": {\"mlp.layer1\": 0.25}, \"protect_part\": \"x\", \"protect_file\": \"$IMP\"}"
cd ~/ComfyUI

run() {  # 이름, 스텝 구간
  for set in "" "--set quality_set_more.json"; do
    $PY $Q --where gpu $set --fp8 "$1=ffn" --fp8-opts "$OPTS" ${2:+--fp8-steps $2}
  done
  $PY ~/nkidnn/remote/33_fp8_image_compare.py
}
run f1s20 20:30
run f1s10 10:30
run f1 ""
run f1e10 0:10
