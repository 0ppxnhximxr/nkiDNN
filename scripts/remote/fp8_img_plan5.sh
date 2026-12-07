#!/usr/bin/env bash
# 잔차 스트림을 FP32로 둔 구성의 최종 이미지. GPU 인스턴스에서 실행한다.
#
#   bash ~/nkidnn/remote/fp8_img_plan5.sh
#
# BF16 통과 오차의 절반은 잔차 스트림을 BF16으로 저장하는 반올림이다(39_residual_precision.py). 잔차만 FP32로
# 두고 그 여유를 FP8 행렬곱에 쓰는 구성이 GPU BF16과 같은 폭에 드는지 본다.
#   r32      BF16 그대로 + FP32 잔차(FP8 없음)
#   f1r32    FFN만 FP8(직전 스텝 평균 빼기, 미리 정한 잔차 특징 1/4의 활성값 보호) + FP32 잔차
#   c2r32    선형층 전부 FP8(같은 회복 기법을 LayerNorm 뒤 층 전부에) + FP32 잔차
set -euo pipefail
PY=~/venvs/anima/bin/python
Q=~/nkidnn/remote/23_quality_set.py
IMP=~/nkidnn/out/fp8_importance.pt
F1="{\"center\": \"prev\", \"protect\": {\"mlp.layer1\": 0.25}, \"protect_part\": \"x\", \"protect_file\": \"$IMP\"}"
C2="{\"center\": \"prev\", \"protect\": {\"mlp.layer1\": 0.25, \"self_attn.q_proj\": 0.25, \"self_attn.k_proj\": 0.25, \"self_attn.v_proj\": 0.25, \"cross_attn.q_proj\": 0.25}, \"protect_part\": \"x\", \"protect_file\": \"$IMP\"}"
cd ~/ComfyUI

for set in "" "--set quality_set_more.json"; do
  $PY $Q --where gpu $set --residual-fp32 --fp8 "r32="
  $PY $Q --where gpu $set --residual-fp32 --fp8 "f1r32=ffn" --fp8-opts "$F1"
done
$PY ~/nkidnn/remote/33_fp8_image_compare.py
for set in "" "--set quality_set_more.json"; do
  $PY $Q --where gpu $set --residual-fp32 --fp8 "c2r32=ffn,sproj,cproj" --fp8-opts "$C2"
done
$PY ~/nkidnn/remote/33_fp8_image_compare.py
