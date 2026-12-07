#!/usr/bin/env bash
# 표본 늘리기: 같은 프롬프트 12개를 seed만 바꿔 24장 더 만든다(quality_set_seeds.json). GPU 인스턴스에서 실행한다.
#
#   bash ~/nkidnn/remote/fp8_img_plan6.sh
#
# 최종 이미지의 FP32 대비 차이는 프롬프트마다 크게 흔들린다(같은 구성이 0.4배에서 3.7배까지). 12장으로는
# 구성 사이의 차이를 가르기 어려워 36장으로 늘린다. 기준(FP32, BF16)과 잔차 FP32 구성 셋을 만든다.
set -euo pipefail
PY=~/venvs/anima/bin/python
Q=~/nkidnn/remote/23_quality_set.py
IMP=~/nkidnn/out/fp8_importance.pt
S="--set quality_set_seeds.json"
F1="{\"center\": \"prev\", \"protect\": {\"mlp.layer1\": 0.25}, \"protect_part\": \"x\", \"protect_file\": \"$IMP\"}"
C2="{\"center\": \"prev\", \"protect\": {\"mlp.layer1\": 0.25, \"self_attn.q_proj\": 0.25, \"self_attn.k_proj\": 0.25, \"self_attn.v_proj\": 0.25, \"cross_attn.q_proj\": 0.25}, \"protect_part\": \"x\", \"protect_file\": \"$IMP\"}"
cd ~/ComfyUI

$PY $Q --where gpu $S
$PY $Q --where gpu $S --residual-fp32 --fp8 "r32="
$PY $Q --where gpu $S --residual-fp32 --fp8 "f1r32=ffn" --fp8-opts "$F1"
$PY ~/nkidnn/remote/33_fp8_image_compare.py
$PY $Q --where gpu $S --fp8 "f1=ffn" --fp8-opts "$F1"
$PY $Q --where gpu $S --residual-fp32 --fp8 "c2r32=ffn,sproj,cproj" --fp8-opts "$C2"
$PY ~/nkidnn/remote/33_fp8_image_compare.py
