#!/usr/bin/env bash
# FP8 모의의 품질 회복 기법을 최종 이미지(30스텝)로 비교한다. GPU 인스턴스에서 실행한다.
#
#   bash ~/nkidnn/remote/fp8_img_plan.sh
#
# 모두 선형층 전부(ffn, sproj, cproj)를 가중치·활성값 e4m3으로 내린 구성이다. 어텐션 행렬곱은 BF16에 둔다.
#   linprev     직전 스텝의 토큰 평균을 빼고 반올림(평균 몫은 원래 가중치로). 칩에서 구현할 수 있는 형태
#   linprevp16  위 + 미리 정한 중요 특징 1/16을 두 배 정밀도로
#   linprevp8   위 + 1/8
#   linmeanp16  그 스텝의 실제 토큰 평균과 그때그때 고른 특징 1/16(정답을 아는 상한)
# 보호 특징은 첫 프롬프트(default_s1234) 하나로 정하고 나머지 프롬프트에 그대로 쓴다.
set -euo pipefail
PY=~/venvs/anima/bin/python
Q=~/nkidnn/remote/23_quality_set.py
IMP=~/nkidnn/out/fp8_importance.pt
LIN="ffn,sproj,cproj"
cd ~/ComfyUI

$PY $Q --where gpu --only default_s1234 --fp8 "linprev=$LIN" --fp8-opts '{"center": "prev"}' --fp8-collect "$IMP"
$PY $Q --where gpu --only cat_s1,city_s4,abstract_s5,portrait_s7 --fp8 "linprev=$LIN" --fp8-opts '{"center": "prev"}'
$PY $Q --where gpu --fp8 "linprevp16=$LIN" --fp8-opts "{\"center\": \"prev\", \"protect\": 0.0625, \"protect_file\": \"$IMP\"}"
$PY $Q --where gpu --fp8 "linprevp8=$LIN" --fp8-opts "{\"center\": \"prev\", \"protect\": 0.125, \"protect_file\": \"$IMP\"}"
$PY $Q --where gpu --fp8 "linmeanp16=$LIN" --fp8-opts '{"center": "mean", "protect": 0.0625}'
$PY ~/nkidnn/remote/33_fp8_image_compare.py
