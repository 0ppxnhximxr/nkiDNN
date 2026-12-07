#!/usr/bin/env bash
# FP8 모의의 세 번째 이미지 묶음: 커널로 구현할 후보 구성을 프롬프트 12개로 잰다. GPU 인스턴스에서 실행한다.
#
#   bash ~/nkidnn/remote/fp8_img_plan3.sh
#
# 모두 선형층 전부(ffn, sproj, cproj)를 e4m3으로 내리고, 직전 스텝의 토큰 평균을 빼고(평균 몫은 원래
# 가중치), LayerNorm 뒤 층의 잔차 특징 상위 1/8은 활성값의 나머지를 한 번 더 싣는다(미리 정한 특징).
#   c1     위 구성 그대로
#   c1k5   기억해 둔 평균을 5스텝에 한 번만 갱신한다
#   c1g    가중치를 보정 반올림한 것으로(35_fp8_gptq.py)
# 끝에 linprevp8(가중치까지 보호하는 1/8)을 새 프롬프트 7개에 돌려 프롬프트 12개의 비교선을 만든다.
set -euo pipefail
PY=~/venvs/anima/bin/python
Q=~/nkidnn/remote/23_quality_set.py
IMP=~/nkidnn/out/fp8_importance.pt
GPTQ=~/nkidnn/out/fp8_gptq_e4m3.safetensors
LIN="ffn,sproj,cproj"
MORE="--set quality_set_more.json"
PROT='{"mlp.layer1": 0.125, "self_attn.q_proj": 0.125, "self_attn.k_proj": 0.125, "self_attn.v_proj": 0.125, "cross_attn.q_proj": 0.125}'
cd ~/ComfyUI

opts() { echo "{\"center\": \"prev\", \"protect\": $PROT, \"protect_part\": \"x\", \"protect_file\": \"$IMP\"$1}"; }

for set in "" "$MORE"; do
  $PY $Q --where gpu $set --fp8 "c1=$LIN" --fp8-opts "$(opts '')"
  $PY $Q --where gpu $set --fp8 "c1k5=$LIN" --fp8-opts "$(opts ', "center_every": 5')"
done
$PY ~/nkidnn/remote/33_fp8_image_compare.py
for set in "" "$MORE"; do
  $PY $Q --where gpu $set --fp8 "c1g=$LIN" --fp8-opts "$(opts ", \"w_file\": \"$GPTQ\"")"
done
$PY $Q --where gpu $MORE --fp8 "linprevp8=$LIN" --fp8-opts "{\"center\": \"prev\", \"protect\": 0.125, \"protect_file\": \"$IMP\"}"
$PY ~/nkidnn/remote/33_fp8_image_compare.py
