#!/usr/bin/env bash
# Trn2 인스턴스 1회 설정: 가상환경 복사, ComfyUI 설치, Anima Base 모델 다운로드.
# 인스턴스에서 실행한다. 다시 돌려도 이미 끝난 단계는 건너뛴다.
set -uo pipefail

SRC_VENV=/opt/aws_neuronx_venv_torch_neuronx_2_14_3_1
VENV=$HOME/venvs/anima
WORK=$HOME/nkidnn
MODELS=$HOME/models/anima
COMFY=$HOME/ComfyUI
mkdir -p "$WORK/logs" "$MODELS" "$HOME/venvs"
rm -f "$WORK/logs/01_setup.done"

echo "== [1/6] copy venv =="
# 머신 이미지의 venv는 그대로 두고 복사본에서 작업한다. 복사본의 bin 스크립트는
# 원본 경로를 가리키므로 pip 등은 항상 "python -m" 으로 부른다.
if [ ! -x "$VENV/bin/python" ]; then
    cp -a "$SRC_VENV" "$VENV"
fi
# bin 아래 스크립트(neuronx-cc 등)의 첫 줄이 원본 venv의 파이썬을 가리킨다.
# 복사본을 가리키게 고쳐서 두 환경이 섞이지 않게 한다.
grep -rlI "$SRC_VENV" "$VENV/bin" 2>/dev/null | xargs -r sed -i "s#$SRC_VENV#$VENV#g"
PY="$VENV/bin/python"
"$PY" -c "import sys, torch, torch_neuronx; print('prefix', sys.prefix); print('torch', torch.__version__, 'torch-neuronx', torch_neuronx.__version__)" 2>&1 | grep -v -i warning

echo "== [2/6] constraints =="
# torch를 PyPI의 CUDA 빌드로 바꿔치기하지 못하게 고정한다.
"$PY" -m pip freeze 2>/dev/null | grep -E "^(torch|numpy|neuronx-cc|nki|ml_dtypes)==" > "$WORK/constraints.txt"
cat "$WORK/constraints.txt"

echo "== [3/6] ComfyUI =="
if [ ! -d "$COMFY/.git" ]; then
    git clone --quiet --depth 1 https://github.com/comfyanonymous/ComfyUI.git "$COMFY"
fi
git -C "$COMFY" rev-parse HEAD | tee "$WORK/comfyui_commit.txt"

echo "== [4/6] ComfyUI python deps =="
grep -v -E "^\s*(#|$)" "$COMFY/requirements.txt" | grep -v -i -E "^(torch|torchaudio)\b" > "$WORK/comfy_reqs.txt"
FAILED=""
while IFS= read -r req; do
    if "$PY" -m pip install -q "$req" -c "$WORK/constraints.txt" \
        --extra-index-url https://download.pytorch.org/whl/cpu >> "$WORK/logs/pip.log" 2>&1; then
        echo "ok   $req"
    else
        echo "FAIL $req"
        FAILED="$FAILED $req"
    fi
done < "$WORK/comfy_reqs.txt"
echo "failed:${FAILED:- (none)}"
"$PY" -m pip list 2>/dev/null | grep -i -E "^(torch|torchvision|torchsde|numpy|transformers|neuronx-cc|nki|torch-neuronx) "

echo "== [4b] nrtpy (nki.execute가 칩에서 커널을 직접 실행할 때 쓰는 런타임 바인딩) =="
# 설치된 런타임 라이브러리(aws-neuronx-runtime-lib)와 같은 버전을 Neuron 저장소에서 받는다.
# PyPI에는 이름만 같은 0.0.1이 있으므로 버전을 반드시 고정한다.
NRT_VER="$(dpkg-query -W -f='${Version}' aws-neuronx-runtime-lib | sed -E 's/^([0-9]+\.[0-9]+\.[0-9]+).*/\1/')"
"$PY" -m pip install -q "nrtpy==${NRT_VER}.*" -c "$WORK/constraints.txt" \
    --extra-index-url https://pip.repos.neuron.amazonaws.com >> "$WORK/logs/pip.log" 2>&1 \
    && "$PY" -m pip list 2>/dev/null | grep -i "^nrtpy " || echo "FAIL nrtpy"

echo "== [5/6] models =="
"$PY" - <<'EOF'
import os
from huggingface_hub import hf_hub_download

dst = os.path.expanduser("~/models/anima")
for name in (
    "split_files/diffusion_models/anima-base-v1.0.safetensors",
    "split_files/text_encoders/qwen_3_06b_base.safetensors",
    "split_files/vae/qwen_image_vae.safetensors",
):
    path = hf_hub_download("circlestone-labs/Anima", name, local_dir=dst)
    print(f"{os.path.getsize(path) / 1e9:6.2f} GB  {path}")
EOF

echo "== [6/6] import test =="
cd "$COMFY" && "$PY" -c "
import comfy.sd, comfy.utils
import comfy.model_management as mm
print('comfy import ok; default torch device:', mm.get_torch_device())
" 2>&1 | grep -v -i warning | tail -15

echo "== done =="
touch "$WORK/logs/01_setup.done"
