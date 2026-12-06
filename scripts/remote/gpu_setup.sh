#!/usr/bin/env bash
# GPU 기준 인스턴스(Nvidia, Ubuntu)에 Anima Base 실행 환경을 만든다. GPU 인스턴스에서 실행한다.
#
#   bash ~/nkidnn/remote/gpu_setup.sh <ComfyUI 커밋> <torch 버전>
#
# Trn2 인스턴스의 CPU 기준과 같은 코드로 돌리려고 ComfyUI 커밋과 torch 버전을 인자로 받아 맞춘다.
# 모델은 공개 저장소 circlestone-labs/Anima 에서 받는다(로그인 불필요).
set -euo pipefail

COMFY_REV="${1:?ComfyUI commit}"
TORCH_VER="${2:?torch version}"
VENV=~/venvs/anima
MODELS=~/models/anima

mkdir -p ~/nkidnn/remote ~/nkidnn/out ~/nkidnn/logs ~/nkidnn/src
if [ ! -d ~/ComfyUI/.git ]; then
    git clone -q https://github.com/comfyanonymous/ComfyUI.git ~/ComfyUI
fi
git -C ~/ComfyUI fetch -q origin
git -C ~/ComfyUI checkout -q "$COMFY_REV"

if [ ! -x "$VENV/bin/python" ]; then
    python3 -m venv "$VENV"
fi
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q "torch==$TORCH_VER" torchvision torchaudio
"$VENV/bin/pip" install -q -r ~/ComfyUI/requirements.txt
"$VENV/bin/pip" install -q "huggingface_hub[cli]"

"$VENV/bin/hf" download circlestone-labs/Anima --include "split_files/*" --local-dir "$MODELS" > /dev/null
ls -la "$MODELS"/split_files/*/

"$VENV/bin/python" - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("gpu", torch.cuda.get_device_name(0), "bf16", torch.cuda.is_bf16_supported())
EOF
git -C ~/ComfyUI rev-parse HEAD
echo "setup done"
