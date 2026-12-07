#!/usr/bin/env bash
# 호스트 측정만 할 인스턴스의 최소 설정. 인스턴스에서 실행한다.
#
#   bash ~/nkidnn/remote/01b_setup_probe.sh
#
# 01_setup.sh와 달리 가상환경을 복사하지 않고 머신 이미지의 것을 그대로 가리키게 하고, ComfyUI와
# 텍스트 인코더·VAE는 받지 않는다. 27_host_probe.py(커널 실행기만 쓴다)를 돌리는 데 필요한 것만 둔다.
set -euo pipefail

SRC_VENV=/opt/aws_neuronx_venv_torch_neuronx_2_14_3_1
mkdir -p ~/venvs ~/nkidnn/logs ~/nkidnn/out ~/nkidnn/src ~/nkidnn/remote ~/models/anima ~/ComfyUI
[ -e ~/venvs/anima ] || ln -s "$SRC_VENV" ~/venvs/anima
PY=~/venvs/anima/bin/python
"$PY" -c "import safetensors" 2>/dev/null || "$PY" -m pip install -q safetensors
"$PY" -c "import huggingface_hub" 2>/dev/null || "$PY" -m pip install -q huggingface_hub
"$PY" - <<'EOF'
import os
from huggingface_hub import hf_hub_download
path = hf_hub_download("circlestone-labs/Anima", "split_files/diffusion_models/anima-base-v1.0.safetensors",
                       local_dir=os.path.expanduser("~/models/anima"))
print(f"{os.path.getsize(path) / 1e9:.2f} GB  {path}")
EOF
"$PY" -c "import torch, torch_neuronx, nki; print('torch', torch.__version__, 'torch-neuronx', torch_neuronx.__version__, 'nki', nki.__version__)" 2>&1 | grep -v -i warn
echo "probe setup done"
