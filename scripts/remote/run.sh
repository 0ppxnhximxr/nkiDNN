#!/usr/bin/env bash
# 인스턴스에서 파이썬 스크립트를 프로젝트 고정 설정으로 실행한다.
#   bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/02_dit_check.py --stage cpu
set -euo pipefail

export PATH=/opt/aws/neuron/bin:$PATH
export NEURON_PLATFORM_TARGET_OVERRIDE=trn2
# trn2.3xlarge의 시스템 기본값(neuron-ls의 logical-neuroncore-config)과 같게 둔다.
export NEURON_LOGICAL_NC_CONFIG="${NEURON_LOGICAL_NC_CONFIG:-2}"
# 컴파일 결과를 /tmp에 두면 재부팅 때 사라진다.
export TORCH_NEURONX_NEFF_CACHE_DIR="$HOME/nkidnn/neff_cache"
mkdir -p "$TORCH_NEURONX_NEFF_CACHE_DIR" "$HOME/nkidnn/out" "$HOME/nkidnn/logs"

cd "$HOME/ComfyUI"
exec "$HOME/venvs/anima/bin/python" "$@"
