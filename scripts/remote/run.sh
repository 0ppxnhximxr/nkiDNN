#!/usr/bin/env bash
# 인스턴스에서 파이썬 스크립트를 프로젝트 고정 설정으로 실행한다.
#   bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/02_dit_check.py --stage cpu
set -euo pipefail

# torch-neuronx는 컴파일러(neuronx-cc)를 PATH에서 찾아 실행한다. 가상환경을
# activate 없이 쓰면 "posix_spawn failed: No such file or directory"로 죽는다.
export PATH="$HOME/venvs/anima/bin:/opt/aws/neuron/bin:$PATH"
# nrtpy(nki.execute의 런타임 바인딩)가 libnrt.so.1을 찾을 수 있게 한다.
export LD_LIBRARY_PATH="/opt/aws/neuron/lib:${LD_LIBRARY_PATH:-}"
export NEURON_PLATFORM_TARGET_OVERRIDE=trn2
# trn2.3xlarge의 시스템 기본값(neuron-ls의 logical-neuroncore-config)과 같게 둔다.
export NEURON_LOGICAL_NC_CONFIG="${NEURON_LOGICAL_NC_CONFIG:-2}"
# 컴파일 결과를 /tmp에 두면 재부팅 때 사라진다.
export TORCH_NEURONX_NEFF_CACHE_DIR="$HOME/nkidnn/neff_cache"
# NKI 커널 캐시는 커널 소스와 인자만 보고 재사용한다. 커널이 부르는 다른 모듈의
# 코드를 고치면 옛 바이너리가 그대로 쓰일 수 있어서, 개발 중에는 끈다.
export NKI_ENABLE_TRACE_CACHE="${NKI_ENABLE_TRACE_CACHE:-0}"
mkdir -p "$TORCH_NEURONX_NEFF_CACHE_DIR" "$HOME/nkidnn/out" "$HOME/nkidnn/logs"

cd "$HOME/ComfyUI"
exec "$HOME/venvs/anima/bin/python" "$@"
