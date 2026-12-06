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
# NKI 추적 캐시(실험 기능). 커널을 추적하는 동안 실행된 패키지 안 파일을 전부 내용 해시로
# 기록하므로 중첩 커널을 고치면 무효화된다(dit_block_fm의 의존성 4개를 목록으로 확인).
# 켜면 두 번째 실행부터 첫 호출이 수 분에서 수 초로 준다. 의심스러우면 0으로 끄고 돌린다.
#   python -m nki.compiler._trace_cache list
export NKI_ENABLE_TRACE_CACHE="${NKI_ENABLE_TRACE_CACHE:-1}"
mkdir -p "$TORCH_NEURONX_NEFF_CACHE_DIR" "$HOME/nkidnn/out" "$HOME/nkidnn/logs"

cd "$HOME/ComfyUI"
exec "$HOME/venvs/anima/bin/python" "$@"
