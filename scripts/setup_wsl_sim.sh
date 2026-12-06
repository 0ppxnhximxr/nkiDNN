#!/usr/bin/env bash
# WSL2(Ubuntu, x86_64)에 NKI CPU 시뮬레이터용 가상환경을 만든다.
# Trainium 하드웨어와 neuronx-cc 없이 nki만 설치한다.
#
# 가상환경은 WSL 홈에 둔다. /mnt/d 같은 Windows 드라이브 위에 두면 느리고
# 심볼릭 링크가 깨진다.
set -euo pipefail

VENV="${NKIDNN_VENV:-$HOME/.venvs/nkidnn}"
# PyPI에는 Neuron과 무관한 nki 0.0.1이 있다. 버전을 고정해 그쪽이 잡히지 않게 한다.
NKI_SPEC="nki==0.8.*"
NEURON_INDEX="https://pip.repos.neuron.amazonaws.com"

if [ ! -x "$VENV/bin/python" ]; then
    python3 -m venv "$VENV"
fi

"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install "$NKI_SPEC" --extra-index-url "$NEURON_INDEX"

echo "=== installed packages ==="
"$VENV/bin/python" -m pip list
echo "=== import check ==="
"$VENV/bin/python" -c "import nki; print('nki', getattr(nki, '__version__', '(no __version__)'), nki.__file__)"
