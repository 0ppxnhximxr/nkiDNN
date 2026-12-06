#!/usr/bin/env bash
# NKI CPU 시뮬레이터용 파이썬 실행기. WSL 안에서 실행한다.
#   bash scripts/sim.sh scripts/sim_smoke.py
#
# 타깃은 Trn2로 고정한다. 이 변수가 없으면 nki는 칩을 못 찾았을 때 trn3로 잡는다.
set -euo pipefail

export NEURON_PLATFORM_TARGET_OVERRIDE=trn2
export NEURON_LOGICAL_NC_CONFIG="${NEURON_LOGICAL_NC_CONFIG:-1}"

exec "${NKIDNN_VENV:-$HOME/.venvs/nkidnn}/bin/python" "$@"
