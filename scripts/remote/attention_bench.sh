#!/usr/bin/env bash
# 커널 NEFF 하나의 디바이스 시간, 프로파일 요약, 명령 단위 통계를 한 번에 뽑는다. 인스턴스에서 실행한다.
#   NEURON_RT_VISIBLE_CORES=3 bash ~/nkidnn/remote/attention_bench.sh <neff 폴더> <이름> [GFLOP] [반복 수]
set -euo pipefail
dir="$1"; name="$2"; gflop="${3:-0}"; iters="${4:-20}"
data="$HOME/nkidnn/prof_attn"
bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/kbench.py "$dir/kernel.neff" --gflop "$gflop" --cores 2 --iters "$iters" --profile --all-metrics
rm -rf "$data/profiles/global/$name@latest" "$data/profiles/global/$name"
neuron-explorer view -n "$dir/kernel.neff" -s "$dir/profile.ntff" --data-path "$data" --display-name "$name" --ingest-only > "$dir/ingest.log" 2>&1 || tail -5 "$dir/ingest.log"
~/venvs/anima/bin/python ~/nkidnn/remote/attention_prof.py "$data/profiles/global/$name@latest"
