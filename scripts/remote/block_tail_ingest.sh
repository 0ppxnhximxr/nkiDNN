#!/usr/bin/env bash
# block_tail 프로파일을 parquet로 적재하고 block_tail_prof.py로 분석한다. 인자: <art 폴더> <이름> [코어] [큰 빈칸 수]
set -e
art=$1; name=$2
export PATH="$HOME/venvs/anima/bin:/opt/aws/neuron/bin:$PATH"
data=~/nkidnn/prof_bt
rm -rf $data/profiles/global/${name}@latest
neuron-explorer view -n $art/kernel.neff -s $art/profile.ntff --data-path $data --display-name $name --ingest-only > /dev/null 2>&1 || true
~/venvs/anima/bin/python ~/nkidnn/remote/block_tail_prof.py $data/profiles/global/${name}@latest ${3:-0} ${4:-12}
