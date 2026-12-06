#!/usr/bin/env bash
# cross_half 프로파일을 parquet로 적재하고 엔진별 요약을 낸다. 인자: <art 폴더> <이름>
set -e
art=$1; name=$2
export PATH="$HOME/venvs/anima/bin:/opt/aws/neuron/bin:$PATH"
data=~/nkidnn/prof_cross
rm -rf $data/profiles/global/${name}@latest
neuron-explorer view -n $art/kernel.neff -s $art/profile.ntff --data-path $data --display-name $name --ingest-only > /dev/null 2>&1 || true
ls $data/profiles/global/${name}@latest | head -3
~/venvs/anima/bin/python ~/nkidnn/remote/attention_prof.py $data/profiles/global/${name}@latest 0 2>&1 | head -${3:-90}
