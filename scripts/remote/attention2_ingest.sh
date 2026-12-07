#!/usr/bin/env bash
# attention2_time.sh 결과 폴더의 NEFF로 프로파일을 떠서(필요하면) parquet로 적재하고 엔진별 대기 원인을 요약한다.
#   NEURON_RT_VISIBLE_CORES=2 bash ~/nkidnn/remote/attention2_ingest.sh <이름> [time|art]
set -uo pipefail
name="$1"; kind="${2:-time}"
d=~/nkidnn/out/attention2/$kind/$name
data=~/nkidnn/out/attention2/prof
export NEURON_RT_VISIBLE_CORES=${NEURON_RT_VISIBLE_CORES:-2}
if [ ! -f "$d/profile.ntff" ]; then
    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/kbench.py "$d/kernel.neff" --cores 2 --iters 3 --profile > "$d/bench_prof.log" 2>&1
fi
rm -rf "$data/profiles/global/$name@latest" "$data/profiles/global/$name"
neuron-explorer view -n "$d/kernel.neff" -s "$d/profile.ntff" --data-path "$data" --display-name "$name" --ingest-only > "$d/ingest.log" 2>&1 || tail -3 "$d/ingest.log"
P=$data/profiles/global/$name@latest
~/venvs/anima/bin/python ~/nkidnn/remote/attention_prof.py "$P" > "$d/prof.txt" 2>&1
sed -n '1,12p' "$d/prof.txt"
grep -A14 "issue interval" "$d/prof.txt"
for e in Tensor Scalar Vector GpSimd; do
    echo "== $e waits"
    ~/venvs/anima/bin/python ~/nkidnn/remote/attention_gaps.py "$P" $e 60 1 2>&1 | grep -E "^\S+\s+S\[|total" | head -6
done
