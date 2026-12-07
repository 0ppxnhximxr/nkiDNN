#!/usr/bin/env bash
# attention2_ubench.py의 group들을 돌리고 프로파일에서 case별 간격을 뽑는다. 인스턴스에서, 논리 코어 2에서만.
#   bash ~/nkidnn/remote/attention2_ubench.sh te act dve
set -uo pipefail
export NEURON_RT_VISIBLE_CORES=2
base=~/nkidnn/out/attention2/ubench
data=~/nkidnn/out/attention2/prof
mkdir -p "$base" "$data"
for grp in "$@"; do
    d=$base/$grp
    rm -rf "$d"; mkdir -p "$d"
    echo "=================== $grp"
    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/attention2_ubench.py --group "$grp" --out "$d" > "$d/run.log" 2>&1 || { tail -30 "$d/run.log"; continue; }
    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/kbench.py "$d/kernel.neff" --cores 2 --iters 5 --profile > "$d/bench.log" 2>&1
    grep -E '"device_ms_min"' "$d/bench.log"
    name="a2u_$grp"
    rm -rf "$data/profiles/global/$name@latest" "$data/profiles/global/$name"
    neuron-explorer view -n "$d/kernel.neff" -s "$d/profile.ntff" --data-path "$data" --display-name "$name" --ingest-only > "$d/ingest.log" 2>&1 || tail -5 "$d/ingest.log"
    case $grp in
        te|te2) eng=Tensor; ops=MATMUL ;;
        act) eng=Scalar; ops=ACT ;;
        dve) eng=Vector; ops= ;;
    esac
    ~/venvs/anima/bin/python ~/nkidnn/remote/attention2_uprof.py "$data/profiles/global/$name@latest" "$d/cases.json" "$eng" "$ops"
done
