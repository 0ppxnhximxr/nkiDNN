#!/usr/bin/env bash
# attention2_fm 변형을 칩에서 검증하고 잰다(논리 코어 2만). 변형마다 "이름|29_attention2_check.py 인자".
#   bash ~/nkidnn/remote/attention2_runs.sh "a2_16|--heads 16 --tq 4096 --tk 4096" ...
# NOBENCH=1이면 검증만, NOPROF=1이면 프로파일 적재·분석을 건너뛴다. QUIET=초 만큼 쉬고 잰다(기본 0).
set -uo pipefail
. ~/nkidnn/remote/attention2_quiet.sh
export NEURON_RT_VISIBLE_CORES=${NEURON_RT_VISIBLE_CORES:-2}
base=~/nkidnn/out/attention2/art
data=~/nkidnn/out/attention2/prof
mkdir -p "$base" "$data"
for spec in "$@"; do
    name="${spec%%|*}"; args="${spec#*|}"
    d=$base/$name
    rm -rf "$d"; mkdir -p "$d"
    echo "=================== $name: $args"
    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/29_attention2_check.py --mode device --art "$d" $args > "$d/check.log" 2>&1
    rc=$?
    python3 - "$d/check.log" <<'PY'
import json, sys
t = open(sys.argv[1]).read()
i = t.find("{\n")
if i < 0:
    print(t[-1500:]); sys.exit()
j = json.loads(t[i:t.rfind("}") + 1])
keep = {k: j.get(k) for k in ("gflop", "score_max", "torch_bf16_rel_l2", "a2_ratio_to_torch_bf16", "den_check",
                                "den_rel_err_max", "a2_vs_fm_rel_l2", "den_a2_vs_fm_max_rel", "pass")}
keep["a2"] = {k: round(v, 6) if isinstance(v, float) else v for k, v in j.get("a2", {}).items()}
if "fm" in j:
    keep["fm"] = {k: round(v, 6) if isinstance(v, float) else v for k, v in j["fm"].items()}
print(json.dumps(keep))
PY
    if [ ! -f "$d/kernel.neff" ]; then tail -20 "$d/check.log"; continue; fi
    if [ -n "${NOBENCH:-}" ]; then continue; fi
    [ -n "${QUIET:-}" ] && wait_quiet
    gflop=$(grep '"gflop"' "$d/check.log" | grep -o '[0-9.]*' | head -1)
    if [ -n "${NOPROF:-}" ]; then
        bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/kbench.py "$d/kernel.neff" --gflop "$gflop" --cores "${KCORES:-2}" --iters 20 > "$d/bench.log" 2>&1
    else
        bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/kbench.py "$d/kernel.neff" --gflop "$gflop" --cores "${KCORES:-2}" --iters 20 --profile --all-metrics > "$d/bench.log" 2>&1
    fi
    grep -E '"device_ms_(min|mean)"|pct_of_peak|mfu_estimated_percent"|(tensor|scalar|vector|gpsimd)_engine_active_time_percent"|throttle_activity_[0-9]_(active_time|avg_util_limit)_nc2' "$d/bench.log" | sed 's/device_profile_profile.//' | tr -d ' \n'; echo
    if [ -z "${NOPROF:-}" ] && [ -f "$d/profile.ntff" ]; then
        rm -rf "$data/profiles/global/$name@latest" "$data/profiles/global/$name"
        neuron-explorer view -n "$d/kernel.neff" -s "$d/profile.ntff" --data-path "$data" --display-name "$name" --ingest-only > "$d/ingest.log" 2>&1 || tail -3 "$d/ingest.log"
        ~/venvs/anima/bin/python ~/nkidnn/remote/attention_prof.py "$data/profiles/global/$name@latest" > "$d/prof.txt" 2>&1
        sed -n '1,12p' "$d/prof.txt"
    fi
done
