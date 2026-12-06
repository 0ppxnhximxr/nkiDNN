#!/usr/bin/env bash
# 어텐션 빠른 경로의 안전 여유를 프롬프트·seed 여러 개로 잰다. 인스턴스에서 실행한다.
#
#   NEURON_RT_VISIBLE_CORES=2 bash ~/nkidnn/remote/21_margin_sweep.sh
#
# 빠른 경로는 query마다 softmax 분모의 log가 -60 이상이어야 정확하다(-87 아래면 NaN).
# 11_generate_trn2.py --check-attention 이 30스텝의 모든 어텐션 호출에서 분모 범위를 기록한다.
# 결과 요약은 ~/nkidnn/out/trn2/margin_sweep.txt 에 남는다.
set -uo pipefail

GEN="bash $HOME/nkidnn/remote/run.sh $HOME/nkidnn/remote/11_generate_trn2.py --mode eager --kernels mlp,self_attn,cross_attn --check-attention"
OUT=$HOME/nkidnn/out/trn2
SUMMARY=$OUT/margin_sweep.txt
export NKI_ENABLE_TRACE_CACHE=1
: > "$SUMMARY"

run() {
    local tag=$1 seed=$2 prompt=$3 negative=$4
    if [ "$prompt" = "__default__" ]; then
        $GEN --tag "$tag" --seed "$seed" > "$OUT/$tag.log" 2>&1
    else
        $GEN --tag "$tag" --seed "$seed" --prompt "$prompt" --negative "$negative" > "$OUT/$tag.log" 2>&1
    fi
    "$HOME/venvs/anima/bin/python" - "$OUT/anima_$tag.json" "$tag" "$seed" >> "$SUMMARY" <<'EOF'
import json, sys
path, tag, seed = sys.argv[1:4]
try:
    d = json.load(open(path))
    m = d.get("attention_margins", {})
    row = {k: (v["worst_log_den_min"], max(r["log_den_max"] for r in v["per_block"])) for k, v in m.items()}
    worst = {k: min(v["per_block"], key=lambda r: r["log_den_min"])["block"] for k, v in m.items()}
    print(f"{tag} seed={seed} self(min,max)={row.get('self_attn')} block={worst.get('self_attn')} "
          f"cross(min,max)={row.get('cross_attn')} block={worst.get('cross_attn')} "
          f"prompt={d['prompt']['positive'][:60]!r}")
except Exception as err:
    print(f"{tag} seed={seed} FAILED: {err!r}")
EOF
}

DEFNEG="worst quality, low quality, blurry, jpeg artifacts"
run margin_default_s1234 1234 "__default__" ""
run margin_short 1 "a cat" ""
run margin_empty 2 "" ""
run margin_scenery 3 "masterpiece, best quality, scenery, no humans, vast mountain range at sunset, dramatic clouds, reflective lake, pine forest, volumetric light, highly detailed" "$DEFNEG"
run margin_city 4 "masterpiece, best quality, 2girls, night city street, neon signs, rain, reflections, umbrella, black coat, red scarf, cinematic lighting" "$DEFNEG"
run margin_abstract 5 "abstract geometric pattern, black and white, high contrast, sharp lines, checkerboard, optical illusion" "color, photo, realistic"
cat "$SUMMARY"
