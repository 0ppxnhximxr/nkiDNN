#!/usr/bin/env bash
# ComfyUI 노드 경로와 스크립트 경로(11_generate_trn2.py --runner)의 DiT 호출 시간을 번갈아 잰다. 주 세션이 --perf 창에서 건다:
#
#   bash scripts/trn2.sh job comfy-perf 'bash ~/nkidnn/remote/corerun.sh --perf 1-2 bash ~/nkidnn/comfy/tree/scripts/remote/comfy_perf.sh'
#
# 라운드마다 (가) 서버를 띄워 1024², 30스텝, CFG 4.5 이미지를 COMFY_PERF_IMAGES장(기본 3) 생성하고 서버를 내린다,
# (나) 스크립트 경로로 같은 이미지 한 장을 생성한다. COMFY_PERF_ROUNDS(기본 2)번 되풀이한다. 둘 다 호스트 시간이고
# 같은 구간(ContextCache 조회 + MultiCoreDiT 호출)을 잰다. 노드는 서버의 /nkidnn/status, 스크립트는 그 json의
# dit_call_ms_steady_median(첫 3호출을 뺀 중앙값)이다. 노드는 장마다 첫 3호출을 빼고, 라운드의 첫 장(실행기 만들기와
# 커널 적재)은 뺀다. 프롬프트 처리 전체 시간(elapsed_s)도 같이 남긴다.
# 결과: ~/nkidnn/out/comfy/perf/perf.jsonl, perf.json, perf.done
set -u
T="${NKIDNN_COMFY_TREE:-$HOME/nkidnn/comfy/tree}"
OUT="${NKIDNN_COMFY_OUT:-$HOME/nkidnn/out/comfy}/perf"
PORT="${COMFY_PORT:-8233}"
ROUNDS="${COMFY_PERF_ROUNDS:-2}"
IMAGES="${COMFY_PERF_IMAGES:-3}"
PY="$HOME/venvs/anima/bin/python"
DRV="$T/scripts/remote/50_comfy_node_check.py"
URL="http://127.0.0.1:$PORT"
mkdir -p "$OUT/logs"
rm -f "$OUT/perf.done" "$OUT/perf.jsonl"
echo "perf: cores=${NEURON_RT_VISIBLE_CORES:-unset} cpus=$(taskset -pc $$ | awk '{print $NF}') rounds=$ROUNDS images=$IMAGES"
drv() { TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$PY" "$DRV" "$@"; }

for r in $(seq 1 "$ROUNDS"); do
    run_dir="$OUT/run_r$r"
    rm -rf "$run_dir/output"
    NKIDNN_SRC="$T" NKIDNN_COMFY_MODELS="$HOME/models/anima/split_files" NKIDNN_COMFY_RUN="$run_dir" \
        bash "$T/comfyui/run_comfyui_trn2.sh" --port "$PORT" > "$OUT/logs/server_r$r.log" 2>&1 &
    SP=$!
    if drv wait-server --server "$URL" --timeout 900; then
        for i in $(seq 1 "$IMAGES"); do
            drv run --server "$URL" --output-dir "$run_dir/output" --case "node_r${r}_$i" --stage perf_node \
                --seed $((41 + i)) --jsonl "$OUT/perf.jsonl" > /dev/null
        done
    else
        echo "round $r: server did not come up"
    fi
    kill "$SP" 2>/dev/null
    wait "$SP" 2>/dev/null
    NKIDNN_SRC="$T" bash "$HOME/nkidnn/remote/run.sh" "$T/scripts/remote/11_generate_trn2.py" --runner \
        --devices neuron:0,neuron:1 --tag "perf_r$r" --out-root "$OUT/script" > "$OUT/logs/script_r$r.log" 2>&1
    "$PY" - "$OUT/script/trn2/anima_perf_r$r.json" "$OUT/perf.jsonl" "$r" <<'EOF'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    row = {"case": f"script_r{sys.argv[3]}", "stage": "perf_script", "pass": True,
           "dit": {"steady_median_ms": d.get("dit_call_ms_steady_median"), "first3_ms": d.get("dit_call_ms_first3"),
                   "calls": d.get("dit_calls")}, "elapsed_s": d.get("times", {}).get("sample_s")}
except Exception as e:  # noqa: BLE001
    row = {"case": f"script_r{sys.argv[3]}", "stage": "perf_script", "pass": False, "error": repr(e)}
open(sys.argv[2], "a").write(json.dumps(row) + "\n")
EOF
    echo "round $r done $(date -u +%T)"
done

"$PY" - "$OUT/perf.jsonl" "$OUT/perf.json" <<'EOF'
import json, statistics, sys
rows = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
node = [r for r in rows if r["stage"] == "perf_node"]
node_steady = [r["dit"]["steady_median_ms"] for r in node if not r["case"].endswith("_1") and r.get("dit")
               and r["dit"].get("steady_median_ms")]
script = [r["dit"]["steady_median_ms"] for r in rows if r["stage"] == "perf_script" and r.get("dit")
          and r["dit"].get("steady_median_ms")]
out = {"node_steady_ms": node_steady, "script_steady_ms": script,
       "node_median_ms": statistics.median(node_steady) if node_steady else None,
       "script_median_ms": statistics.median(script) if script else None,
       "node_prompt_elapsed_s": [r.get("elapsed_s") for r in node],
       "node_status": [r.get("status") for r in node]}
if out["node_median_ms"] and out["script_median_ms"]:
    out["node_over_script"] = round(out["node_median_ms"] / out["script_median_ms"], 4)
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps(out))
EOF
date -u +%FT%TZ > "$OUT/perf.done"
