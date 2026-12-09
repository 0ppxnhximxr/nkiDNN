#!/usr/bin/env bash
# ComfyUI 노드의 MOSS-Image 검증 사슬. Trn2 인스턴스에서 실행한다. 주 세션이 건다:
#
#   bash scripts/trn2.sh job comfy-moss 'bash ~/nkidnn/comfy/tree/scripts/remote/comfy_moss_chain.sh'
#
# 트리는 ~/nkidnn/comfy/tree(scripts/remote/comfy_sync_tree.sh로 올린 것)다. 단계가 실패해도 다음으로 간다. 결과:
#   $OUT/results.jsonl   단계별 판정 줄(51_comfy_moss_check.py)
#   $OUT/summary.json    단계별 pass와 근거, $OUT/chain.done(끝 표시), $OUT/logs/
#
# 단계(MOSS_STAGES로 고른다. 기본 "K N P M S E"):
#   K  칩 없이: 합친 체크포인트를 ComfyUI가 MOSS-Image로 읽는지, 이름·값·가중치 지문, 토큰화, 잡음, 옵션 해석
#   N  칩 없이: 네이티브 CPU FP32 통과(캡처의 x·t, C32 조건) -> native.pt (P와 겹쳐 뒤에서 돈다. 호스트를 쓴다)
#   P  칩: 같은 통과를 노드로(라이브러리 방식) -> N과 GPU 캡처에 대조. 통과 비율, 바이트 동일(짝 실행, 프롬프트 전환,
#      건너뛰기 옵션), 재빌드 없음
#   M  변이 셋(노드 팩 사본에 패치): 건너뛰기를 조건 통과에 적용, 건너뛰기 무시, 프롬프트가 바뀌어도 옛 텍스트 사용.
#      P의 판정에 걸려야 pass
#   S  서버(HTTP API)로 생성: 텍스트 인코더 노드 + 공식 스케줄 + CFG 3 + 블록 22 건너뛰기, 1024² 50스텝 -> GPU 기준과
#      비율. 같은 그래프를 다시(바이트 동일, 재빌드 없음), 건너뛰기 없는 그래프(비율이 올라야 한다), ComfyUI
#      스케줄러(simple) 그래프, 짝 실행을 끈 서버(NKIDNN_COMFY_PAIRING=0)에서 같은 그래프(바이트 동일)
#   E  오류 경로: LoRA를 건 그래프, residual=bf16 -> 이름을 밝힌 오류로 끝나고 서버가 살아 있다. 거부된 그래프 뒤에
#      올려 둔 실행기를 그대로 쓴다(다시 만들지 않고 같은 latent)
#   B  (기본 목록에 없다) 2048x2048 한 장을 서버로 생성 -> GPU 기준과 비율. 커널이 캐시에 없으면 컴파일이 길다
#
# 환경 변수: NKIDNN_COMFY_TREE, NKIDNN_MOSS_OUT, MOSS_CORES(기본 0-3: DiT는 neuron:0·2, 텍스트 인코더는 neuron:3),
#   MOSS_PORT(기본 8233), MOSS_MODELS(기본 /mnt/scratch/comfy_models), MOSS_STAGES, MOSS_IMAGES(S의 이미지 목록)
set -u

T="${NKIDNN_COMFY_TREE:-$HOME/nkidnn/comfy/tree}"
OUT="${NKIDNN_MOSS_OUT:-$HOME/nkidnn/out/comfy_moss}"
CORES="${MOSS_CORES:-0-3}"
PORT="${MOSS_PORT:-8233}"
STAGES="${MOSS_STAGES:-K N P M S E}"
MODELS="${MOSS_MODELS:-/mnt/scratch/comfy_models}"
IMAGES="${MOSS_IMAGES:-p012:1000 p062:1003 p512:1006}"
PY="$HOME/venvs/anima/bin/python"
RUNSH="$HOME/nkidnn/remote/run.sh"
CORERUN="$HOME/nkidnn/remote/corerun.sh"
LOGS="$OUT/logs"
JSONL="$OUT/results.jsonl"
URL="http://127.0.0.1:$PORT"
DRV="$T/scripts/remote/51_comfy_moss_check.py"
SCRIPT_LAT="$HOME/nkidnn/out/moss/t_t7/latents"
LORA="nkidnn_moss_synth_r4.safetensors"

has_stage() { case " $STAGES " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
ts() { date -u +%H:%M:%S; }
# 칩을 쓰지 않는 걸음(코어를 잡지 않게 NEURON_RT_VISIBLE_CORES를 지운다)
cpu() { env -u NEURON_RT_VISIBLE_CORES TORCH_DEVICE_BACKEND_AUTOLOAD=0 NKIDNN_SRC="$T" "$PY" "$DRV" "$@"; }
drv() { TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$PY" "$DRV" "$@"; }

# ------------------------------------------------------------------ 서버 세션(corerun 안에서 이 파일을 다시 부른다)
if [ "${1:-}" = "__session" ]; then
    name="$2"
    SESSION_RUN="$OUT/run_$name"
    rm -rf "$SESSION_RUN/output"
    mkdir -p "$SESSION_RUN"
    echo "[$(ts)] session $name: tree=$T cores=$NEURON_RT_VISIBLE_CORES pairing=${NKIDNN_COMFY_PAIRING:-1}"
    NKIDNN_SRC="$T" NKIDNN_COMFY_MODELS="$MODELS" NKIDNN_COMFY_RUN="$SESSION_RUN" \
        bash "$T/comfyui/run_comfyui_trn2.sh" --port "$PORT" > "$LOGS/server_$name.log" 2>&1 &
    SP=$!
    stop_server() { kill "$SP" 2>/dev/null; wait "$SP" 2>/dev/null; }
    trap stop_server EXIT
    if ! TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$PY" "$T/scripts/remote/50_comfy_node_check.py" wait-server --server "$URL" --timeout 900; then
        echo "[$(ts)] session $name: server did not come up (see $LOGS/server_$name.log)"
        exit 1
    fi
    run() { drv run --server "$URL" --output-dir "$SESSION_RUN/output" --jsonl "$JSONL" "$@"; }
    img() {   # img <프롬프트:seed> -> 기준 이미지 폴더 이름
        echo "${1%%:*}_1024x1024_s${1##*:}"
    }
    case "$name" in
        S1)
            first=1
            for e in $IMAGES; do
                pid="${e%%:*}"; seed="${e##*:}"; im="$(img "$e")"
                # 공식 구성. 비율은 GPU 공식 그대로(C16 + BF16 DiT)의 차이에 대한 것. 1 이하(GPU BF16보다 FP32에 가깝다)
                run --case "S_$im" --stage S --prompt-id "$pid" --seed "$seed" --ref-image "$im" \
                    --ref-script "$SCRIPT_LAT/$im.pt" --max-ratio 1.0 --require-pairing --save "$OUT/node/$im.pt"
                if [ "$first" = 1 ]; then
                    first=0
                    # 같은 그래프를 다시(model_dir 표기만 바꿔 ComfyUI의 노드 출력 캐시를 피한다): 실행기도 텍스트
                    # 인코더도 다시 만들지 않고 바이트 동일
                    run --case "S_${im}_again" --stage S --prompt-id "$pid" --seed "$seed" --ref-image "$im" \
                        --model-dir "$HOME/models/moss_image/" --same-as "$OUT/node/$im.pt" --require-no-build \
                        --require-pairing
                fi
            done
            # 건너뛰기 없는 그래프(ComfyUI 네이티브의 뜻): 실행기는 그대로, 공식 기준과의 거리는 멀어져야 한다
            run --case S_noskip_p062 --stage S --prompt-id p062 --seed 1003 --skip "" --ref-image p062_1024x1024_s1003 \
                --require-no-build --save "$OUT/node/p062_noskip.pt"
            # ComfyUI 스케줄러(simple) + 건너뛰기 없음: 네이티브 MOSS-Image와 같은 그래프(유한한지, 짝 실행이 되는지)
            run --case S_simple_p062 --stage S --prompt-id p062 --seed 1003 --skip "" --scheduler simple --steps 20 \
                --require-no-build --require-pairing --save "$OUT/node/p062_simple20.pt"
            ;;
        S2)
            # 짝 실행을 끈 서버: 조건·비조건이 차례로 돈다. 최종 latent는 S1과 바이트 동일해야 한다
            for e in $(echo "$IMAGES" | cut -d' ' -f1); do
                pid="${e%%:*}"; seed="${e##*:}"; im="$(img "$e")"
                run --case "S_${im}_unpaired" --stage S --prompt-id "$pid" --seed "$seed" --ref-image "$im" \
                    --same-as "$OUT/node/$im.pt" --require-no-pairing
            done
            ;;
        B1)
            # 2048x2048(16512토큰): 계획기가 단계 커널 + head 묶음 칸을 고른다. 커널은 스크립트 경로가 컴파일해 둔 것을 쓴다
            run --case B_p062_2048x2048_s4003 --stage B --prompt-id p062 --seed 4003 --width 2048 --height 2048 \
                --ref-image p062_2048x2048_s4003 --max-ratio 1.0 --require-pairing --save "$OUT/node/p062_2048.pt"
            ;;
        E1)
            run --case E_before --stage E --prompt-id p012 --seed 1000 --steps 2 --save "$OUT/node/e_before.pt"
            run --case E_lora --stage E --prompt-id p012 --seed 1000 --steps 2 --lora "$LORA" --expect error \
                --error-contains "nkiDNN Trn2" --error-contains "MOSS-Image-Base weights"
            run --case E_bf16 --stage E --prompt-id p012 --seed 1000 --steps 2 --residual bf16 --expect error \
                --error-contains "nkiDNN Trn2" --error-contains "fp32 residual"
            # 거부된 그래프 뒤: 올려 둔 실행기를 그대로 쓰고(다시 만들지 않는다) 같은 latent를 낸다
            run --case E_after --stage E --prompt-id p012 --seed 1000 --steps 2 --model-dir "$HOME/models/moss_image/" \
                --same-as "$OUT/node/e_before.pt" --require-no-build
            ;;
    esac
    curl -s "$URL/nkidnn/status" > "$LOGS/status_$name.json" || true
    echo "[$(ts)] session $name done"
    exit 0
fi

# ------------------------------------------------------------------ 사슬
mkdir -p "$LOGS" "$OUT/node" "$OUT/lib" "$MODELS/diffusion_models" "$MODELS/loras"
rm -f "$OUT/chain.done"
[ -f "$JSONL" ] && mv "$JSONL" "$JSONL.prev"
echo "[$(ts)] comfy moss chain: tree=$T out=$OUT cores=$CORES stages=$STAGES"
(cd "$T" && find comfyui nkidnn -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum) > "$LOGS/tree.sha"

# 0. UNETLoader가 읽을 파일 하나(공식 샤드 셋을 합친다. 임시 디스크)
cpu merge --out "$MODELS/diffusion_models/moss_image_base_bf16.safetensors" > "$LOGS/merge.log" 2>&1
echo "[$(ts)] merge rc=$? $(tail -n 1 "$LOGS/merge.log" | cut -c1-200)"

if has_stage K; then
    cpu keys --case K_keys --stage K --jsonl "$JSONL" --models "$MODELS" --pack "$T/comfyui" \
        --image p012_1024x1024_s1000 --image p062_1024x1024_s1003 --image p512_1024x1024_s1006 > "$LOGS/keys.log" 2>&1
    echo "[$(ts)] K rc=$?"
fi

# N은 호스트만 쓴다. P(칩)와 겹쳐 돌리고 판정 전에 기다린다.
if has_stage N; then
    ( cpu native --case N_native --stage N --jsonl "$JSONL" --models "$MODELS" --out "$OUT/lib/native.pt" \
          > "$LOGS/native.log" 2>&1; echo "[$(ts)] N rc=$?" ) &
    N_PID=$!
fi

lib_node() {   # lib_node <태그> <노드 팩 부모 폴더>
    "$CORERUN" "$CORES" env NKIDNN_SRC="$T" bash "$RUNSH" "$DRV" node --models "$MODELS" --pack "$2" \
        --out "$OUT/lib/node_$1.pt" > "$LOGS/node_$1.log" 2>&1
    echo "[$(ts)] node $1 rc=$?"
}
if has_stage P; then
    rm -f "$OUT/lib/node_main.pt"
    lib_node main "$T/comfyui"
fi

mut_pack() {   # mut_pack <이름> <패치>
    rm -rf "$OUT/mut/$1"
    mkdir -p "$OUT/mut/$1/tree"
    cp -a "$T/comfyui" "$OUT/mut/$1/tree/"
    if ! patch -p1 -d "$OUT/mut/$1/tree" < "$T/scripts/remote/comfy_mut/$2" > "$LOGS/mut_$1.patch.log" 2>&1; then
        echo "[$(ts)] mutation $1: patch failed (see $LOGS/mut_$1.patch.log)"
        return 1
    fi
}
if has_stage M; then
    for m in skip_on_cond skip_ignored stale_context; do
        rm -f "$OUT/lib/node_mut_$m.pt"
        if mut_pack "$m" "moss_$m.patch"; then
            lib_node "mut_$m" "$OUT/mut/$m/tree/comfyui"
        fi
    done
fi

if [ -n "${N_PID:-}" ]; then
    wait "$N_PID"
fi
if has_stage P; then
    cpu judge --case P_node --stage P --jsonl "$JSONL" --native "$OUT/lib/native.pt" --node "$OUT/lib/node_main.pt" \
        > "$LOGS/judge_P.log" 2>&1
    echo "[$(ts)] P judge rc=$?"
fi
if has_stage M; then
    for m in skip_on_cond skip_ignored stale_context; do
        cpu judge --case "M_$m" --stage M --expect-fail --jsonl "$JSONL" --native "$OUT/lib/native.pt" \
            --node "$OUT/lib/node_mut_$m.pt" > "$LOGS/judge_M_$m.log" 2>&1
        echo "[$(ts)] M $m judge rc=$?"
    done
fi

session() {
    local name="$1"
    shift
    env "$@" "$CORERUN" "$CORES" bash "$T/scripts/remote/comfy_moss_chain.sh" __session "$name" > "$LOGS/session_$name.log" 2>&1
    echo "[$(ts)] session $name rc=$?"
}
if has_stage S; then
    session S1 NKIDNN_COMFY_PAIRING=1
    session S2 NKIDNN_COMFY_PAIRING=0
fi
if has_stage B; then
    session B1 NKIDNN_COMFY_PAIRING=1
fi
if has_stage E; then
    cpu make-lora --checkpoint "$MODELS/diffusion_models/moss_image_base_bf16.safetensors" \
        --out "$MODELS/loras/$LORA" > "$LOGS/make_lora.log" 2>&1
    echo "[$(ts)] make-lora rc=$?"
    session E1 NKIDNN_COMFY_PAIRING=1
fi

# 건너뛰기 없는 그래프는 공식 기준에서 멀어져야 한다(같은 이미지의 건너뛰기 있는 실행과 견준다)
if has_stage S; then
    "$PY" - "$JSONL" <<'EOF' >> "$LOGS/judge_noskip.log" 2>&1
import json, sys, time
rows = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
by = {r["case"]: r for r in rows}
a, b = by.get("S_p062_1024x1024_s1003"), by.get("S_noskip_p062")
out = {"case": "S_noskip_judge", "stage": "S", "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
if a and b and a.get("gpu") and b.get("gpu"):
    out["ratio_skip"], out["ratio_noskip"] = a["gpu"]["ratio"], b["gpu"]["ratio"]
    out["pass"] = out["ratio_noskip"] >= 1.5 * out["ratio_skip"]
else:
    out.update({"pass": False, "note": "a run is missing"})
open(sys.argv[1], "a").write(json.dumps(out) + "\n")
print(json.dumps(out))
EOF
fi

expect=()
for s in $STAGES; do expect+=(--expect-stage "$s"); done
# 기대하는 경우: 줄이 없으면(걸음이 안 불렸거나 죽었으면) 그 단계는 실패다.
ecase() { expect+=(--expect-case "$1"); }
has_stage K && ecase K:K_keys
has_stage N && ecase N:N_native
has_stage P && ecase P:P_node
if has_stage M; then for m in skip_on_cond skip_ignored stale_context; do ecase "M:M_$m"; done; fi
if has_stage S; then
    first=1
    for e in $IMAGES; do
        im="${e%%:*}_1024x1024_s${e##*:}"
        ecase "S:S_$im"
        if [ "$first" = 1 ]; then first=0; ecase "S:S_${im}_again"; ecase "S:S_${im}_unpaired"; fi
    done
    ecase S:S_noskip_p062; ecase S:S_simple_p062; ecase S:S_noskip_judge
fi
has_stage B && ecase B:B_p062_2048x2048_s4003
if has_stage E; then for c in E_before E_lora E_bf16 E_after; do ecase "E:$c"; done; fi
cpu summarize --jsonl "$JSONL" --out "$OUT/summary.json" --logs "$LOGS" "${expect[@]}" \
    --extra "tree_sha=$(cut -c1-16 "$LOGS/tree.sha")" --extra "cores=$CORES"
"$PY" -c "import json;print(json.load(open('$OUT/summary.json'))['all_pass'])" > "$OUT/chain.done"
echo "[$(ts)] chain done: all_pass=$(cat "$OUT/chain.done")"
