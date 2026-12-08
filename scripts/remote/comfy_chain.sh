#!/usr/bin/env bash
# ComfyUI 노드(comfyui/nkidnn_trn2) 검증 사슬(C2-T1). Trn2 인스턴스에서 실행한다. 주 세션이 건다:
#
#   bash scripts/trn2.sh job comfy-chain 'bash ~/nkidnn/comfy/tree/scripts/remote/comfy_chain.sh'
#
# 트리는 ~/nkidnn/comfy/tree(로컬 워크트리를 scripts/remote/comfy_sync_tree.sh로 올린 것)다. 칩 단계는 하나씩
# corerun.sh <COMFY_CORES>(기본 1-2: die가 다른 논리 코어 둘. CFG 한 쌍이 코어마다 통과 하나)로 잡고, 단계가 실패해도
# 다음으로 간다. 결과:
#   ~/nkidnn/out/comfy/results.jsonl   단계별 판정 줄(50_comfy_node_check.py run / lora-judge)
#   ~/nkidnn/out/comfy/summary.json    단계(A~H)별 pass, 근거 수치, 로그 위치
#   ~/nkidnn/out/comfy/chain.done      끝 표시(내용은 summary의 all_pass)
#   ~/nkidnn/out/comfy/logs/           단계별 로그(서버 로그 포함)
#
# 단계:
#   A  서버를 띄워 1024², 30스텝, CFG 4.5, seed 42, 기준 프롬프트를 노드 그래프로 생성 -> 스크립트 경로와 바이트 동일
#   B  같은 서버에서 프롬프트만 바꿔 한 번 더: 실행기를 다시 만들지 않고 새 첫 호출(컴파일)도 없음. 스텝 시간 기록
#   C  832x1216 한 장: 스크립트 경로와 바이트 동일
#   D  이미지 두 장 배치(DiT 배치 4)와 512토큰을 넘는 긴 프롬프트(조건·비조건이 따로 불린다) 각각 바이트 동일
#   E  합성 rank-4 LoRA(LoraLoaderModelOnly -> 노드): 한 번 통과(1스텝, cfg 1)에서 LoRA가 바꾼 몫이 CPU FP32(같은
#      LoRA)의 몫과 맞고, CPU FP32 대비 오차가 LoRA 없을 때 수준. 세기를 바꾸면 실행기를 다시 만든다
#   F  DiT 내부 패치(HyperTile)를 건 그래프 -> 이름을 밝힌 오류로 끝나고 서버는 살아서 다음 그래프를 돈다
#   G  변이: (가) 타임스텝을 틀리게 넘김, (나) 패치 전 가중치(LoRA 무시). 둘 다 검증에 걸려야 pass
#   H  residual=fp32 노드 경로가 스크립트 경로(--kernel-edges --residual fp32)와 바이트 동일
#
# 환경 변수: NKIDNN_COMFY_TREE, NKIDNN_COMFY_OUT, COMFY_CORES(기본 1-2), COMFY_PORT(기본 8232),
#   COMFY_REUSE_REFS=1(이미 있는 스크립트 경로 latent를 다시 만들지 않는다), COMFY_STAGES(기본 "A B C D E F G H")
set -u

T="${NKIDNN_COMFY_TREE:-$HOME/nkidnn/comfy/tree}"
OUT="${NKIDNN_COMFY_OUT:-$HOME/nkidnn/out/comfy}"
CORES="${COMFY_CORES:-1-2}"
PORT="${COMFY_PORT:-8232}"
STAGES="${COMFY_STAGES:-A B C D E F G H}"
PY="$HOME/venvs/anima/bin/python"
RUNSH="$HOME/nkidnn/remote/run.sh"
CORERUN="$HOME/nkidnn/remote/corerun.sh"
MODELS="$HOME/models/anima/split_files"
LOGS="$OUT/logs"
JSONL="$OUT/results.jsonl"
LORAS="$OUT/loras"
REF="$OUT/script"
CPU="$OUT/cpu"
PROMPTS="$OUT/prompts"
LORA="nkidnn_synth_r4.safetensors"
URL="http://127.0.0.1:$PORT"
LONG_JSON="$T/scripts/remote/quality_set_long.json"
B_PROMPT="a cat sitting on a windowsill, masterpiece, best quality"

has_stage() { case " $STAGES " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
ts() { date -u +%H:%M:%S; }
drv() { TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$PY" "$T/scripts/remote/50_comfy_node_check.py" "$@"; }

# ------------------------------------------------------------------ 서버 세션 (corerun 안에서 이 파일을 다시 부른다)
# SESSION_TREE는 노드 팩(comfyui/)을 가져올 폴더다(변이 세션은 패치한 사본). nkidnn 패키지는 늘 $T의 것을 쓴다:
# 변이는 노드 팩에만 있고, 경로가 같아야 NKI 추적 캐시가 맞아 첫 호출이 몇 초로 끝난다(경로가 다르면 몇 분).
if [ "${1:-}" = "__session" ]; then
    name="$2"
    SESSION_TREE="${SESSION_TREE:-$T}"
    SESSION_RUN="$OUT/run_$name"
    rm -rf "$SESSION_RUN/output"
    mkdir -p "$SESSION_RUN"
    echo "[$(ts)] session $name: nodes=$SESSION_TREE/comfyui nkidnn=$T cores=$NEURON_RT_VISIBLE_CORES"
    NKIDNN_SRC="$T" NKIDNN_COMFY_MODELS="$MODELS" NKIDNN_COMFY_LORAS="$LORAS" NKIDNN_COMFY_RUN="$SESSION_RUN" \
        bash "$SESSION_TREE/comfyui/run_comfyui_trn2.sh" --port "$PORT" > "$LOGS/server_$name.log" 2>&1 &
    SP=$!
    stop_server() { kill "$SP" 2>/dev/null; wait "$SP" 2>/dev/null; }
    trap stop_server EXIT
    if ! drv wait-server --server "$URL" --timeout 900; then
        echo "[$(ts)] session $name: server did not come up (see $LOGS/server_$name.log)"
        exit 1
    fi
    run() { drv run --server "$URL" --output-dir "$SESSION_RUN/output" --jsonl "$JSONL" --timeout 1800 "$@"; }
    case "$name" in
        S1)
            # B는 A와 같은 서버에서 A 다음에 돈다(실행기와 첫 호출을 다시 하지 않는지 본다).
            has_stage A && run --case A --stage A --reference "$REF/trn2/anima_comfyref_A_latent.pt"
            has_stage B && run --case B --stage B --prompt "$B_PROMPT" --require-no-build --require-no-first-call
            has_stage C && run --case C --stage C --width 832 --height 1216 \
                --reference "$REF/trn2/anima_comfyref_C_latent.pt"
            ;;
        S2)
            if has_stage D; then
                run --case D_batch --stage D --batch 2 --reference "$REF/trn2/anima_comfyref_Dbatch_latent.pt"
                run --case D_long --stage D --prompt-json "$LONG_JSON" --prompt-name long_s11 \
                    --reference "$REF/trn2/anima_comfyref_Dlong_latent.pt"
            fi
            if has_stage F; then
                run --case F_hypertile --stage F --hypertile --expect error \
                    --error-contains "nkiDNN Trn2" --error-contains "patches"
                run --case F_after --stage F --steps 2
            fi
            ;;
        S3)
            if has_stage E; then
                run --case E_nolora --stage E --steps 1 --cfg 1.0 --save "$OUT/node/E_nolora.pt"
                run --case E_lora --stage E --steps 1 --cfg 1.0 --lora "$LORA" --lora-strength 1.0 \
                    --require-build --save "$OUT/node/E_lora.pt"
                run --case E_lora2 --stage E --steps 1 --cfg 1.0 --lora "$LORA" --lora-strength 2.0 \
                    --require-build --save "$OUT/node/E_lora2.pt"
            fi
            has_stage H && run --case H_fp32 --stage H --residual fp32 \
                --reference "$REF/trn2/anima_comfyref_H_latent.pt"
            ;;
        Ga)
            run --case G_a --stage G --expect-mismatch --reference "$REF/trn2/anima_comfyref_A_latent.pt"
            ;;
        Gb)
            run --case G_b_nolora --stage aux_G --steps 1 --cfg 1.0 --save "$OUT/node/G_b_nolora.pt"
            run --case G_b_lora --stage aux_G --steps 1 --cfg 1.0 --lora "$LORA" --lora-strength 1.0 \
                --save "$OUT/node/G_b_lora.pt"
            ;;
    esac
    curl -s "$URL/nkidnn/status" > "$LOGS/status_$name.json" || true
    echo "[$(ts)] session $name done"
    exit 0
fi

# ------------------------------------------------------------------ 사슬
SESSION_TREE="$T"
mkdir -p "$LOGS" "$LORAS" "$REF" "$CPU" "$PROMPTS" "$OUT/node"
rm -f "$OUT/chain.done"
[ -f "$JSONL" ] && mv "$JSONL" "$JSONL.prev"
echo "[$(ts)] comfy chain: tree=$T out=$OUT cores=$CORES stages=$STAGES"
(cd "$T" && find comfyui nkidnn -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum) > "$LOGS/tree.sha"

# 0. 합성 LoRA, 긴 프롬프트, CPU FP32 기준(칩을 쓰지 않는다. 뒤 단계와 겹쳐 돈다)
if has_stage E || has_stage G; then
    drv make-lora --out "$LORAS/$LORA" > "$LOGS/make_lora.log" 2>&1
    echo "[$(ts)] make-lora rc=$?"
    ( env -u NEURON_RT_VISIBLE_CORES TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$PY" "$T/scripts/remote/50_comfy_node_check.py" \
          cpu-ref --steps 1 --cfg 1.0 --out "$CPU/E_nolora.pt" > "$LOGS/cpu_nolora.log" 2>&1
      env -u NEURON_RT_VISIBLE_CORES TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$PY" "$T/scripts/remote/50_comfy_node_check.py" \
          cpu-ref --steps 1 --cfg 1.0 --lora "$LORA" --lora-strength 1.0 --loras-dir "$LORAS" \
          --out "$CPU/E_lora.pt" > "$LOGS/cpu_lora.log" 2>&1
      env -u NEURON_RT_VISIBLE_CORES TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$PY" "$T/scripts/remote/50_comfy_node_check.py" \
          cpu-ref --steps 1 --cfg 1.0 --lora "$LORA" --lora-strength 2.0 --loras-dir "$LORAS" \
          --out "$CPU/E_lora2.pt" > "$LOGS/cpu_lora2.log" 2>&1 ) &
    CPU_PID=$!
fi
"$PY" - "$LONG_JSON" "$PROMPTS" <<'EOF'
import json, os, sys
e = [x for x in json.load(open(sys.argv[1], encoding="utf-8")) if x["name"] == "long_s11"][0]
for k in ("prompt", "negative"):
    open(os.path.join(sys.argv[2], f"long_{k}.txt"), "w", encoding="utf-8").write(e[k])
open(os.path.join(sys.argv[2], "long_seed.txt"), "w").write(str(e["seed"]))
EOF

# 1. 스크립트 경로의 기준 latent(11_generate_trn2.py --runner, 같은 트리, 같은 코어 둘)
script_ref() {
    local tag="$1"
    shift
    local lat="$REF/trn2/anima_${tag}_latent.pt"
    if [ "${COMFY_REUSE_REFS:-0}" = 1 ] && [ -f "$lat" ]; then
        echo "[$(ts)] ref $tag: reuse $lat"
        return 0
    fi
    rm -f "$lat"
    "$CORERUN" "$CORES" env NKIDNN_SRC="$T" bash "$RUNSH" "$T/scripts/remote/11_generate_trn2.py" --runner \
        --devices neuron:0,neuron:1 --tag "$tag" --out-root "$REF" "$@" > "$LOGS/ref_$tag.log" 2>&1
    echo "[$(ts)] ref $tag rc=$? $( [ -f "$lat" ] && echo ok || echo MISSING)"
}
if has_stage A || has_stage G; then script_ref comfyref_A; fi
if has_stage C; then script_ref comfyref_C --width 832 --height 1216; fi
if has_stage D; then
    script_ref comfyref_Dbatch --images 2
    script_ref comfyref_Dlong --prompt "$(cat "$PROMPTS/long_prompt.txt")" --negative "$(cat "$PROMPTS/long_negative.txt")" \
        --seed "$(cat "$PROMPTS/long_seed.txt")"
fi
if has_stage H; then script_ref comfyref_H --kernel-edges --residual fp32; fi

# 2. 노드 경로(서버 세션). 세션마다 서버를 새로 띄운다(코어를 오래 쥐지 않게 나눈다).
session() {
    local name="$1"
    shift
    env "$@" "$CORERUN" "$CORES" bash "$T/scripts/remote/comfy_chain.sh" __session "$name" > "$LOGS/session_$name.log" 2>&1
    echo "[$(ts)] session $name rc=$?"
}
if has_stage A || has_stage B || has_stage C; then session S1; fi
if has_stage D || has_stage F; then session S2; fi
if has_stage E || has_stage H; then session S3; fi

# 3. E 판정(CPU FP32 기준이 끝나기를 기다린다)
if [ -n "${CPU_PID:-}" ]; then
    wait "$CPU_PID"
    echo "[$(ts)] cpu refs done ($(ls "$CPU" | tr '\n' ' '))"
fi
if has_stage E; then
    drv lora-judge --case E_judge --stage E --jsonl "$JSONL" --nolora-case E_nolora --lora-case E_lora \
        --lora2-case E_lora2 --cpu-nolora "$CPU/E_nolora.pt" --cpu-lora "$CPU/E_lora.pt" \
        --cpu-lora2 "$CPU/E_lora2.pt" > "$LOGS/judge_E.log" 2>&1
    echo "[$(ts)] E judge rc=$?"
fi

# 4. 변이(트리 사본에 패치를 적용해 서버를 띄운다). 제품 코드에는 시험용 분기가 없다.
mut_tree() {
    local m="$1" patch="$2"
    rm -rf "$OUT/mut/$m"
    mkdir -p "$OUT/mut/$m/tree"
    cp -a "$T/comfyui" "$OUT/mut/$m/tree/"
    if ! patch -p1 -d "$OUT/mut/$m/tree" < "$T/scripts/remote/comfy_mut/$patch" > "$LOGS/mut_$m.patch.log" 2>&1; then
        echo "[$(ts)] mutation $m: patch failed (see $LOGS/mut_$m.patch.log)"
        return 1
    fi
    echo "[$(ts)] mutation $m: applied $patch"
}
if has_stage G; then
    if mut_tree a a_timestep.patch; then
        session Ga SESSION_TREE="$OUT/mut/a/tree"
    else
        echo '{"case": "G_a", "stage": "G", "pass": false, "note": "patch did not apply"}' >> "$JSONL"
    fi
    if mut_tree b b_prepatch_weights.patch; then
        session Gb SESSION_TREE="$OUT/mut/b/tree"
        drv lora-judge --case G_b --stage G --expect-fail --jsonl "$JSONL" --nolora-case G_b_nolora \
            --lora-case G_b_lora --cpu-nolora "$CPU/E_nolora.pt" --cpu-lora "$CPU/E_lora.pt" > "$LOGS/judge_Gb.log" 2>&1
        echo "[$(ts)] G_b judge rc=$?"
    else
        echo '{"case": "G_b", "stage": "G", "pass": false, "note": "patch did not apply"}' >> "$JSONL"
    fi
fi

# 5. 요약
expect=()
for s in $STAGES; do expect+=(--expect-stage "$s"); done
drv summarize --jsonl "$JSONL" --out "$OUT/summary.json" --logs "$LOGS" "${expect[@]}" \
    --extra "tree_sha=$(cut -c1-16 "$LOGS/tree.sha")" --extra "cores=$CORES"
"$PY" -c "import json;print(json.load(open('$OUT/summary.json'))['all_pass'])" > "$OUT/chain.done"
echo "[$(ts)] chain done: all_pass=$(cat "$OUT/chain.done")"
