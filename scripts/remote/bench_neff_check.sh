#!/usr/bin/env bash
# neff 모드(nkidnn/bench/staged.py)의 낡은 NEFF 검사와 eager·neff 동등성. 인스턴스에서 잠금 래퍼 밖에서 부른다.
#
#   NKIDNN_SRC=<트랙 사본> bash ~/nkidnn/bench/remote/bench_neff_check.sh [코어(기본 0)] [이름(기본 fixed)] [eq]
#
# NKIDNN_SRC의 nkidnn을 $NKIDNN_BENCH_OUT/neffcheck/<이름>/src로 복사해 그 사본의 커널을 고장 낸다(원본은 건드리지
# 않는다). 잠금은 run 걸음과 eager 게이트만 쥔다(corerun.sh <코어>, 안의 명령은 timeout 570초).
#   1) prep -> run -> judge                  gemm:D=256,O=384,T=4173이 PASS
#   2) 사본의 nkidnn/kernels/gemm.py에서 gemm_fm의 skip_k=-1 기본값을 skip_k=1로 바꾼다(K 타일 하나를 빼먹는 커널)
#   3) judge --golden-save STALE만          고친 코드: UNJUDGED(종료 1), golden STALE에 저장 없음
#                                            고치기 전 코드: PASS(종료 0), 고장 난 코드의 이름으로 정상 바이트가 저장된다
#   4) run -> judge(prep 없이)              고친 코드: run은 stale(종료 1), judge UNJUDGED(종료 1)
#   5) prep -> run -> judge                  FAIL(비율 약 424, 종료 1)
#   eq) 같은 작은 묶음을 eager(--mode chip)와 neff로 돌려 문제마다 판정, 비율, 출력 바이트를 대조한다
# 끝에 "== summary"로 단계별 종료 코드를 출력한다.
set -u
CORE="${1:-0}"
NAME="${2:-fixed}"
EQ="${3:-}"
SRC0="${NKIDNN_SRC:?set NKIDNN_SRC}"
B="$(cd "$(dirname "$0")" && pwd)/bench.py"
RUN="$HOME/nkidnn/remote/run.sh"
CR="$HOME/nkidnn/remote/corerun.sh"
OUT="${NKIDNN_BENCH_OUT:-$HOME/nkidnn/out/bench}/neffcheck/$NAME"
F="Warning|warnings.warn|_warn_trace_cache_once|Interpreting as bytes"
rm -rf "$OUT"
mkdir -p "$OUT/src"
cp -r "$(eval echo "$SRC0")/nkidnn" "$OUT/src/"
find "$OUT/src" -name __pycache__ -prune -exec rm -rf {} +
SRC="$OUT/src"
J="$OUT/results.jsonl"
echo 'gemm:D=256,O=384,T=4173' > "$OUT/one.txt"
rcs=()

stage() {    # stage <태그> <prep|run|judge> [인자...]
    local tag="$1" st="$2"
    shift 2
    echo "== $tag  $(date -u +%H:%M:%S)"
    if [ "$st" = run ]; then
        NKIDNN_SRC="$SRC" bash "$CR" "$CORE" timeout 570 bash "$RUN" "$B" gate "$OUT/one.txt" --mode neff --stage run \
            --out "$J" "$@" 2>&1 | grep --line-buffered -v -E "$F"
    else
        NKIDNN_SRC="$SRC" bash "$RUN" "$B" gate "$OUT/one.txt" --mode neff --stage "$st" --out "$J" "$@" 2>&1 \
            | grep --line-buffered -v -E "$F"
    fi
    local rc=${PIPESTATUS[0]}
    echo "== $tag rc=$rc"
    rcs+=("$tag=$rc")
}

stage 1-prep prep
stage 1-run run
stage 1-judge judge
python3 - "$SRC/nkidnn/kernels/gemm.py" <<'EOF'
import sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
old = 'st="hw", st_eng="scalar", st_bank=False, skip_k=-1,'
assert s.count(old) == 1, "gemm_fm signature changed; update the mutation"
open(p, "w", encoding="utf-8").write(s.replace(old, old.replace("skip_k=-1", "skip_k=1")))
print("mutated gemm_fm default skip_k=-1 -> skip_k=1")
EOF
stage 3-judge-golden judge --golden-save STALE
G="$OUT/golden/STALE/index.jsonl"
echo "== golden STALE: $( [ -f "$G" ] && wc -l < "$G" || echo 0) record(s)"
stage 4-run run
stage 4-judge judge
stage 5-prep prep
stage 5-run run
stage 5-judge judge
python3 - "$J" <<'EOF'
import json, sys
for ln in open(sys.argv[1]):
    r = json.loads(ln)
    g = r.get("gate") or {}
    nf = r.get("neff") or {}
    print("record:", g.get("label"), r.get("status"), (r.get("judge") or {}).get("max_ratio"), "code", r["code"]["kernels"],
          "neff_key", nf.get("neff_key"), "now", nf.get("neff_key_now"), (r.get("msg") or "")[:90])
EOF

if [ -n "$EQ" ]; then
    E="$OUT/eq"
    mkdir -p "$E"
    cat > "$E/eq.txt" <<'EOF'
gemm:D=256,O=384,T=4173
gemm:D=384,O=640,T=4173,bias=1
gemm:D=64,O=384,T=4173,out=fp32
ffn:D=256,H=1024,L=4173,B=2
ffn:D=256,H=1024,L=4173,B=2,res=fp32,out=fp32
front:D=256,L=4173,B=2
front:D=256,L=4173,B=2,proj=v,res=fp32
back:D=256,L=4173,B=2
back:D=256,L=4173,B=2,res=fp32,out=fp32
cross:D=512,N=512,L=4173,B=2
cross:D=512,N=512,L=4173,B=2,res=fp32,out=fp32
attn:G=4,Tq=4173,kernel=a2
attn:G=4,Tq=4173,path=general,kernel=a2
ffn_glu:D=256,H=512,L=600,act=swiglu,mod=0,inp=bal
ffn_glu:D=256,H=512,L=600,act=situ,ga=6.0,ua=15.0,inp=bal
EOF
    echo "== eq-chip  $(date -u +%H:%M:%S)"
    NKIDNN_SRC="$SRC0" bash "$CR" "$CORE" timeout 570 bash "$RUN" "$B" gate "$E/eq.txt" --mode chip --torch-check none \
        --out "$E/chip.jsonl" 2>&1 | grep --line-buffered -v -E "$F" | grep -E "^gate .*: |^  [A-Z]"
    rcs+=("eq-chip=${PIPESTATUS[0]}")
    for st in prep run judge; do
        echo "== eq-neff-$st  $(date -u +%H:%M:%S)"
        if [ "$st" = run ]; then
            NKIDNN_SRC="$SRC0" bash "$CR" "$CORE" timeout 570 bash "$RUN" "$B" gate "$E/eq.txt" --mode neff --stage run \
                --out "$E/neff.jsonl" 2>&1 | grep --line-buffered -v -E "$F" | grep -E "^gate .*: |^  [A-Za-z]"
        else
            NKIDNN_SRC="$SRC0" bash "$RUN" "$B" gate "$E/eq.txt" --mode neff --stage "$st" --torch-check none \
                --out "$E/neff.jsonl" 2>&1 | grep --line-buffered -v -E "$F" | grep -E "^gate .*: |^  [A-Za-z]"
        fi
        rcs+=("eq-neff-$st=${PIPESTATUS[0]}")
    done
    python3 - "$E/chip.jsonl" "$E/neff.jsonl" <<'EOF'
import json, sys
def load(p):
    d = {}
    for ln in open(p):
        r = json.loads(ln)
        if r.get("gate"):
            d[r["problem"]] = r
    return d
A, B = load(sys.argv[1]), load(sys.argv[2])
same = 0
for k, a in A.items():
    b = B.get(k)
    fa = (a["gate"]["label"], (a.get("judge") or {}).get("max_ratio"), a.get("outputs_sha256"))
    fb = None if b is None else (b["gate"]["label"], (b.get("judge") or {}).get("max_ratio"), b.get("outputs_sha256"))
    ok = fa == fb
    same += ok
    print(f"{'SAME' if ok else 'DIFF'} {fa[0]} ratio {fa[1]} {k[:80]}" + ("" if ok else f"\n     neff: {fb and fb[:2]}"))
print(f"EQ {same}/{len(A)} problems with the same label, ratio and output bytes (eager chip vs neff)")
EOF
fi
echo "== summary: ${rcs[*]}"
