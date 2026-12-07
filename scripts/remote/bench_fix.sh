#!/usr/bin/env bash
# 적대 리뷰 픽서(B1, B2, R1, R2, R6)의 칩 확인. 인스턴스에서 잠금 래퍼 밖에서 부른다(호출마다 스스로 corerun.sh를 건다).
#
#   NKIDNN_SRC=<트랙 사본> NKIDNN_COMMIT=<커밋> bash ~/nkidnn/bench/remote/bench_fix.sh [코어(기본 0)]
#
# 모두 일반 잠금(corerun.sh <코어>)이고 호출 하나가 10분 안에 끝난다. 기록: $NKIDNN_BENCH_OUT/fix(기본 ~/nkidnn/out/bench/fix).
#   1) gate wrong --mode chip --part k/2                       틀린 변형이 모두 CAUGHT, base는 PASS(종료 0)
#   2) R1: LNC 1 줄만 있는 묶음(모두 SKIP) -> 3, 돌아가는 줄 + SKIP인 틀린 변형 -> 3, --filter가 아무것도 안 고름 -> 3,
#      빈 조각 -> 5. B1: base가 보통 줄로 적힌 묶음에 --filter wrong= -> MISSED로 1
#   3) R2: perf 모드에서 expect_ms 줄을 일반 잠금(독점 아님)으로 재면 PERF_INFO로 4
#      R6: 같은 문제를 다시 재면 NEFF 재사용, meta.json의 드라이버 해시를 바꿔 두면 다시 컴파일
# 끝에 "== summary: 이름=종료 코드 ..."와 기대값을 출력한다.
set -u
CORE="${1:-0}"
SRC="${NKIDNN_SRC:?set NKIDNN_SRC}"
B="$(cd "$(dirname "$0")" && pwd)/bench.py"
RUN="$HOME/nkidnn/remote/run.sh"
CR="$HOME/nkidnn/remote/corerun.sh"
OUT="${NKIDNN_BENCH_OUT:-$HOME/nkidnn/out/bench}/fix"
mkdir -p "$OUT"
J="$OUT/results.jsonl"
[ -f "$J" ] && mv "$J" "$J.$(date -u +%Y%m%d%H%M%S)"
rm -rf "$OUT/neff"
rcs=()

call() {
    local tag="$1" want="$2"
    shift 2
    echo "== $tag  $(date -u +%H:%M:%S)"
    NKIDNN_SRC="$SRC" bash "$CR" "$CORE" bash "$RUN" "$B" "$@" 2>&1 \
        | grep -v -E "Warning|warnings.warn|_warn_trace_cache_once|Interpreting as bytes"
    local rc=${PIPESTATUS[0]}
    echo "== $tag rc=$rc (want $want)  $(date -u +%H:%M:%S)"
    rcs+=("$tag=$rc/want$want")
}

call wrong-1/2 0 gate wrong --mode chip --part 1/2 --out "$J"
call wrong-2/2 0 gate wrong --mode chip --part 2/2 --out "$J"

printf 'gemm:D=256,O=384,T=4173,lnc=1\ngemm:D=256,O=384,T=4173,lnc=1,wrong=skip_k\n' > "$OUT/lnc1_only.txt"
printf 'gemm:D=256,O=384,T=4173\ngemm:D=256,O=384,T=4173,lnc=1,wrong=skip_k\n' > "$OUT/wrong_skip.txt"
printf 'gemm:D=256,O=384,T=4173\ngemm:D=256,O=384,T=4173,wrong=skip_k:-1\n' > "$OUT/holes_filter.txt"
call r1-lnc1-only 3 gate "$OUT/lnc1_only.txt" --mode chip --out "$J"
call r1-wrong-skip 3 gate "$OUT/wrong_skip.txt" --mode chip --out "$J"
call r1-filter-nomatch 3 gate wrong --mode chip --filter nomatch --out "$J"
call r1-empty-part 5 gate "$OUT/holes_filter.txt" --mode chip --part 3/3 --out "$J"
call b1-filter 1 gate "$OUT/holes_filter.txt" --mode chip --filter wrong= --out "$J"

P="gemm:D=256,O=384,T=4173"
printf '%s  expect_ms 0.05\n' "$P" > "$OUT/perf_info.txt"
PA=(--mode perf --out "$J" --warmup 2 --iters 5 --rounds 2)
call r2-perf-info 4 gate "$OUT/perf_info.txt" "${PA[@]}"
call r6-reuse 4 gate "$OUT/perf_info.txt" "${PA[@]}"
H=$(NKIDNN_SRC="$SRC" bash "$RUN" "$B" show "$P" 2>/dev/null | awk '/^hash/ {print $2}')
M="$OUT/neff/$H/meta.json"
echo "== meta $M"
python3 - "$M" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
print({k: m.get(k) for k in ("problem", "kernels", "drivers", "call", "nki")})
m["drivers"] = "stale" + m["drivers"][5:]
json.dump(m, open(sys.argv[1], "w"), indent=1)
print("drivers hash set to", m["drivers"], "(as if the driver code had changed)")
EOF
call r6-stale-drivers 4 gate "$OUT/perf_info.txt" "${PA[@]}"
python3 - "$J" <<'EOF'
import json, sys
for ln in open(sys.argv[1]):
    r = json.loads(ln)
    pf = r.get("perf")
    if pf and r.get("gate"):
        print("perf record:", r["time"], "reused", pf.get("reused"), "lock", pf.get("lock"),
              "median_ms", pf.get("median_ms"), "label", r["gate"]["label"])
EOF
echo "== summary: ${rcs[*]}"
