#!/usr/bin/env bash
# res32_bench.py를 여러 커널과 두 shape(T=4096 B=1, T=8192 B=2)에 차례로 돌린다. 인스턴스에서 실행한다.
#   NEURON_RT_VISIBLE_CORES=0 bash ~/nkidnn/remote/res32_bench_all.sh <bf16|fp32> <src> <tag> [compare_tag]
#   KERNELS="ffn cross" SHAPES="4096:1" ... 로 고를 수 있다.
# 결과 JSON은 ~/nkidnn/out/res32/bench_<kernel>_T<T>_B<B>_<x>_<tag>/bench.json
set -u
export NEURON_RT_VISIBLE_CORES=${NEURON_RT_VISIBLE_CORES:-0}
X=$1
SRC=$2
TAG=$3
CMP=${4:-}
KS=${KERNELS:-"gemm back front_cross front_final front_self cross ffn"}
SH=${SHAPES:-"4096:1 8192:2"}
for spec in $SH; do
  T=${spec%%:*}
  B=${spec##*:}
  for k in $KS; do
    extra=""
    [ -n "$CMP" ] && extra="--compare $CMP"
    log=~/nkidnn/out/res32/run_${k}_T${T}_B${B}_${X}_${TAG}.log
    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/res32_bench.py --kernel $k --tokens $T --batch $B --x $X \
      --src $SRC --tag $TAG $extra > $log 2>&1
    python3 - "$log" <<'EOF'
import json, sys
t = open(sys.argv[1]).read()
i = t.find("{")
try:
    r = json.loads(t[i:])
except Exception:
    print(sys.argv[1], "PARSE ERROR", t[-600:].replace("\n", " | "))
    sys.exit(0)
if "compile_error" in r:
    print(r.get("kernel"), "COMPILE ERROR", r["compile_error"][-800:].replace("\n", " | "))
    sys.exit(0)
thr = r.get("throttle_avg_util_limit", {})
act = r.get("active", {})
print(f"{r['kernel']:12s} T={r['T']:5d} B={r['B']} x={r['x']} {r['tag']}: min {r.get('device_ms_min')} ms "
      f"mean {r.get('device_ms_mean')} ({r.get('pct_of_peak')}% peak, mfu {r.get('mfu_profiler')}) "
      f"TE {act.get('tensor')} VE {act.get('vector')} SE {act.get('scalar')} GP {act.get('gpsimd')} DMA {r.get('dma_active')} "
      f"thr {list(thr.values())} finite {r.get('finite')} compile {r.get('compile_execute_s')}s"
      + (f" bit_identical={r.get('all_bit_identical')} {r.get('compare')}" if 'compare' in r else ""))
EOF
  done
done
