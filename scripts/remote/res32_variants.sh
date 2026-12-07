#!/usr/bin/env bash
# 잔차 fp32 경로의 DMA 경로 변형을 훑는다(프로파일 없이 kbench 시간만). 인스턴스에서 실행한다.
#   NEURON_RT_VISIBLE_CORES=0 bash ~/nkidnn/remote/res32_variants.sh <목록 파일>
# 목록 파일 한 줄: <kernel> <T> <B> <x> <tag> <kw JSON>   (# 로 시작하면 건너뛴다)
set -u
export NEURON_RT_VISIBLE_CORES=${NEURON_RT_VISIBLE_CORES:-0}
SRC=${SRC:-~/nkidnn/r32/src}
while read -r k T B X tag kw; do
  [ -z "$k" ] && continue
  case "$k" in \#*) continue ;; esac
  log=~/nkidnn/out/res32/var_${k}_T${T}_B${B}_${X}_${tag}.log
  [ -z "${kw:-}" ] && kw="{}"
  bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/res32_bench.py --kernel $k --tokens $T --batch $B --x $X \
    --src $SRC --tag $tag --kw "$kw" --quick > $log 2>&1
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
    print(r.get("kernel"), "COMPILE ERROR", r["compile_error"][-600:].replace("\n", " | "))
    sys.exit(0)
print(f"{r['kernel']:12s} T={r['T']:5d} B={r['B']} x={r['x']} {r['tag']:10s} {json.dumps(r.get('kw'))}: "
      f"min {r.get('device_ms_min')} ms mean {r.get('device_ms_mean')} finite {r.get('finite')}")
EOF
done < "$1"
