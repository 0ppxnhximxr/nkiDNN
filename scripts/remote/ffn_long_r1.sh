#!/usr/bin/env bash
# K3-T4 1라운드: 원인 탐침. 컴파일(코어 안 씀, 병렬) -> 일반 잠금으로 시간(nrtpy device) -> 프로파일 몇 개 -> 세마포어 대기 수.
#   bash ~/nkidnn/ffn-long/remote1/ffn_long_r1.sh <결과 루트> <코어>
# BASE = main 7cc69fe의 트리, DEV = 그 트리에 ffn_long_mut/r1_fresh_experiment.patch(구간마다 고른 버퍼만 새로 잡는 실험
# 인자 seg_blocks, seg_fresh)를 건 트리. 고친 판(v1)이 아니다.
set -uo pipefail
ROOT=$1
CORE=${2:-0}
R=$(cd "$(dirname "$0")" && pwd)
BASE=$HOME/nkidnn/ffn-long/base/src
DEV=$HOME/nkidnn/ffn-long/dev1/src
mkdir -p "$ROOT"
date -u +"%F %T build start"
NKIDNN_SRC=$BASE bash ~/nkidnn/remote/run.sh "$R/ffn_long.py" build --root "$ROOT" -j 3 \
  "b4096|T=4096" "b8192|T=8192" "b10240|T=10240" "b11264|T=11264" "b16512|T=16512" "b20480|T=20480" \
  "bH4k_20480|H=4096,T=20480" "bH4k_21504|H=4096,T=21504" \
  "bD2k_15360|D=2048,T=15360" "bD2k_16384|D=2048,T=16384" \
  "btb256_5120|tb=256,T=5120" "btb256_5632|tb=256,T=5632"
NKIDNN_SRC=$DEV bash ~/nkidnn/remote/run.sh "$R/ffn_long.py" build --root "$ROOT" -j 3 \
  "d11264_off|T=11264,seg=1000" "d11264_hn|T=11264,seg=6,fresh=hn" "d11264_ug|T=11264,seg=6,fresh=ug" \
  "d11264_all|T=11264,seg=6" "d20480_hn|T=20480,seg=10,fresh=hn" "d20480_hnug|T=20480,seg=10,fresh=hn+ug" \
  "d20480_all|T=20480,seg=10"
date -u +"%F %T build done"
names="b4096 b8192 b10240 b11264 b16512 b20480 bH4k_20480 bH4k_21504 bD2k_15360 bD2k_16384 btb256_5120 btb256_5632
       d11264_off d11264_hn d11264_ug d11264_all d20480_hn d20480_hnug d20480_all"
dirs=()
for n in $names; do [ -f "$ROOT/$n/kernel.neff" ] && dirs+=("$ROOT/$n"); done
bash ~/nkidnn/remote/corerun.sh "$CORE" bash ~/nkidnn/remote/run.sh "$R/act_table_probe.py" bench "${dirs[@]}" --iters 10 \
  2>&1 | grep "^== \|error"
date -u +"%F %T bench done"
pdirs=()
for n in b10240 b11264 d11264_all d11264_hn; do [ -f "$ROOT/$n/kernel.neff" ] && pdirs+=("$ROOT/$n"); done
bash ~/nkidnn/remote/corerun.sh "$CORE" bash ~/nkidnn/remote/run.sh "$R/act_table_probe.py" bench "${pdirs[@]}" --iters 5 \
  --profile 2>&1 | grep "^== \|error"
date -u +"%F %T profile done"
bash ~/nkidnn/remote/run.sh "$R/a2_shape_prof.py" --root "$ROOT" b10240 b11264 d11264_all d11264_hn 2>&1 \
  | python3 -c "
import json,sys
for ln in sys.stdin:
    try: d=json.loads(ln)
    except Exception: print(ln.strip()[:300]); continue
    for k,v in d.items():
        if k=='columns': continue
        print(k, 'span_ns', v['span_ns'], 'te_waits_self', v['te_waits_self'], 'te_sem_waits', v['te_sem_waits'],
              'engines', {e: (x['n'], x['busy_ns']) for e,x in v['engines'].items()})
"
date -u +"%F %T all done"
