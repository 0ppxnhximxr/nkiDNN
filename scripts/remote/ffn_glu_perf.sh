#!/usr/bin/env bash
# K3-T2 확정 측정(조용한 칩). 잠금 래퍼의 --perf 안에서 한 번에 부른다.
#   bash ~/nkidnn/remote/corerun.sh --perf 3 bash ~/nkidnn/k3-glu/remote/ffn_glu_perf.sh
# 1) 우리 커널의 프로파일(한 바퀴), 2) 우리 커널과 nkilib mlp SwiGLU 기준선을 번갈아 세 바퀴(nrtpy device).
# NEFF는 미리 만든다: ffn_glu_check.py neff --dir $G <이름>, situ_ref_probe.py mlp --case <경우> --out $O/mlp_<경우>.
set -uo pipefail
R=${R:-$HOME/nkidnn/k3-glu/remote}
O=${O:-$HOME/nkidnn/out/k3-glu}
G=$O/glu/perf
OURS="swiglu_3072_8192_4096 situ_3072_8192_4096 swiglu_3072_8192_4224 situ_3072_8192_4224 situg_3072_8192_4224
      swiglu_4096_12288_4096 swiglu16_4096_12288_4096 swiglu_4096_12288_512 swiglu_4096_12288_128"
date -u +%H:%M:%S
dirs=()
for c in $OURS; do dirs+=("$G/$c"); done
bash ~/nkidnn/remote/run.sh "$R/act_table_probe.py" bench "${dirs[@]}" --profile --iters 5 2>&1 | grep "^== \|^   temp"
alt=()
alt+=("$G/swiglu_3072_8192_4096" "$O/mlp_swiglu_3072_8192_4096" "$G/situ_3072_8192_4096")
alt+=("$G/swiglu_3072_8192_4224" "$O/mlp_swiglu_3072_8192_4224" "$G/situ_3072_8192_4224" "$G/situg_3072_8192_4224")
alt+=("$G/swiglu_4096_12288_4096" "$O/mlp_swiglu_4096_12288_4096" "$G/swiglu16_4096_12288_4096")
alt+=("$G/swiglu_4096_12288_512" "$O/mlp_swiglu_4096_12288_512")
alt+=("$G/swiglu_4096_12288_128" "$O/mlp_swiglu_4096_12288_128")
bash ~/nkidnn/remote/run.sh "$R/act_table_probe.py" bench "${alt[@]}" --rounds 3 --iters 20 2>&1 | grep "^== \|^   temp"
date -u +%H:%M:%S
