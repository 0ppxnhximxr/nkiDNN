#!/usr/bin/env bash
# gdn_chunk_fm의 묶음 크기(hg)·엇갈림 깊이(depth) 변형을 실제 층 0 입력(S 4096)으로 만들고 같은 세션에서 번갈아 잰다.
#   bash ~/nkidnn/te/remote/gdn_variants.sh "4:2 2:4 4:3" [--perf]
# 변형마다 정확성(fp64 대비)을 gdn<태그>_chip_S4096_real.json에 남긴다. 측정은 nkilib gdn_cte(cte_S4096_real)와 함께.
set -uo pipefail
VARS="$1"; PERF="${2:-}"
O=~/nkidnn/out/te/gdn
C=~/nkidnn/remote/corerun.sh
R=~/nkidnn/remote/run.sh
export NKIDNN_SRC=~/nkidnn/te/src
names=()
for v in $VARS; do
    hg=${v%%:*}; dp=${v##*:}; tag="_h${hg}d${dp}"
    bash $C 2 bash $R ~/nkidnn/te/remote/gdn_check.py chip --S 4096 --real --hg $hg --depth $dp --tag $tag 2>&1 | grep -E '"gdn_rel"|Error'
    names+=("gdn$tag")
done
bash $C $PERF 2 bash ~/nkidnn/te/remote/gdn_bench.sh $O S4096_real "${names[@]}" cte
