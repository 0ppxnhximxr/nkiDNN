#!/usr/bin/env bash
# K3-T4 시뮬레이터 변이 확인(WSL). 변이마다 저장소의 nkidnn을 mktemp 폴더에 복사해 패치를 걸고(작업 트리는 건드리지
# 않는다) ffn_long_sim.py(--expect diff)와 long_sim 묶음을 돌린 뒤, 패치를 역적용해 원본과 같아지는지 본다.
#   bash scripts/remote/ffn_long_simmut.sh        (저장소 루트에서, WSL)
# 기대: stale_hn, skip_block은 DIFF와 FAIL(묶음의 pass 줄이 BAD), noseg는 시뮬레이터에서 보이지 않는다(성능 변이).
W=$(pwd)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
for m in stale_hn skip_block noseg; do
    T=$(mktemp -d)
    cp -r "$W/nkidnn" "$T/"
    (cd "$T" && patch -p1 < "$W/scripts/remote/ffn_long_mut/$m.patch" > /dev/null)
    echo "== $m ($T)"
    NKIDNN_SRC=$T NEURON_LOGICAL_NC_CONFIG=2 bash scripts/sim.sh scripts/remote/ffn_long_sim.py --expect diff 2>&1 \
        | grep "SUMMARY\|Traceback\|Error"
    NKIDNN_SRC=$T NEURON_LOGICAL_NC_CONFIG=2 bash scripts/sim.sh scripts/remote/ffn_glu_check.py run --suite long_sim 2>&1 \
        | grep "^OK\|^BAD\|SUMMARY" | cut -c1-60
    (cd "$T" && patch -R -p1 < "$W/scripts/remote/ffn_long_mut/$m.patch" > /dev/null)
    if diff -q "$T/nkidnn/kernels/ffn_glu.py" "$W/nkidnn/kernels/ffn_glu.py" > /dev/null; then
        echo "reverted $m: same as source"
    else
        echo "reverted $m: DIFFERENT"
    fi
done
