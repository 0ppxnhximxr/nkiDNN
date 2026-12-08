#!/usr/bin/env bash
# golden 보호 확인(시뮬레이터, WSL). 저장소를 git이 아닌 사본 /tmp/gtest로 복사해 돌고, 줄마다 기대 종료 코드를 같이
# 출력한다. golden_only 보류(3), 이름 없는 저장 거부(2), 같은 바이트 재저장(0), 같은 이름 대조·저장 거부(2), 코드가
# 바뀐 뒤 덮어쓰기 거부(2), --golden-overwrite만으로도 거부(2, 다른 코드 판이 섞이므로)와 --golden-mixed를 더하면
# 허용(0), 같은 코드의 다른 바이트(GOLDEN_CONFLICT, 1), 모호한 기록(2), 폴더 밖 이름(2), 다른 코드 판으로 새 문제를
# 더하기 거부(2)와 --golden-mixed(0).
#   bash scripts/bench_golden_check.sh
set -u
SRC="$(cd "$(dirname "$0")/.." && pwd)"
T=/tmp/gtest; rm -rf $T; mkdir -p $T; cp -r "$SRC/nkidnn" "$SRC/scripts" $T/; find $T -name __pycache__ -prune -exec rm -rf {} +
cd $T
O=$T/out/r.jsonl
printf 'front:D=256,L=600,B=1,res=fp32\nfront:D=256,L=600,B=1,res=fp32,wrong=xround  golden_only\ngemm:D=256,O=384,T=600\n' > $T/g.txt
run() { local want=$1; shift; echo "== want $want: $*"; OMP_NUM_THREADS=1 bash scripts/sim.sh -m nkidnn.bench "$@" --out $O 2>&1 | grep -v -E "Warn|warn|^\[|^$|^  [a-z]+ " ; echo "rc=${PIPESTATUS[0]} (want $want)"; }
run 3 gate $T/g.txt --mode sim
run 0 gate $T/g.txt --mode sim --skip-golden-only
run 2 gate $T/g.txt --mode sim --skip-golden-only --golden-save
NKIDNN_COMMIT=abc123 run 0 gate $T/g.txt --mode sim --skip-golden-only --golden-save
run 0 gate $T/g.txt --mode sim --skip-golden-only --golden-save g1
run 0 gate $T/g.txt --mode sim --skip-golden-only --golden-save g1
run 0 gate $T/g.txt --mode sim --golden g1
run 2 gate $T/g.txt --mode sim --golden-save g1 --golden g1
echo "# 드라이버 코드를 바꾼다(주석 한 줄)"; echo "# changed" >> nkidnn/bench/drivers/gemm.py
run 2 gate $T/g.txt --mode sim --skip-golden-only --golden-save g1
run 0 gate $T/g.txt --mode sim --golden g1
run 2 gate $T/g.txt --mode sim --skip-golden-only --golden-save g1 --golden-overwrite
run 0 gate $T/g.txt --mode sim --skip-golden-only --golden-save g1 --golden-overwrite --golden-mixed
run 0 gate $T/g.txt --mode sim --golden g1
echo "# 같은 코드에서 기록의 바이트를 바꿔 둔다(비결정성 흉내)"
python3 - $T/out/golden/g1/index.jsonl <<'PY'
import json, sys
p = sys.argv[1]; ls = [json.loads(l) for l in open(p)]
last = {l["key"]: l for l in ls}
k = [k for k in last if "gemm" in k][0]
g = dict(last[k]); g["outputs"] = [dict(g["outputs"][0], sha256="0" * 64)]; g["overwrite"] = True
open(p, "a").write(json.dumps(g) + "\n")
print("tampered", k)
PY
run 1 gate $T/g.txt --mode sim --skip-golden-only --golden-save g1
echo "# 덮어쓰기 표시 없이 다른 바이트 줄을 더한다(모호한 기록)"
python3 - $T/out/golden/g1/index.jsonl <<'PY'
import json, sys
p = sys.argv[1]; ls = [json.loads(l) for l in open(p)]
g = dict(ls[-1]); g["outputs"] = [dict(g["outputs"][0], sha256="1" * 64)]; g.pop("overwrite", None)
open(p, "a").write(json.dumps(g) + "\n")
PY
run 2 gate $T/g.txt --mode sim --golden g1
run 2 gate $T/g.txt --mode sim --skip-golden-only --golden-save ../escape
echo "# 한 이름에 다른 코드 판의 기록을 섞지 않는다(새 문제를 더하는 것도)"
run 0 gate $T/g.txt --mode sim --skip-golden-only --golden-save g3
echo "# changed again" >> nkidnn/bench/drivers/gemm.py
echo 'gemm:D=128,O=256,T=300' > $T/g3.txt
run 2 gate $T/g3.txt --mode sim --golden-save g3
run 0 gate $T/g3.txt --mode sim --golden-save g3 --golden-mixed

