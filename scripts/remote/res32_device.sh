#!/usr/bin/env bash
# 잔차 fp32 경로(res32) 칩 검증 전체. 인스턴스에서 실행한다(논리 코어 하나).
#   NKIDNN_SRC=~/nkidnn/r32/src NEURON_RT_VISIBLE_CORES=0 bash ~/nkidnn/remote/res32_device.sh [커널...]
# 커널마다: 실제 활성값(블록 0/13/27, T=8192 B=2)과 stress 입력, 일부러 틀린 변형, T=4096 B=1, 경계 shape
# (T=1000 B=2: 코어 0의 블록 안에 샘플 경계, 코어 1은 부분 토큰 타일). 결과 JSON은 ~/nkidnn/out/res32/check_*_device_*.json
set -u
export NEURON_RT_VISIBLE_CORES=${NEURON_RT_VISIBLE_CORES:-0}
export NKIDNN_SRC=${NKIDNN_SRC:-~/nkidnn/r32/src}
R=~/nkidnn/remote
KS=${*:-"gemm back front cross ffn"}
run() { echo "--- $*"; bash $R/run.sh $R/res32_check.py --mode device "$@" 2>&1 | grep -v -E "^\s*$|nrtpy|Warning|warn" | grep -E "^\[|wrong|all_quality|rror|compiled|Traceback|File " ; }
for k in $KS; do
  echo "=== $k"
  case $k in
    gemm)
      run --kernel gemm --tokens 8192 --wrong
      run --kernel gemm --tokens 1000 ;;
    back)
      run --kernel back --tokens 8192 --batch 2 --halves self,cross --wrong
      run --kernel back --tokens 4096 --batch 1 --halves self,cross --blocks 13
      run --kernel back --tokens 1000 --batch 2 --halves self,cross --blocks 13 ;;
    front)
      run --kernel front --tokens 8192 --batch 2 --halves self,cross,final --wrong
      run --kernel front --tokens 4096 --batch 1 --halves self,cross,final --blocks 13
      run --kernel front --tokens 1000 --batch 2 --halves self,cross,final --blocks 13 ;;
    cross)
      run --kernel cross --tokens 8192 --batch 2 --wrong
      run --kernel cross --tokens 4096 --batch 1 --blocks 13
      run --kernel cross --tokens 1000 --batch 2 --blocks 13
      run --kernel cross --tokens 1000 --batch 2 --blocks 13 --ctx 300 ;;
    ffn)
      run --kernel ffn --tokens 8192 --batch 2 --wrong
      run --kernel ffn --tokens 4096 --batch 1 --blocks 13
      run --kernel ffn --tokens 1000 --batch 2 --blocks 13 ;;
  esac
done
