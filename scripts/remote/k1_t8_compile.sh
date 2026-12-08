# K1-T8 컴파일 탐침(scripts/remote/k1_t8_compile.sh): MOSS 꼴 앞단·뒷단·ffn_glu의 N 8192·16512·20480. 컴파일만 하고 칩은 쓰지 않는다.
# 구성 하나 = 프로세스 하나. /usr/bin/time -v로 시간과 최대 RSS를 잰다. bigcompile 잠금은 최대 RSS가 20 GB 이상으로 재졌거나
# 추정되는 컴파일에만 건다(주 세션 규칙, 2026-12-08 보정). 이 탐침의 앞단·뒷단·ffn_glu는 20480토큰에서도 최대 RSS 4.5 GB(실측)라 걸지 않는다.
# BIG=1로 부르면 모든 구성을 잠금 안에서 돌린다.
#   bash k1_t8_compile.sh   (SRC: 잴 소스 트리. 결과는 $O/compile.jsonl, $O/ctime/<이름>.time)
SRC=~/nkidnn/k1-common/t8base/src
R=~/nkidnn/k1-common/remote
O=~/nkidnn/out/k1-common/t8
mkdir -p $O/ctime
probe() {  # tag case
  local tag=$1 case=$2 n=$3
  local avail=$(free -g | awk '/Mem:/{print $7}')
  echo "== $(date -u +%H:%M:%S) $tag avail=${avail}G"
  local pre=()
  [ "${BIG:-0}" = 1 ] && pre=(flock ~/nkidnn/locks/bigcompile.lock)
  "${pre[@]}" /usr/bin/time -v -o $O/ctime/$tag.time env NKIDNN_SRC=$SRC bash ~/nkidnn/remote/run.sh $R/k1_compile_probe.py \
      "$case" --clean --art ~/nkidnn/out/k1-common/t8/art --out $O/compile.jsonl 2>&1 | grep -E '^\{' | cut -c1-300
  grep -E "Elapsed|Maximum resident" $O/ctime/$tag.time | sed 's/^\s*/    /'
}
for n in 8192 16512 20480; do
  probe front_t128_$n "mask:front:D=3072,L=$n,B=1,res=fp32|tail=128|pads=50|rms" $n
  probe front_t4096_$n "mask:front:D=3072,L=$n,B=1,res=fp32|tail=4096|pads=1000|rms" $n
  probe back_$n "b:back:D=3072,L=$n,B=1,res=fp32,out=fp32" $n
  probe glu_$n "b:ffn_glu:D=3072,H=8192,L=$n,act=situ,ga=6.0,ua=15.0" $n
done
echo T8_COMPILE_DONE
