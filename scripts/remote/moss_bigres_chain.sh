#!/usr/bin/env bash
# MOSS-Image 큰 해상도(1456², 2048²) 생성 사슬. 인스턴스에서 백그라운드로 건다(trn2.sh job). 단계가 실패해도 다음으로 간다.
#   moss_bigres_chain.sh <결과 폴더 이름> <항목> [<항목> ...]
#   항목 = 이미지ID:조건통과토큰수:크기한도GB   (한도 0이면 계획기 기본값. 1456²는 20을 주면 stages + head 묶음으로 간다)
#   예: moss_bigres_chain.sh bigres p034_1456x1456_s3002:8409:20 p062_2048x2048_s4003:16512:0
# 항목마다: ① 조건·비조건 길이의 단계 커널을 0 텐서로 미리 컴파일(블록 0 = 빠른 경로, 블록 40 = 일반 경로, 논리 코어 2)
#           ② 논리 코어 1·2에서 50스텝 생성하고 GPU 기준과 대조(moss_trn2_generate.py gen).
# 비조건 통과의 길이는 해상도로 정해진다(빈 부정 프롬프트 + 버킷 128): 2048² 16512, 1456² 8409.
# 결과: ~/nkidnn/out/moss/<폴더>/{warm_*.log, gen_<이미지>.log, img/<이미지><태그>.json}, 끝에 chain.done.
# 이 길이의 호스트 FP32 대조(RSS 20 GB 이상)는 여기서 하지 않는다. 그런 일은 corerun 밖에서 bigcompile 잠금으로 따로 돌린다.
set -u
SRC=${NKIDNN_SRC:-$HOME/nkidnn/src}
export NKIDNN_SRC=$SRC
S=${NKIDNN_SCRIPTS:-$HOME/nkidnn/remote}
OUTDIR=$1; shift
O=$HOME/nkidnn/out/moss/$OUTDIR
RUN="bash $HOME/nkidnn/remote/run.sh"
CR="bash $HOME/nkidnn/remote/corerun.sh"
mkdir -p "$O"
[ -f "$O/chain.done" ] && mv "$O/chain.done" "$O/chain.done.prev"
for item in "$@"; do
    IFS=: read -r img N L <<< "$item"
    case $img in *_2048x2048_*) U=16512; tag=_2048;; *_1456x1456_*) U=8409; tag=_1456;; *) U=$N; tag=_big;; esac
    extra=""; [ "$L" != "0" ] && extra="--size-limit $L"
    for n in $(printf '%s\n' "$N" "$U" | sort -un); do
        [ -f "$O/warm_done_${n}_${L}" ] && continue
        for b in 0 40; do
            echo "== warm N=$n limit=$L block $b $(date -u +%T)"
            $CR 2 /usr/bin/time -v $RUN "$S/moss_trn2_pass.py" warm --tokens "$n" --blocks $b --mask-tail 128 \
                --outdir "$OUTDIR" $extra > "$O/warm_${n}_${L}_$b.log" 2>&1
            echo "RC $? $(grep -a -E 'Maximum resident|Elapsed' "$O/warm_${n}_${L}_$b.log" | tr -s ' ' | tr '\n' ';')"
        done
        touch "$O/warm_done_${n}_${L}"
    done
    echo "== gen $img N=$N limit=$L $(date -u +%T)"
    $CR 1-2 $RUN "$S/moss_trn2_generate.py" gen --images "$img" --buckets 128 --outdir "$OUTDIR" --tag $tag $extra \
        > "$O/gen_${img}.log" 2>&1
    echo "RC $? $(date -u +%T)"
    grep -a -E "trn2_vs_fp32|Error|error" "$O/gen_${img}.log" | cut -c1-400 | tail -3
done
date -u > "$O/chain.done"
