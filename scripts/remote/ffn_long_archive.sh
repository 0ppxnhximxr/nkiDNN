#!/usr/bin/env bash
# K3-T4: 결과 폴더의 큰 컴파일 산출물(MLIR, 코어별 중간물, 프로파일 NTFF, 적재한 parquet)을 /mnt/scratch로 옮긴다.
# 측정 원자료(json, jsonl, csv, 컴파일 로그, NEFF)는 루트 디스크에 남긴다.
#   bash ~/nkidnn/ffn-long/remote2/ffn_long_archive.sh ~/nkidnn/out/ffn_long /mnt/scratch/ffn-long
set -uo pipefail
SRC=$1
DST=$2
mkdir -p "$DST"
cd "$SRC" || exit 1
for r in r1 r2 r3 r4 neff; do
    [ -d "$r" ] || continue
    find "$r" -mindepth 1 \( -name module.mlir -o -name "nc0?" -o -name "sg0?" -o -name ir_dumps -o -name "*.colz" \
        -o -name "debug_info_*" -o -name profile.ntff -o -name ne -o -name penguin.py \) -prune -print | while read -r p; do
        mkdir -p "$DST/$(dirname "$p")"
        mv "$p" "$DST/$p"
    done
done
du -sh "$SRC" "$DST"
