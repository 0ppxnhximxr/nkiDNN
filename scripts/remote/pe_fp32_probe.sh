#!/usr/bin/env bash
# pe_fp32_probe.py: NEFF를 만들고, 각각을 kbench로 따로 잰 뒤 모은다. 잠금 래퍼 안에서 부른다.
set -uo pipefail
O="${1:-$HOME/nkidnn/out/te/pe_probe}"
R=~/nkidnn/remote/run.sh
bash "$R" ~/nkidnn/te/remote/pe_fp32_probe.py build --out "$O" 2>&1 | grep -iE "error|Traceback|failed" | head -8
for d in "$O"/*/; do
    bash "$R" ~/nkidnn/remote/kbench.py "$d/kernel.neff" --iters 30 --warmup 5 --cores 1 > "$d/kbench.json" 2>/dev/null
done
bash "$R" ~/nkidnn/te/remote/pe_fp32_probe.py report --out "$O"
