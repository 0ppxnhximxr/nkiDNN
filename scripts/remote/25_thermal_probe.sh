#!/usr/bin/env bash
# 논리 코어를 하나씩, 그리고 die가 다른 둘을 함께 오래 돌리며 통과 시간·전력·스로틀·온도를 같은 시간축에 기록한다.
# Trn2 인스턴스에서 실행한다. 혼자 도는 코어도 시간이 지나면 스로틀되는지, 온도와 관련이 있는지 본다.
#
#   bash ~/nkidnn/remote/25_thermal_probe.sh [준비 시간(초)]
#
# 구간: 코어0 혼자 0-40초 / 쉼 / 코어2 혼자 50-90초 / 쉼 / 코어 0+2 100-130초 / 쉼 / 코어1 혼자 140-170초
# 결과는 ~/nkidnn/out/sched/ 의 core<n>.jsonl 과 power.jsonl 이다(17_core_schedule_report.py 로도 읽힌다).
set -euo pipefail

LEAD=${1:-150}
OUT=~/nkidnn/out/sched
mkdir -p "$OUT"
rm -f "$OUT"/*.jsonl
T0=$(( $(date +%s) + LEAD ))
echo "$T0" > "$OUT/t0"

python3 ~/nkidnn/remote/power_probe.py --t0 "$T0" --until $(( T0 + 178 )) --out "$OUT/power.jsonl" &
RUN="bash $HOME/nkidnn/remote/run.sh $HOME/nkidnn/remote/17_core_schedule.py --t0 $T0"
NEURON_RT_VISIBLE_CORES=0 $RUN --core 0 --windows "0-40,100-130" > "$OUT/core0.log" 2>&1 &
NEURON_RT_VISIBLE_CORES=2 $RUN --core 2 --windows "50-90,100-130" > "$OUT/core2.log" 2>&1 &
NEURON_RT_VISIBLE_CORES=1 $RUN --core 1 --windows "140-170" > "$OUT/core1.log" 2>&1 &
wait
echo "done t0=$T0"
grep -h ready "$OUT"/core*.jsonl
