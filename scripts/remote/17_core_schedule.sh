#!/usr/bin/env bash
# 논리 코어 조합별로 DiT 통과 시간과 칩의 전력·스로틀 값을 같은 시간축에 기록한다. 인스턴스에서 실행한다.
#
#   bash ~/nkidnn/remote/17_core_schedule.sh [준비 시간(초)] [구간 길이(초)]
#
# 구간(길이 W): 코어0 혼자 / 0+1 / 0+2 / 0+3 / 쉼 / 넷 전부 / 쉼 / 0+1 다시
# 결과는 ~/nkidnn/out/sched/ 의 core<n>.jsonl 과 power.jsonl 이다.
set -euo pipefail

LEAD=${1:-300}
W=${2:-20}
OUT=~/nkidnn/out/sched
mkdir -p "$OUT"
rm -f "$OUT"/*.jsonl
T0=$(( $(date +%s) + LEAD ))
echo "$T0" > "$OUT/t0"
END=$(( 8 * W ))

w() { echo "$(( $1 * W ))-$(( $2 * W ))"; }

python3 ~/nkidnn/remote/power_probe.py --t0 "$T0" --until $(( T0 + END + 5 )) --out "$OUT/power.jsonl" &
RUN="bash $HOME/nkidnn/remote/run.sh $HOME/nkidnn/remote/17_core_schedule.py --t0 $T0"
NEURON_RT_VISIBLE_CORES=0 $RUN --core 0 --windows "$(w 0 4),$(w 5 6),$(w 7 8)" > "$OUT/core0.log" 2>&1 &
NEURON_RT_VISIBLE_CORES=1 $RUN --core 1 --windows "$(w 1 2),$(w 5 6),$(w 7 8)" > "$OUT/core1.log" 2>&1 &
NEURON_RT_VISIBLE_CORES=2 $RUN --core 2 --windows "$(w 2 3),$(w 5 6)" > "$OUT/core2.log" 2>&1 &
NEURON_RT_VISIBLE_CORES=3 $RUN --core 3 --windows "$(w 3 4),$(w 5 6)" > "$OUT/core3.log" 2>&1 &
wait
echo "done t0=$T0 window=$W"
grep -h ready "$OUT"/core*.jsonl
