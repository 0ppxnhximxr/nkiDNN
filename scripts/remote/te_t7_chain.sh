#!/usr/bin/env bash
# T-T7 마무리 사슬(인스턴스에서 혼자 돈다): 생성 사슬 te-t7-gen2가 끝나기를 기다린 뒤 판정 요약을 json 하나로 쓴다.
#   bash scripts/trn2.sh job te-t7-sum 'bash ~/nkidnn/te/remote/te_t7_chain.sh'
# 단계마다 시작·끝 시각과 종료 코드를 ~/nkidnn/logs/te-t7-chain.log에 한 줄씩 적는다. 한 단계가 실패해도 다음으로 간다.
set -u
LOG=~/nkidnn/logs/te-t7-chain.log
RUN=~/nkidnn/remote/run.sh
T=~/nkidnn/te/remote/te_t7.py
step() {
    local name=$1
    shift
    echo "$(date +%FT%T) start $name" >> "$LOG"
    "$@"
    local rc=$?
    echo "$(date +%FT%T) end $name rc=$rc" >> "$LOG"
}
wait_gen2() {
    while [ ! -f ~/nkidnn/logs/te-t7-gen2.done ]; do sleep 30; done
    return "$(cat ~/nkidnn/logs/te-t7-gen2.done)"
}
step wait_gen2 wait_gen2
step judge_default bash $RUN $T judge
step judge_fused bash $RUN $T judge --tag _fused
step judge_swap bash $RUN $T judge --tag _swap
step compare_fused bash $RUN $T compare --tags "" _fused
step summary bash $RUN $T summary --out ~/nkidnn/out/te/t7/judge.json
