"""검증·측정 도구(benchdnn 꼴): 문제 기술자 한 줄 -> 드라이버 -> 판정 -> 결과 JSONL 한 줄.

    python -m nkidnn.bench run "ffn:D=256,H=1024,L=4173,B=2,lnc=2" --mode sim
    python -m nkidnn.bench gate edges --mode sim -j 6

구성: problem(기술자), drivers/(연산별 입력·기준·모사·커널 호출·틀린 변형·torch BF16·연산량), refs(NumPy fp64 기준과
PyTorch BF16 모사), torchref(실제 torch BF16, 인스턴스), judge(판정), core(문제 하나 실행, 분모 대조), gate(묶음, 기대,
병렬), perf(NEFF와 nrtpy device 시간, 칩 상태), results(JSONL), suites/(묶음 정의).
모드: sim(nki.simulate, torch 없이 WSL에서), chip(TorchNeuron eager 호출, 인스턴스), perf(nki.execute로 만든 NEFF를
nrtpy device로 반복, 인스턴스). 인스턴스 입구는 scripts/remote/bench.py다.
"""
