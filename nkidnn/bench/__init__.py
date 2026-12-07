"""검증·측정 도구(benchdnn 꼴): 문제 기술자 한 줄 -> 드라이버 -> 판정 -> 결과 JSONL 한 줄.

    python -m nkidnn.bench run "ffn:D=256,H=1024,L=4173,B=2,lnc=2" --mode sim
    python -m nkidnn.bench gate edges --mode sim -j 6

구성: problem(기술자), drivers/(연산별 입력·기준·모사·커널 호출·틀린 변형), refs(NumPy fp64 기준과 PyTorch BF16
모사), judge(판정), core(문제 하나 실행), gate(묶음, 기대, 병렬), results(JSONL), suites/(묶음 정의).
시뮬레이터 모드는 torch 없이 돈다. 모드: sim(nki.simulate), chip(nki.execute. V-T2에서 칩 검증), perf(V-T2).
"""
