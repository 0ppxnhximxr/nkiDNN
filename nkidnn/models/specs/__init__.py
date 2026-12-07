"""모델별 블록 명세와 배선. 모델 하나에 명세 파일 하나(anima.py, ...)와 배선 파일 하나(anima_wiring.py, ...).

명세 파일은 torch 없이 import된다(WSL 시뮬레이터, 자체 시험). 배선 파일은 기준 구현(torch)에서 커널 입력을 만들고
명세 기반 실행기(nkidnn/models/spec_runner.py)에 넘긴다. 이 파일은 아무것도 import하지 않는다.
"""
