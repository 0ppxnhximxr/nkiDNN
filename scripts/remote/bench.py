"""인스턴스 입구: NKIDNN_SRC(트랙 사본)를 sys.path 맨 앞에 넣고 `python -m nkidnn.bench`의 main을 부른다.

    # 칩을 쓰지 않는 명령(list, show, denom, sim 모드)
    NKIDNN_SRC=~/nkidnn/bench/src bash ~/nkidnn/remote/run.sh ~/nkidnn/bench/remote/bench.py denom "<문제>"
    # 칩 모드(잠금 래퍼가 코어를 정한다)
    NKIDNN_SRC=~/nkidnn/bench/src bash ~/nkidnn/remote/corerun.sh 0 bash ~/nkidnn/remote/run.sh \
        ~/nkidnn/bench/remote/bench.py gate edges --mode chip
    # 성능 확정(칩 전체 독점, 90초 쉼). NEFF는 먼저 --prepare로 만들어 둔다(모듈 nkidnn/bench/perf.py 참고)
    NKIDNN_SRC=~/nkidnn/bench/src bash ~/nkidnn/remote/corerun.sh --perf 0 bash ~/nkidnn/remote/run.sh \
        ~/nkidnn/bench/remote/bench.py gate known --mode perf
기록 기본 위치는 $NKIDNN_BENCH_OUT, 없으면 ~/nkidnn/out/bench/results.jsonl이다.
"""

import os
import sys

SRC = os.path.abspath(os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/src")))
sys.path.insert(0, SRC)
os.environ.setdefault("NKIDNN_BENCH_OUT", os.path.expanduser("~/nkidnn/out/bench"))

from nkidnn.bench.__main__ import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
