"""nkiDNN: Trn2용 DiT 구현과 NKI 커널."""

import hashlib as _hashlib
import os as _os
import time as _time


def _snapshot_sources():
    """이 패키지를 처음 import할 때 nkidnn 패키지 안 모든 .py의 {절대 경로: (sha256, int(mtime), 크기)}를 찍는다.
    nkidnn의 다른 모듈은 패키지 import 뒤에 import되므로, 그 사이에 디스크가 바뀌지 않았다면 이 값이 이 프로세스가 실제로
    실행한 소스다. 장벽 검사 기록의 별칭(nkidnn/spec/barrier.py)이 이 값으로 소스 해시를 만들고, 별칭을 읽고 쓰기 직전에
    디스크와 로드된 모듈의 pyc 머리를 다시 대조한다(K1-T9). 파일 60여 개를 읽는 정도다(약 2 ms)."""
    root = _os.path.dirname(_os.path.abspath(__file__))
    out = {}
    for d, dirs, files in _os.walk(root):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        for n in sorted(files):
            if not n.endswith(".py"):
                continue
            p = _os.path.join(d, n)
            try:
                st = _os.stat(p)
                with open(p, "rb") as f:
                    data = f.read()
            except OSError:
                continue
            out[p] = (_hashlib.sha256(data).hexdigest(), int(st.st_mtime), st.st_size)
    return out


SNAPSHOT_TIME = _time.time()
SOURCE_SNAPSHOT = _snapshot_sources()
