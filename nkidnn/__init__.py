"""nkiDNN: Trn2용 DiT 구현과 NKI 커널."""

import hashlib as _hashlib
import os as _os


def _snapshot_sources():
    """이 패키지를 처음 import할 때 nkidnn/__init__.py, nkidnn/kernels/*.py, nkidnn/spec/*.py의 sha256을 찍는다
    {절대 경로: sha256}. 커널 모듈은 패키지 import 뒤에 import되므로 이 값이 이 프로세스가 실제로 실행한 소스다(그
    사이에 디스크가 바뀌면 나중 대조에서 다르다고 나온다). 장벽 검사 기록의 별칭(nkidnn/spec/barrier.py)이 이 값으로
    소스 해시를 만들고, 별칭을 읽고 쓰기 직전에 디스크와 다시 대조한다(K1-T9). 파일 수십 개를 읽는 정도라 빠르다."""
    root = _os.path.dirname(_os.path.abspath(__file__))
    out = {}
    for sub in ("", "kernels", "spec"):
        d = _os.path.join(root, sub)
        try:
            names = ["__init__.py"] if sub == "" else sorted(n for n in _os.listdir(d) if n.endswith(".py"))
        except OSError:
            continue
        for n in names:
            p = _os.path.join(d, n)
            try:
                with open(p, "rb") as f:
                    out[p] = _hashlib.sha256(f.read()).hexdigest()
            except OSError:
                pass
    return out


SOURCE_SNAPSHOT = _snapshot_sources()
