"""두 NEFF의 명령열이 같은지 본다(칩 안 씀). 키 마스크·exp 오프셋을 넣은 판이 넣기 전과 같은 명령을 내는지 확인한다.

    ~/venvs/anima/bin/python a2_neff_same.py <NEFF 또는 그 폴더 A> <B> [<A2> <B2> ...]

NEFF는 1024바이트 머리 뒤에 tar.gz가 붙은 꼴이다. 안의 파일을 하나씩 해시해 비교하되, 소스 위치만 담는 디버그 파일
(debug_info*, *.dbg)과 컴파일 정보(info.json)는 뺀다(커널 파일 이름·줄 번호가 달라도 바뀐다). 엔진별 명령 파일
(Activation0.bin, DVE0.bin, PE·Pool·SP, DMA 서술자 등)이 모두 같으면 같은 명령열이다. 결과: 쌍마다 JSON 한 줄.
"""

import hashlib
import io
import json
import os
import sys
import tarfile

HEADER = 1024


def contents(path):
    if os.path.isdir(path):
        path = os.path.join(path, "kernel.neff")
    with open(path, "rb") as f:
        raw = f.read()
    out = {}
    with tarfile.open(fileobj=io.BytesIO(raw[HEADER:]), mode="r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            name = m.name.lstrip("./")
            base = os.path.basename(name)
            if base.startswith("debug_info") or base.endswith(".dbg") or base == "info.json":
                continue
            out[name] = hashlib.sha256(tf.extractfile(m).read()).hexdigest()
    return out


def main():
    args = sys.argv[1:]
    assert args and len(args) % 2 == 0, "pairs of NEFF paths (or artifact folders)"
    ok_all = True
    for a, b in zip(args[0::2], args[1::2]):
        ca, cb = contents(a), contents(b)
        diff = sorted(k for k in set(ca) | set(cb) if ca.get(k) != cb.get(k))
        same = not diff
        ok_all &= same
        print(json.dumps({"a": a, "b": b, "files": len(ca), "same": same, "diff": diff[:20],
                          "bins": sorted(k for k in ca if k.endswith(".bin"))[:40] if not same else
                          len([k for k in ca if k.endswith(".bin")])}), flush=True)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
