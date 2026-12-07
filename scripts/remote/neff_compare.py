"""두 커널 산출물 폴더(NKI_ARTIFACTS_DIR)의 명령열이 같은지 본다. 칩을 쓰지 않는다.

    python neff_compare.py <폴더 A> <폴더 B>

- kernel.neff: 머리 1024바이트 뒤의 tar를 풀어 파일마다 sha256을 비교한다. 엔진 명령열(*.bin)과 설정(*.json)을 보고,
  소스 위치가 든 디버그 정보(*.dbg)는 따로 센다(소스 줄 번호가 바뀌면 달라지는 것이 정상이다).
- module.mlir(NKI가 컴파일러에 넘기는 프로그램): 위치 정보 loc(...)와 #loc 줄을 지운 뒤 sha256을 비교한다.
같으면 "IDENTICAL", 명령열이 다르면 다른 파일 목록과 "DIFFERENT"를 찍는다.
"""

import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path


def neff_members(path: Path) -> dict:
    """NEFF 안 파일 이름 -> sha256. info.json은 산출물 경로("name")를 빼고 본다."""
    b = path.read_bytes()
    t = tarfile.open(fileobj=io.BytesIO(b[1024:]))
    out = {}
    for m in t.getmembers():
        if m.isfile():
            data = t.extractfile(m).read()
            if m.name == "info.json":
                d = json.loads(data)
                d.pop("name", None)
                data = json.dumps(d, sort_keys=True).encode()
            out[m.name] = hashlib.sha256(data).hexdigest()
    return out


def strip_loc(line: str) -> str:
    """줄에서 위치 정보 loc(...)를 모두 지운다(괄호 깊이와 따옴표 안 괄호를 센다)."""
    out, i, n = [], 0, len(line)
    while i < n:
        j = line.find("loc(", i)
        if j < 0 or (j > 0 and (line[j - 1].isalnum() or line[j - 1] == "_")):
            if j < 0:
                out.append(line[i:])
                break
            out.append(line[i:j + 4])
            i = j + 4
            continue
        out.append(line[i:j].rstrip(" "))
        k, depth, quoted = j + 4, 1, False
        while k < n and depth:
            c = line[k]
            if quoted:
                if c == "\\":
                    k += 1
                elif c == '"':
                    quoted = False
            elif c == '"':
                quoted = True
            elif c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            k += 1
        i = k
    return "".join(out)


def mlir_digest(path: Path):
    h = hashlib.sha256()
    n = 0
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#loc"):
                continue
            h.update(strip_loc(line).encode())
            n += 1
    return h.hexdigest(), n


def main():
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    ma, mb = neff_members(a / "kernel.neff"), neff_members(b / "kernel.neff")
    names = sorted(set(ma) | set(mb))
    diff_code = [n for n in names if not n.endswith(".dbg") and ma.get(n) != mb.get(n)]
    diff_dbg = [n for n in names if n.endswith(".dbg") and ma.get(n) != mb.get(n)]
    code = [n for n in names if not n.endswith(".dbg")]
    print(f"neff members: {len(names)} ({len(code)} non-debug); non-debug differing: {diff_code}")
    print(f"debug-info members differing (source locations): {len(diff_dbg)}")
    bins = [n for n in names if n.endswith(".bin")]
    print(f"instruction/table binaries compared: {len(bins)}, identical: {sum(ma.get(n) == mb.get(n) for n in bins)}")
    res = {"neff_non_debug_identical": not diff_code}
    if (a / "module.mlir").exists() and (b / "module.mlir").exists():
        da, db = mlir_digest(a / "module.mlir"), mlir_digest(b / "module.mlir")
        res["mlir_identical_without_locations"] = da[0] == db[0]
        print(f"module.mlir without locations: {da[0][:16]} ({da[1]} lines) vs {db[0][:16]} ({db[1]} lines)")
    print(res)
    print("IDENTICAL" if all(res.values()) else "DIFFERENT")


if __name__ == "__main__":
    main()
