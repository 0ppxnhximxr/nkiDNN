"""추적된 module.mlir에서 SBUF 할당의 살아 있는 구간을 세어 봉우리와 그때 살아 있는 텐서를 소스 위치별로 보인다(칩 안 씀).

    ~/venvs/anima/bin/python a2_mlir_live.py <art 폴더>/module.mlir [--top 25]

할당(nisa.alloc ... memref<128x...>, sbuf)의 partition당 바이트와, 그 이름이 처음·마지막으로 나오는 줄 번호(프로그램 순서,
스케줄 전)로 구간을 만든다. 컴파일러의 할당기는 스케줄 뒤의 구간을 쓰므로 근사다. 출력: 봉우리 줄과 합(바이트), 봉우리에서
살아 있는 텐서(크기, 구간, 할당한 소스 위치)를 큰 순서로, 그리고 소스 파일별 합.
"""

import argparse
import re
from collections import defaultdict

ALLOC = re.compile(r"%mem_(\d+) = nisa\.alloc[^:]*: memref<([0-9x]+)x(bf16|f32|f16|i32|i8|ui8|f8E4M3FN|f8E5M2|i16|ui32|i64)"
                   r", #nisa\.mem<sbuf>>")
USE = re.compile(r"%mem_(\d+)\b")
LOC = re.compile(r'nkidnn/kernels/([a-z_0-9]+\.py)":(\d+)')
SIZE = {"bf16": 2, "f16": 2, "f32": 4, "i32": 4, "ui32": 4, "i8": 1, "ui8": 1, "f8E4M3FN": 1, "f8E5M2": 1, "i16": 2,
        "i64": 8}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mlir")
    p.add_argument("--top", type=int, default=25)
    args = p.parse_args()
    size, where, first, last = {}, {}, {}, {}
    with open(args.mlir, errors="replace") as f:
        for ln, line in enumerate(f):
            m = ALLOC.search(line)
            if m:
                mid = int(m.group(1))
                dims = [int(x) for x in m.group(2).split("x")]
                n = 1
                for d in dims[1:]:
                    n *= d
                size[mid] = n * SIZE[m.group(3)]
                locs = LOC.findall(line)
                where[mid] = " <- ".join(f"{a}:{b}" for a, b in locs[:4])
                first[mid] = ln
                last[mid] = ln
                continue
            for u in USE.findall(line):
                u = int(u)
                if u in size:
                    last[u] = ln
    ev = defaultdict(int)
    for mid, s in size.items():
        ev[first[mid]] += s
        ev[last[mid] + 1] -= s
    cur, peak, peak_ln = 0, 0, 0
    for ln in sorted(ev):
        cur += ev[ln]
        if cur > peak:
            peak, peak_ln = cur, ln
    live = [mid for mid in size if first[mid] <= peak_ln <= last[mid]]
    live.sort(key=lambda m: -size[m])
    print(f"allocs {len(size)}  peak {peak} B/partition at line {peak_ln}  live {len(live)}")
    byfile = defaultdict(int)
    for mid in live:
        byfile[where[mid].split(":")[0] if where[mid] else "?"] += size[mid]
    print("by file:", dict(sorted(byfile.items(), key=lambda kv: -kv[1])))
    for mid in live[:args.top]:
        print(f"  %mem_{mid:<6} {size[mid]:>7} B  lines {first[mid]}-{last[mid]}  {where[mid]}")


if __name__ == "__main__":
    main()
