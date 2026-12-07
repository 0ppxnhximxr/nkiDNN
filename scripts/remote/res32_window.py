"""프로파일(이미 parquet으로 넣은 것)에서 Tensor Engine의 큰 정체 주변 명령을 엔진별로 적는다. 인스턴스에서 실행한다.

    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/res32_window.py <parquet 폴더> [정체 수] [앞 us] [뒤 us]

<parquet 폴더>는 res32_prof.py가 만든 ~/nkidnn/out/res32/prof/profiles/global/<이름>@latest 다.
물리 코어 0에서 행렬곱 사이 정체가 큰 순서로 고르고, 정체 직전 [앞 us]부터 직후 [뒤 us]까지의 명령을 시간순으로 적는다.
"""

import importlib.util
import os
import sys

import numpy as np


def main():
    spec = importlib.util.spec_from_file_location("ffn_fp8_prof", os.path.expanduser("~/nkidnn/remote/ffn_fp8_prof.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    d = os.path.expanduser(sys.argv[1])
    n_st = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    pre = float(sys.argv[3]) if len(sys.argv) > 3 else 6.0
    post = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
    ins = m.load(d, "Instruction")
    a = ins[ins.pcore_idx == 0]
    t0 = a.start_ts.min()
    mm = a[(a.engine == "Tensor") & (a.opcode == "MATMUL")].sort_values("start_ts")
    st = mm.start_ts.to_numpy()
    fd = mm.free_dimension.fillna(512).to_numpy()
    gaps = st[1:] - st[:-1] - fd[:-1] / m.PE_GHZ
    for i in np.argsort(-gaps)[:n_st]:
        t_hi = st[i + 1]
        lo, hi = t_hi - gaps[i] - pre * 1e3, t_hi + post * 1e3
        print(f"===== stall {gaps[i] / 1e3:.2f} us, next MATMUL at {(t_hi - t0) / 1e3:.2f} us")
        w = a[(a.end_ts >= lo) & (a.start_ts <= hi)].sort_values("start_ts")
        for o in w.itertuples():
            if o.opcode in ("NOP",):
                continue
            print(f"{(o.start_ts - t0) / 1e3:9.2f} {(o.end_ts - o.start_ts):6d}ns {o.engine[:7]:7s} {o.opcode:22s} "
                  f"{str(o.operands)[:110]}")


if __name__ == "__main__":
    main()
