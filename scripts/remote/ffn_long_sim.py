"""K3-T4 시뮬레이터 확인: ffn_glu_fm의 구간 나누기(seg_blocks)가 출력을 바꾸지 않는지(바이트 단위).

    NEURON_LOGICAL_NC_CONFIG=2 bash scripts/sim.sh scripts/remote/ffn_long_sim.py [--expect diff]

작은 폭에서 블록을 여럿 만들고(tok_block 128) 구간 나누기를 끈 판(seg_blocks = 블록 수 이상)과 구간을 억지로 잘게 나눈
판(seg_blocks 1, 2, 3)의 출력을 비교한다. 구간 경계를 틀리게 한 변이 사본(NKIDNN_SRC)에서는 --expect diff로 돌려
적어도 한 경우가 달라야 한다.
"""
import argparse
import os
import sys

SRC = os.environ.get("NKIDNN_SRC")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser(SRC) if SRC else os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import nki  # noqa: E402

from ffn_long import make_args  # noqa: E402
from nkidnn.kernels.ffn_glu import ffn_glu_fm  # noqa: E402

CASES = [
    # (설명, 구성, 커널 인자)
    ("situ fp32 B1", {"D": 256, "H": 512, "T": 2100, "B": 1, "act": "situ", "res": "fp32", "mod": 1, "norm": "rms",
                      "bias": 0}, {"tok_block": 128}),
    ("swiglu bf16 B2 bias nomod", {"D": 384, "H": 640, "T": 1500, "B": 2, "act": "swiglu", "res": "bf16", "mod": 0,
                                   "norm": "rms", "bias": 1}, {"tok_block": 128}),
    ("situ layer bf16 B3 ln_chunk", {"D": 256, "H": 512, "T": 1101, "B": 3, "act": "situ", "res": "bf16", "mod": 1,
                                     "norm": "layer", "bias": 0}, {"tok_block": 128, "ln_chunk": 64}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect", default="same", choices=("same", "diff"))
    a = ap.parse_args()
    n_diff = n = 0
    for desc, c, kw in CASES:
        args, k = make_args(c, kw, np.random.default_rng(3))
        ref = np.asarray(nki.simulate(ffn_glu_fm)(*args.values(), **k, seg_blocks=10 ** 6))
        assert np.isfinite(ref.astype(np.float32)).all(), desc
        for sb in (1, 2, 3):
            out = np.asarray(nki.simulate(ffn_glu_fm)(*args.values(), **k, seg_blocks=sb))
            same = out.dtype == ref.dtype and out.tobytes() == ref.tobytes()
            err = float(np.abs(out.astype(np.float64) - ref.astype(np.float64)).max())
            n += 1
            n_diff += not same
            print(f"{'SAME' if same else 'DIFF'} {desc} seg_blocks={sb} max|d|={err:.3g}", flush=True)
    ok = (n_diff == 0) if a.expect == "same" else (n_diff > 0)
    print(f"SUMMARY {'OK' if ok else 'BAD'} expect={a.expect} diff {n_diff}/{n} "
          f"lnc={os.environ.get('NEURON_LOGICAL_NC_CONFIG')}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
