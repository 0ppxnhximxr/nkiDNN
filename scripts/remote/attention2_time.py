"""attention2_fm(또는 attention_fm)을 기준값 없이 한 번 실행해 NEFF만 남긴다(시간 측정용). 인스턴스에서 실행한다.

    NEURON_RT_VISIBLE_CORES=2 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/attention2_time.py --art <dir> --heads 16 --tq 9216 --tk 9216 --kw seg_tiles=none
그다음 kbench.py <dir>/kernel.neff로 잰다. 입력은 08_attention_check.py의 make_inputs(정규화된 q, k)다.
"""

import argparse
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/src")))

import nki  # noqa: E402

from nkidnn.kernels.attention import attention_fm  # noqa: E402
from nkidnn.kernels.attention2 import attention2_fm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--art", required=True)
    p.add_argument("--kernel", choices=["a2", "fm"], default="a2")
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--dh", type=int, default=128)
    p.add_argument("--tq", type=int, default=4096)
    p.add_argument("--tk", type=int, default=4096)
    p.add_argument("--score-max", default="25.5")
    p.add_argument("--kw", action="append", default=[])
    args = p.parse_args()
    spec = importlib.util.spec_from_file_location("check08", os.path.join(HERE, "08_attention_check.py"))
    m08 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m08)
    G, dh, Tq, Tk = args.heads, args.dh, args.tq, args.tk
    q, k, v = m08.make_inputs(G, dh, Tq, Tk, 1.5, 0.02, 0)
    q_T = np.ascontiguousarray(q.transpose(0, 2, 1).reshape(G * dh, Tq))
    k_T = np.ascontiguousarray(k.transpose(0, 2, 1).reshape(G * dh, Tk))
    v_in = np.ascontiguousarray(v.transpose(1, 0, 2).reshape(Tk, G * dh))
    sm = None if args.score_max.lower() == "none" else float(args.score_max)
    kw = dict(heads=G, score_max=sm)
    for item in args.kw:
        key, val = item.split("=", 1)
        vv = {"true": True, "false": False, "none": None}.get(val.lower(), "x")
        if vv == "x":
            try:
                vv = float(val) if "." in val else int(val)
            except ValueError:
                vv = val
        kw[key] = vv
    os.makedirs(args.art, exist_ok=True)
    os.environ["NKI_ARTIFACTS_DIR"] = args.art
    t0 = time.time()
    out = nki.execute(attention2_fm if args.kernel == "a2" else attention_fm, q_T, k_T, v_in, **kw)
    o = np.asarray(out[0] if isinstance(out, tuple) else out).astype(np.float32)
    print(json.dumps({"kernel": args.kernel, "heads": G, "tq": Tq, "tk": Tk, "kw": args.kw,
                      "gflop": round(4 * G * Tq * Tk * dh / 1e9, 3), "finite": bool(np.isfinite(o).all()),
                      "run_s": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
