"""head를 묶음으로 나눠 부른 결과가 한 번에 부른 결과와 바이트까지 같은지 칩에서 본다(K2-T6, 2048^2를 head 8개 이하
묶음으로 부르는 경우).

    NKIDNN_SRC=<소스> bash ~/nkidnn/remote/corerun.sh 1 bash ~/nkidnn/remote/run.sh \
        ~/nkidnn/k2-attn/remote/a2_split_same.py --big <head G 꼴 NEFF> --small <head g 꼴 NEFF> [--valid N'] --out <JSONL>

같은 입력(head G개)을 큰 NEFF로 한 번, 작은 NEFF로 G/g번(head 묶음마다 q·k·v를 잘라) 돌려 출력 바이트를 비교한다.
N >= 16384에서는 구간마다 head 하나를 두 코어가 query unit으로 나눠 맡으므로(16384는 head 둘을 코어마다 하나씩)
head 묶음의 크기와 상관없이 head마다 같은 명령열이 돈다. 그래서 같아야 한다.
"""

import argparse
import hashlib
import importlib.util
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("a2probe", os.path.join(HERE, "a2_mask_probe.py"))
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--big", required=True)
    p.add_argument("--small", required=True)
    p.add_argument("--valid", type=int, default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    from nrtpy import NrtpyModel
    dh = 128
    info_b = {n: tuple(t.shape) for n, t in NrtpyModel.load_from_neff(os.path.expanduser(args.big)).input_tensors_info.items()}
    info_s = {n: tuple(t.shape) for n, t in NrtpyModel.load_from_neff(os.path.expanduser(args.small)).input_tensors_info.items()}
    G, N = info_b["q_T"][0] // dh, info_b["q_T"][1]
    g = info_s["q_T"][0] // dh
    assert info_s["q_T"][1] == N and G % g == 0
    valid = args.valid if args.valid is not None else N
    q, k, v = probe.make_inputs(G, dh, N, 1.5, 0.02, 0)
    if valid < N:
        k[:, valid:] = 0
        v[:, valid:] = 0

    def arrs(qq, kk, vv, info):
        q_T, k_T, v_in = probe.to_kernel(qq, kk, vv)
        a = {"q_T": q_T, "k_T": k_T, "v": v_in}
        if "key_mask" in info:
            m = np.zeros(info["key_mask"], dtype=np.float32)
            m[:, :valid] = 1.0
            a["key_mask"] = m
        return a

    ob = probe.run_neff(os.path.expanduser(args.big), arrs(q, k, v, info_b)).reshape(G * dh, N)
    parts = []
    for h0 in range(0, G, g):
        o = probe.run_neff(os.path.expanduser(args.small), arrs(q[h0:h0 + g], k[h0:h0 + g], v[h0:h0 + g], info_s))
        parts.append(o.reshape(g * dh, N))
    os_ = np.concatenate(parts, axis=0)
    a, b = np.ascontiguousarray(ob).view(np.uint8), np.ascontiguousarray(os_).view(np.uint8)
    eq = bool(np.array_equal(a, b))
    diff_rows = int((np.ascontiguousarray(ob).view(np.uint16) != np.ascontiguousarray(os_).view(np.uint16)).any(-1).sum())
    r = dict(big=args.big, small=args.small, G=G, g=g, N=N, valid=valid, bytes_equal=eq, rows_differ=diff_rows,
             sha_big=hashlib.sha256(a.tobytes()).hexdigest()[:16], sha_split=hashlib.sha256(b.tobytes()).hexdigest()[:16])
    print(json.dumps(r), flush=True)
    if args.out:
        with open(os.path.expanduser(args.out), "a") as f:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
