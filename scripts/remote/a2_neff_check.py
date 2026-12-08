"""이미 컴파일한 attention2_fm NEFF(a2_ir_same.py가 남긴 것)를 칩에서 돌려 fp64 정확값과 대조한다(K2-T6, 긴 시퀀스).

    NKIDNN_SRC=<소스> bash ~/nkidnn/remote/corerun.sh 1 bash ~/nkidnn/remote/run.sh \
        ~/nkidnn/k2-attn/remote/a2_neff_check.py --neff <폴더>/kernel.neff [--valid 18433] --out <JSONL>

N 20480, head 24는 head마다 점수 행렬이 크므로 head 몇 개(코어마다 앞·뒤 구간의 head)와 query 몇 백 개(unit 경계, 합친
꼬리 unit, GpSimd가 exp를 맡는 열, 채운 query 바로 앞, 무작위)만 fp64로 계산해 비교한다. 입력은 a2_time.py와 같다
(head별 RMS 정규화 x 1.5, 봉우리 2 %, valid가 있으면 채운 키의 k·v를 0으로, 마스크는 앞 valid개가 1). 빠른 경로 NEFF는
a2_ir_same.py의 C = 40·ln2로 컴파일됐고 이 입력의 점수 상한(약 25.5)보다 크다(창 안).
판정: 선택한 (head, query) 행의 상대 L2 <= 1.5 x BF16 모사(a2_mask_probe.ref_head), 출력 전체(채운 query 포함)가 유한.
틀린 기준(scale x 1.05로 만든 fp64 값)과의 대조는 걸러져야 한다(판정 자체의 감도 확인).
"""

import argparse
import importlib.util
import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


probe = _load("a2probe", "a2_mask_probe.py")
window = _load("a2window", "a2_window_probe.py")


def pick_rows(N, n_valid, rng, n_rand=96):
    rows = set()
    for u0, w in window.unit_layout(N):
        if u0 < 1024 or u0 + w > N - 1100:
            rows.update([u0, u0 + 1, u0 + w // 2, u0 + w - 21, u0 + w - 20, u0 + w - 1])
    rows.update([N // 2, N // 2 + 7, n_valid - 1, n_valid - 2, max(0, n_valid - 129)])
    rows.update(rng.choice(n_valid, n_rand, replace=False).tolist())
    return np.array(sorted(r for r in rows if 0 <= r < n_valid))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--neff", required=True)
    p.add_argument("--valid", type=int, default=None, help="유효 키 수(마스크 NEFF)")
    p.add_argument("--heads", default=None, help="대조할 head(쉼표). 기본: 0, G/2-1, G/2, G-1")
    p.add_argument("--out", default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    from nrtpy import NrtpyModel
    model = NrtpyModel.load_from_neff(os.path.expanduser(args.neff))
    info = {n: tuple(t.shape) for n, t in model.input_tensors_info.items()}
    dh = 128
    GD, Tq = info["q_T"]
    Tk = info["k_T"][1]
    assert Tq == Tk, "self attention NEFFs only"
    G, N = GD // dh, Tq
    masked = "key_mask" in info
    valid = args.valid if args.valid is not None else N
    assert masked or valid == N, "--valid needs a masked NEFF"
    q, k, v = probe.make_inputs(G, dh, N, 1.5, 0.02, args.seed)
    if valid < N:
        k[:, valid:] = 0
        v[:, valid:] = 0
    q_T, k_T, v_in = probe.to_kernel(q, k, v)
    arrs = {"q_T": q_T, "k_T": k_T, "v": v_in}
    if masked:
        mk = np.zeros(info["key_mask"], dtype=np.float32)
        mk[:, :valid] = 1.0
        arrs["key_mask"] = mk
    t0 = time.time()
    o = probe.run_neff(os.path.expanduser(args.neff), arrs).reshape(GD, N)
    run_s = round(time.time() - t0, 1)
    out = probe.from_kernel(o, G, dh, N)
    finite_all = bool(np.isfinite(out).all())
    heads = [int(x) for x in args.heads.split(",")] if args.heads else sorted({0, G // 2 - 1, G // 2, G - 1})
    rng = np.random.default_rng(args.seed + 1)
    rows = pick_rows(N, valid, rng)
    scale = 1.0 / math.sqrt(dh)
    e_k = e_emu = e_wrong = nrm = 0.0
    worst = []
    for h in heads:
        kh, vh = k[h, :valid], v[h, :valid]
        ref, emu = probe.ref_head(q[h, rows], kh, vh, scale)
        refw, _ = probe.ref_head(q[h, rows], kh, vh, scale * 1.05)
        kr = out[h, rows]
        e_k += float(((kr - ref) ** 2).sum())
        e_emu += float(((emu - ref) ** 2).sum())
        e_wrong += float(((kr - refw) ** 2).sum())
        nrm += float((ref ** 2).sum())
        rel_row = np.linalg.norm(kr - ref, axis=-1) / np.maximum(np.linalg.norm(ref, axis=-1), 1e-30)
        i = int(np.argmax(rel_row))
        worst.append([h, int(rows[i]), float(rel_row[i])])
    ratio = math.sqrt(e_k / e_emu)
    ratio_wrong = math.sqrt(e_wrong / e_emu)
    r = dict(neff=args.neff, G=G, N=N, masked=masked, valid=valid, heads=heads, n_rows=int(len(rows)), run_s=run_s,
             finite_all=finite_all, rel_l2=math.sqrt(e_k / nrm), emu_rel_l2=math.sqrt(e_emu / nrm),
             ratio_emu=round(ratio, 4), worst_row=worst, wrong_scale_ratio_emu=round(ratio_wrong, 2),
             wrong_caught=bool(ratio_wrong > 1.5))
    r["pass"] = bool(finite_all and ratio <= 1.5 and r["wrong_caught"])
    print(json.dumps(r), flush=True)
    if args.out:
        with open(os.path.expanduser(args.out), "a") as f:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
