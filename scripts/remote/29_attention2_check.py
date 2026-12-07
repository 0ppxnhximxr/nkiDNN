"""attention2_fm을 시뮬레이터와 Trn2에서 돌려 FP32 PyTorch SDPA, PyTorch BF16, attention_fm과 대조한다. 인스턴스에서 실행한다.

    NEURON_LOGICAL_NC_CONFIG=1 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/29_attention2_check.py --mode sim --heads 3 --tq 300 --tk 200
    NEURON_RT_VISIBLE_CORES=2 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/29_attention2_check.py --mode device --art <dir> [--ref-fm]

입력은 08_attention_check.py와 같다(make_inputs, make_adversarial, --inputs로 실제 활성값 npz [B, H, L, D] bf16).
--ref-fm이면 같은 입력으로 attention_fm도 돌려 오차를 나란히 출력한다(<art>/fm에 NEFF).
--wrong scale|bias|denom은 일부러 틀린 커널 인자를 넘겨 검사가 잡는지 본다:
    scale  softmax_scale을 1.1배로
    bias   score_max를 실제 상한보다 70 낮게(빠른 경로 창 위반 -> check 분모가 잡아야 한다)
합격: 유한, 상대 L2 <= 1.5 x PyTorch BF16 오차, attention_fm을 같이 돌렸으면 그 오차 이하(+1e-4 여유).
"""

import argparse
import importlib.util
import json
import math
import os
import sys
import time

import ml_dtypes
import numpy as np
import torch

sys.path.insert(0, os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/src")))

import nki  # noqa: E402

from nkidnn.kernels.attention import attention_fm, check_denominators  # noqa: E402
from nkidnn.kernels.attention2 import attention2_fm  # noqa: E402

BF16 = ml_dtypes.bfloat16
HERE = os.path.dirname(os.path.abspath(__file__))


def _load_08():
    spec = importlib.util.spec_from_file_location("check08", os.path.join(HERE, "08_attention_check.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["sim", "device"], required=True)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--dh", type=int, default=128)
    p.add_argument("--tq", type=int, default=4096)
    p.add_argument("--tk", type=int, default=4096)
    p.add_argument("--gain", type=float, default=1.5)
    p.add_argument("--peak-frac", type=float, default=0.02)
    p.add_argument("--v-layout", choices=["token", "feature"], default="token")
    p.add_argument("--q-block", type=int, default=512)
    p.add_argument("--score-max", default="cs")
    p.add_argument("--inputs", default=None)
    p.add_argument("--extreme", type=int, default=0)
    p.add_argument("--wrong", choices=["none", "scale", "bias"], default="none")
    p.add_argument("--case", choices=["normal", "adversarial"], default="normal")
    p.add_argument("--art", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--check", action="store_true", help="check=True로 분모도 받아 창을 검사한다")
    p.add_argument("--ref-fm", action="store_true", help="같은 입력으로 attention_fm도 돌린다")
    p.add_argument("--kw", action="append", default=[], help="attention2 추가 인자 key=value")
    p.add_argument("--save", default=None, help="커널 출력을 npz로 저장")
    args = p.parse_args()
    m08 = _load_08()

    if args.inputs:
        d = np.load(os.path.expanduser(args.inputs))
        B, H, Tq, dh = d["q"].shape
        Tk = d["k"].shape[2]
        G = B * H
        q, k, v = (d[n].view(BF16).reshape(G, -1, dh) for n in ("q", "k", "v"))
        if args.extreme:
            qf_, kf_ = q.astype(np.float32), k.astype(np.float32)
            rm = np.stack([(qf_[g] @ kf_[g].T).max(-1) for g in range(G)]) / math.sqrt(dh)
            heads = np.argsort(rm.max(-1) - rm.min(-1))[-2:]
            n = args.extreme
            sel = [np.concatenate([np.argsort(rm[g])[:n], np.argsort(rm[g])[-n:]]) for g in heads]
            q = np.stack([q[g][ix] for g, ix in zip(heads, sel)])
            k, v = k[heads], v[heads]
            G, Tq = 2, 2 * n
    else:
        G, dh, Tq, Tk = args.heads, args.dh, args.tq, args.tk
        if args.case == "adversarial":
            q, k, v = m08.make_adversarial(G, dh, Tq, Tk, args.seed)
        else:
            q, k, v = m08.make_inputs(G, dh, Tq, Tk, args.gain, args.peak_frac, args.seed)
    scale = 1.0 / math.sqrt(dh)

    qt, kt, vt = (torch.from_numpy(x.astype(np.float32)) for x in (q, k, v))
    with torch.inference_mode():
        ref = torch.nn.functional.scaled_dot_product_attention(qt, kt, vt).numpy()
        ref_bf = torch.nn.functional.scaled_dot_product_attention(
            qt.bfloat16(), kt.bfloat16(), vt.bfloat16()).float().numpy()
        sc = torch.einsum("gqd,gkd->gqk", qt, kt) * scale
        row_max = sc.max(-1).values
    qn = np.linalg.norm(q.astype(np.float32), axis=-1)
    kn = np.linalg.norm(k.astype(np.float32), axis=-1)
    cs_bound = float(qn.max() * kn.max() * scale)
    score_max = {"cs": cs_bound, "none": None}.get(args.score_max.lower(), None)
    if args.score_max.lower() not in ("cs", "none"):
        score_max = float(args.score_max)
    if args.wrong == "bias":
        assert score_max is not None, "--wrong bias needs the fast path"
        score_max = float(row_max.min()) + 70.0      # C' - 60 > 가장 낮은 query의 최대 점수: 창 위반

    q_T = np.ascontiguousarray(q.transpose(0, 2, 1).reshape(G * dh, Tq))
    k_T = np.ascontiguousarray(k.transpose(0, 2, 1).reshape(G * dh, Tk))
    if args.v_layout == "token":
        v_in = np.ascontiguousarray(v.transpose(1, 0, 2).reshape(Tk, G * dh))
    else:
        v_in = np.ascontiguousarray(v.transpose(0, 2, 1).reshape(G * dh, Tk))
    kscale = scale * (1.1 if args.wrong == "scale" else 1.0)
    kw = dict(heads=G, score_max=score_max, softmax_scale=kscale, v_layout=args.v_layout, q_block=args.q_block,
              check=args.check)
    for item in args.kw:
        key, val = item.split("=", 1)
        vv = {"true": True, "false": False, "none": None}.get(val.lower(), "x")
        if vv == "x":
            try:
                vv = float(val) if "." in val else int(val)
            except ValueError:
                vv = val
        kw[key] = vv

    info = {"mode": args.mode, "heads": G, "dh": dh, "tq": Tq, "tk": Tk, "v_layout": args.v_layout,
            "wrong": args.wrong, "case": args.case, "kw": args.kw, "inputs": args.inputs,
            "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG", "(unset)"),
            "target": os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE", "(unset)"),
            "score_max": None if score_max is None else round(score_max, 3), "cs_bound": round(cs_bound, 3),
            "row_max_range": [round(float(row_max.min()), 3), round(float(row_max.max()), 3)],
            "gflop": round(4 * G * Tq * Tk * dh / 1e9, 3)}

    def run(kernel, art, kwargs):
        t0 = time.time()
        if args.mode == "sim":
            res = nki.simulate(kernel)(q_T, k_T, v_in, **kwargs)
        else:
            if art:
                os.makedirs(art, exist_ok=True)
                os.environ["NKI_ARTIFACTS_DIR"] = art
            res = nki.execute(kernel, q_T, k_T, v_in, **kwargs)
        dt = round(time.time() - t0, 1)
        if kwargs.get("check"):
            out, den = (np.asarray(x) for x in res)
        else:
            out, den = np.asarray(res), None
        return out.astype(np.float32).reshape(G, dh, Tq).transpose(0, 2, 1), den, dt

    def errs(o):
        diff = o - ref
        per_head = np.linalg.norm(diff.reshape(G, -1), axis=1) / np.linalg.norm(ref.reshape(G, -1), axis=1)
        return {"rel_l2": float(np.linalg.norm(diff) / np.linalg.norm(ref)), "max_abs": float(np.abs(diff).max()),
                "worst_head_rel_l2": float(per_head.max()), "finite": bool(np.isfinite(o).all()),
                "rel_l2_vs_torch_bf16_out": float(np.linalg.norm(o - ref_bf) / np.linalg.norm(ref_bf))}

    o2, den2, info["run_s"] = run(attention2_fm, args.art, kw)
    info["a2"] = errs(o2)
    info["torch_bf16_rel_l2"] = float(np.linalg.norm(ref_bf - ref) / np.linalg.norm(ref))
    info["a2_ratio_to_torch_bf16"] = round(info["a2"]["rel_l2"] / max(info["torch_bf16_rel_l2"], 1e-12), 3)
    if den2 is not None:
        info["den_range_log"] = [round(float(np.log(max(np.nanmin(den2), 1e-45))), 2),
                                 round(float(np.log(max(np.nanmax(den2), 1e-45))), 2)]
        # 분모 자체도 대조한다: sum_k exp(scale*s - C') (빠른 경로) / 일반 경로는 최대값 오프셋이 커널 내부 값이라 범위만 본다.
        if score_max is not None:
            c_prime = math.ceil(float(score_max) / math.log(2.0)) * math.log(2.0)
            with torch.inference_mode():
                den_ref = torch.exp((sc.double() * (kscale / scale)) - c_prime).sum(-1).numpy()
            ok = np.isfinite(den2) & (den_ref > 1e-30)
            info["den_rel_err_max"] = float(np.abs(den2[ok] / den_ref[ok] - 1).max()) if ok.any() else None
        try:
            check_denominators(den2)
            info["den_check"] = "ok"
        except FloatingPointError as e:
            info["den_check"] = str(e)
    if args.ref_fm:
        kw_fm = {k_: v_ for k_, v_ in kw.items() if k_ in ("heads", "score_max", "softmax_scale", "v_layout",
                                                          "q_block", "check")}
        ofm, denfm, info["fm_run_s"] = run(attention_fm, os.path.join(args.art, "fm") if args.art else None, kw_fm)
        info["fm"] = errs(ofm)
        info["a2_vs_fm_rel_l2"] = float(np.linalg.norm(o2 - ofm) / np.linalg.norm(ofm))
        if den2 is not None and denfm is not None:
            okd = np.isfinite(den2) & np.isfinite(denfm) & (np.abs(denfm) > 1e-30)
            info["den_a2_vs_fm_max_rel"] = float(np.abs(den2[okd] / denfm[okd] - 1).max()) if okd.any() else None
    if args.save:
        np.savez(os.path.expanduser(args.save), o2=o2)
    tol = 1.5 * info["torch_bf16_rel_l2"]
    ok = info["a2"]["finite"] and info["a2"]["rel_l2"] <= tol
    if args.ref_fm:
        ok = ok and info["a2"]["rel_l2"] <= info["fm"]["rel_l2"] + 1e-4
    info["pass"] = bool(ok)
    print(json.dumps(info, indent=2))
    sys.exit(0 if info["pass"] else 1)


if __name__ == "__main__":
    main()
