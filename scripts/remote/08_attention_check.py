"""attention_fm 커널을 시뮬레이터와 Trn2에서 돌려 FP32 PyTorch SDPA와 대조한다. 인스턴스에서 실행한다.

    NEURON_LOGICAL_NC_CONFIG=1 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/08_attention_check.py --mode sim --heads 3 --tq 300 --tk 200
    NEURON_RT_VISIBLE_CORES=3 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/08_attention_check.py --mode device --art <dir>

입력은 Anima처럼 head별 RMS 정규화 뒤 이득(gain)을 곱한 q, k다. 일부 key는 어떤 query와 거의
같은 방향으로 만들어 점수 봉우리가 생기게 한다(점수가 수 단위 이상으로 퍼진다).
score_max는 실제 데이터의 코시-슈바르츠 상한 max||q|| max||k|| scale로 준다.
--wrong scale은 일부러 틀린 scale을 넘겨 검사가 오류를 잡는지 본다.
합격: 상대 L2 오차 <= 0.6%. 같은 연산을 PyTorch BF16으로 한 오차와의 비도 함께 출력한다.
"""

import argparse
import json
import math
import os
import sys
import time

import ml_dtypes
import numpy as np
import torch

# NKIDNN_SRC로 다른 사본의 커널을 시험할 수 있다(돌고 있는 작업과 섞이지 않게).
sys.path.insert(0, os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/src")))

import nki  # noqa: E402

from nkidnn.kernels.attention import attention_fm  # noqa: E402

try:  # 예전 커널(대조용)에는 없다
    from nkidnn.kernels.attention import check_denominators  # noqa: E402
except ImportError:
    check_denominators = None

BF16 = ml_dtypes.bfloat16


def make_inputs(G, dh, Tq, Tk, gain, peak_frac, seed):
    rng = np.random.default_rng(seed)

    def rms_norm(x):
        return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6)

    q = rms_norm(rng.standard_normal((G, Tq, dh))) * gain
    k = rms_norm(rng.standard_normal((G, Tk, dh))) * gain
    # 일부 key를 무작위 query 방향으로 돌려 봉우리를 만든다.
    n_peak = int(peak_frac * Tk)
    if n_peak > 0:
        for g in range(G):
            idx_k = rng.choice(Tk, n_peak, replace=False)
            idx_q = rng.choice(Tq, n_peak, replace=True)
            mix = rng.uniform(0.3, 1.0, size=(n_peak, 1))
            k[g, idx_k] = rms_norm(mix * q[g, idx_q] / gain + (1 - mix) * rng.standard_normal((n_peak, dh))) * gain
    v = rng.standard_normal((G, Tk, dh))
    to_bf = lambda x: x.astype(np.float32).astype(BF16)
    return to_bf(q), to_bf(k), to_bf(v)


def make_adversarial(G, dh, Tq, Tk, seed):
    """일반 경로를 깨려고 만든 입력. key마다 공통 방향 e 성분이 크고, query는 세 무리다.

    - 25 %: -e 방향(모든 key와 반대). 행 최대 점수가 약 -75로, 노름으로 구한 상한보다 170 넘게 낮다.
    - 25 %: 어떤 key의 3.2배. 행 최대 점수가 약 +150인 봉우리.
    - 50 %: 보통 크기의 무작위 query.
    한 head 안에서 행 최대 점수가 200 넘게 퍼진다.
    """
    rng = np.random.default_rng(seed)
    q = np.empty((G, Tq, dh))
    k = np.empty((G, Tk, dh))
    for g in range(G):
        e = rng.standard_normal(dh)
        e /= np.linalg.norm(e)
        k[g] = 20.0 * e + rng.standard_normal((Tk, dh))
        kind = rng.integers(0, 4, size=Tq)              # 0: 반대, 1: 봉우리, 2-3: 보통
        anti = -50.0 * e + 0.3 * rng.standard_normal((Tq, dh))
        peak = 3.2 * k[g, rng.integers(0, Tk, size=Tq)]
        norm = 1.5 * rng.standard_normal((Tq, dh))
        q[g] = np.where((kind == 0)[:, None], anti, np.where((kind == 1)[:, None], peak, norm))
    v = rng.standard_normal((G, Tk, dh))
    to_bf = lambda x: x.astype(np.float32).astype(BF16)
    return to_bf(q), to_bf(k), to_bf(v)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["sim", "device"], required=True)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--dh", type=int, default=128)
    p.add_argument("--tq", type=int, default=4096)
    p.add_argument("--tk", type=int, default=4096)
    p.add_argument("--gain", type=float, default=1.5, help="정규화한 q, k에 곱하는 이득. 점수 표준편차는 대략 gain^2")
    p.add_argument("--peak-frac", type=float, default=0.02)
    p.add_argument("--v-layout", choices=["token", "feature"], default="token")
    p.add_argument("--q-block", type=int, default=512)
    p.add_argument("--score-max", default="cs", help="'cs'면 데이터의 코시-슈바르츠 상한, 'none'이면 일반 경로(커널이 query별로 구함), 숫자면 그 값")
    p.add_argument("--inputs", default=None, help="실제 활성값 npz(q, k, v [B, H, L, D] bf16). 주면 --heads/--tq/--tk를 덮어쓴다")
    p.add_argument("--wrong", choices=["none", "scale"], default="none")
    p.add_argument("--case", choices=["normal", "adversarial"], default="normal", help="합성 입력의 종류")
    p.add_argument("--extreme", type=int, default=0,
                   help="실제 입력에서 행 최대값의 폭이 가장 큰 head 2개만 남기고, head마다 행 최대값이 가장 "
                        "낮은 query와 가장 높은 query를 이 수만큼씩 고른다(시뮬레이터용 축소판)")
    p.add_argument("--art", default=None, help="device 모드에서 NEFF를 남길 폴더(NKI_ARTIFACTS_DIR)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--kw", action="append", default=[], help="커널 추가 인자 key=value (정수·불리언·실수)")
    args = p.parse_args()

    if args.inputs:
        d = np.load(os.path.expanduser(args.inputs))
        B, H, Tq, dh = d["q"].shape
        Tk = d["k"].shape[2]
        G = B * H
        # np.savez는 bf16을 2바이트 void로 저장한다. 같은 비트를 bf16으로 다시 본다.
        q, k, v = (d[n].view(BF16).reshape(G, -1, dh) for n in ("q", "k", "v"))
        if args.extreme:
            # 폭이 큰 head와 극단의 query만 남긴다. key와 value는 그대로 둔다.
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
            q, k, v = make_adversarial(G, dh, Tq, Tk, args.seed)
        else:
            q, k, v = make_inputs(G, dh, Tq, Tk, args.gain, args.peak_frac, args.seed)
    scale = 1.0 / math.sqrt(dh)

    # 기준: 같은 bf16 값을 fp32로 올려 PyTorch SDPA(CPU)로 계산한다.
    qt, kt, vt = (torch.from_numpy(x.astype(np.float32)) for x in (q, k, v))
    with torch.inference_mode():
        ref = torch.nn.functional.scaled_dot_product_attention(qt, kt, vt).numpy()
        ref_bf = torch.nn.functional.scaled_dot_product_attention(
            qt.bfloat16(), kt.bfloat16(), vt.bfloat16()).float().numpy()
        s = torch.einsum("gqd,gkd->gqk", qt, kt) * scale
        row_max = s.max(-1).values
    qn = np.linalg.norm(q.astype(np.float32), axis=-1)
    kn = np.linalg.norm(k.astype(np.float32), axis=-1)
    cs_bound = float(qn.max() * kn.max() * scale)
    # query별 코시-슈바르츠 상한과 실제 행 최대값의 차(일반 경로가 정확하려면 대략 75 이하여야 한다)
    kn_head = kn.max(-1, keepdims=True)
    cs_gap = float((qn * kn_head * scale - row_max.numpy()).max())
    score_max = {"cs": cs_bound, "none": None}.get(args.score_max.lower(), None)
    if args.score_max.lower() not in ("cs", "none"):
        score_max = float(args.score_max)

    # 커널 배치로 바꾼다.
    q_T = np.ascontiguousarray(q.transpose(0, 2, 1).reshape(G * dh, Tq))
    k_T = np.ascontiguousarray(k.transpose(0, 2, 1).reshape(G * dh, Tk))
    if args.v_layout == "token":
        v_in = np.ascontiguousarray(v.transpose(1, 0, 2).reshape(Tk, G * dh))
    else:
        v_in = np.ascontiguousarray(v.transpose(0, 2, 1).reshape(G * dh, Tk))
    kscale = scale * (1.1 if args.wrong == "scale" else 1.0)
    kw = dict(heads=G, score_max=score_max, softmax_scale=kscale, v_layout=args.v_layout, q_block=args.q_block)
    for item in args.kw:
        key, val = item.split("=", 1)
        kw[key] = {"true": True, "false": False}.get(val.lower(), None)
        if kw[key] is None:
            kw[key] = float(val) if "." in val else int(val)

    info = {"mode": args.mode, "heads": G, "dh": dh, "tq": Tq, "tk": Tk, "gain": args.gain,
            "v_layout": args.v_layout, "q_block": args.q_block, "wrong": args.wrong, "kw": args.kw,
            "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG", "(unset)"),
            "target": os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE", "(unset)"),
            "inputs": args.inputs, "score_max": None if score_max is None else round(score_max, 3),
            "cs_bound": round(cs_bound, 3), "per_query_cs_gap_max": round(cs_gap, 3),
            "row_max_range": [round(float(row_max.min()), 3), round(float(row_max.max()), 3)],
            "score_std": round(float(s.std()), 3),
            "gflop": round(4 * G * Tq * Tk * dh / 1e9, 3)}

    t0 = time.time()
    if args.mode == "sim":
        res = nki.simulate(attention_fm)(q_T, k_T, v_in, **kw)
    else:
        if args.art:
            os.makedirs(args.art, exist_ok=True)
            os.environ["NKI_ARTIFACTS_DIR"] = args.art
        res = nki.execute(attention_fm, q_T, k_T, v_in, **kw)
    info["run_s"] = round(time.time() - t0, 1)
    if kw.get("check"):
        out, den = (np.asarray(x) for x in res)
        info["den_range_log"] = [round(float(np.log(max(np.nanmin(den), 1e-45))), 2), round(float(np.log(np.nanmax(den))), 2)]
        try:
            check_denominators(den)
            info["den_check"] = "ok"
        except FloatingPointError as e:
            info["den_check"] = str(e)
    else:
        out = np.asarray(res)

    o = out.astype(np.float32).reshape(G, dh, Tq).transpose(0, 2, 1)
    diff = o - ref
    info["rel_l2"] = float(np.linalg.norm(diff) / np.linalg.norm(ref))
    info["max_abs"] = float(np.abs(diff).max())
    info["torch_bf16_rel_l2"] = float(np.linalg.norm(ref_bf - ref) / np.linalg.norm(ref))
    # 커널 출력과 PyTorch BF16 출력의 직접 차이(둘 다 bf16 근사라 기준이 아니라 참고값이다)
    info["rel_l2_vs_torch_bf16_out"] = float(np.linalg.norm(o - ref_bf) / np.linalg.norm(ref_bf))
    per_head = np.linalg.norm(diff.reshape(G, -1), axis=1) / np.linalg.norm(ref.reshape(G, -1), axis=1)
    info["worst_head_rel_l2"] = float(per_head.max())
    info["finite"] = bool(np.isfinite(o).all())
    info["ratio_to_torch_bf16"] = round(info["rel_l2"] / max(info["torch_bf16_rel_l2"], 1e-12), 3)
    info["pass"] = bool(info["finite"] and info["rel_l2"] <= 6e-3)
    print(json.dumps(info, indent=2))
    sys.exit(0 if info["pass"] else 1)


if __name__ == "__main__":
    main()
