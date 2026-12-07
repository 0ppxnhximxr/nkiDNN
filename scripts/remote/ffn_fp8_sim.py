"""ffn_half_fp8_fm을 작은 shape로 시뮬레이터에서 NumPy 기준 구현(ffn_half_fp8_ref)과 대조한다.

    # WSL(시뮬레이터 전용 가상환경, torch 없음)
    bash scripts/sim.sh scripts/remote/ffn_fp8_sim.py --cases all
    # 인스턴스
    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/ffn_fp8_sim.py --cases all

케이스마다 갱신항(out - x, fp32 출력)의 상대 L2를 본다. 경계 shape(특징 타일 수가 홀수, 토큰 수가
512의 배수가 아님, 샘플 경계가 토큰 블록 안), 선택 벡터(o1_bias, a2_sub, o2_bias), 보호 특징, uint8
가중치를 넣는다. "wrong" 케이스는 일부러 틀린 상수(o1_scale 1.25배)를 커널에 넣어 검사가 걸러내는지 본다.
"""

import argparse
import json
import os
import sys
import time

import ml_dtypes
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for cand in (os.path.expanduser("~/nkidnn/src"), os.path.join(HERE, "..", "..")):
    if os.path.isdir(os.path.join(cand, "nkidnn")):
        sys.path.insert(0, os.path.abspath(cand))
        break

import nki  # noqa: E402
import nki.language as nl  # noqa: E402

from nkidnn.kernels.ffn_fp8 import (ffn_fp8_pack_vectors, ffn_fp8_prepare, ffn_half_fp8_fm,  # noqa: E402
                                    ffn_half_fp8_ref)

BF16 = ml_dtypes.bfloat16

# (이름, D, H, T, B, 추가 설정)
CASES = {
    "base": (256, 512, 1024, 2, {}),
    "odd": (384, 640, 1000, 2, {}),                    # Dt=3, Ht=5 (0 타일 채움), 부분 토큰 타일, 샘플 경계가 블록 안
    "opts": (256, 512, 600, 2, {"o1_bias": True, "a2_sub": True, "o2_bias": True}),
    "prot": (256, 512, 1000, 2, {"n_prot1": 128, "n_prot2": 256}),
    "prot_opts": (384, 640, 700, 1, {"n_prot1": 256, "n_prot2": 128, "a2_sub": True, "o2_bias": True}),
    "uint8": (256, 512, 512, 1, {"uint8": True}),
    "e5m2": (256, 512, 512, 1, {"fmt": "e5m2"}),
    "tb1024": (256, 512, 2300, 2, {"kw": {"tok_block": 1024}}),   # 블록 하나에 LN 덩어리 둘
    "lead": (256, 1024, 1000, 2, {"kw": {"lead": 3, "w_chunk": 4}}),  # 첫 블록 앞 타일을 쌍 바깥 루프로
    "sums": (384, 640, 1000, 2, {"sums": True}),                    # 샘플별 토큰 합 출력(샘플 경계가 블록 안)
    # 모든 특징을 보호하면 hi + lo가 반올림 뒤집힘을 흡수한다(FP8 한 칸이 아니라 lo의 한 칸만 남는다).
    # 그래서 기준값과 거의 정확히 맞아야 하는, 데이터 경로 전체의 날카로운 검사가 된다.
    "prot_full": (256, 512, 1024, 2, {"n_prot1": 256, "n_prot2": 512, "tight": True}),
    "wrong": (256, 512, 1024, 2, {"wrong": True}),
    # 잔차를 fp32로 읽고 쓴다(bf16으로 표현되지 않는 값을 넣는다)
    "x32": (384, 640, 1000, 2, {"x32": True}),
    "x32_prot": (256, 512, 1024, 2, {"x32": True, "n_prot1": 256, "prot_mode": "x", "a2_sub": True, "o2_bias": True}),
    # 활성값의 나머지만 싣는 보호(가중치는 hi만). 첫 층 전부, 둘째 층 절반
    "prot_x": (256, 512, 1000, 2, {"n_prot1": 256, "n_prot2": 256, "prot_mode": "x"}),
    "prot_x_odd": (384, 640, 700, 1, {"n_prot1": 256, "n_prot2": 512, "prot_mode": "x", "a2_sub": True, "o2_bias": True}),
}


def make_inputs(D, H, T, B, opts, rng):
    ts = T // B
    x = rng.standard_normal((B, ts, D)).astype(np.float32) * 300
    x += rng.standard_normal((B, ts, 1)).astype(np.float32) * 100
    x[:, :, :4] *= 30                                   # 큰 채널 몇 개(실제 residual처럼)
    x_T = np.ascontiguousarray(x.transpose(2, 0, 1).reshape(D, T)).astype(np.float32 if opts.get("x32") else BF16)
    scale1p = (1 + rng.standard_normal((B, D)) * 2).astype(np.float32)
    shift = (rng.standard_normal((B, D)) * 2).astype(np.float32)
    gate = (rng.standard_normal((B, D)) * 5).astype(np.float32)
    w1 = (rng.standard_normal((H, D)) / np.sqrt(D)).astype(np.float32)
    w2 = (rng.standard_normal((D, H)) / np.sqrt(H)).astype(np.float32)
    return x_T, scale1p, shift, gate, w1, w2


def run_case(name, D, H, T, B, opts, mode, rng):
    fmt = opts.get("fmt", "e4m3")
    x_T, scale1p, shift, gate, w1, w2 = make_inputs(D, H, T, B, opts, rng)
    prep = ffn_fp8_prepare(w1, w2, scale1p, shift, gate, fmt=fmt, a2_amax=8.0,
                           n_prot1=opts.get("n_prot1", 0), n_prot2=opts.get("n_prot2", 0),
                           prot_mode=opts.get("prot_mode", "both"))
    pm = opts.get("prot_mode", "both")
    vec = dict(prep["vec"])
    if opts.get("o1_bias"):
        vec["o1_bias"] = (rng.standard_normal((B, H)) * 0.5).astype(np.float32)
    if opts.get("a2_sub"):
        vec["a2_sub"] = (np.abs(rng.standard_normal((B, H))) * 0.3).astype(np.float32)
    if opts.get("o2_bias"):
        vec["o2_bias"] = (rng.standard_normal((B, D)) * 3).astype(np.float32)
    vecs, kw = ffn_fp8_pack_vectors(**vec)
    kw.update({k: v for k, v in prep["kw"].items() if k not in kw})
    ref = ffn_half_fp8_ref(x_T, prep["w1_hi"], prep["w2_hi"], vec, batch=B, a2_max=kw["a2_max"], fmt=fmt,
                           w1_lo=prep["w1_lo"], w2_lo=prep["w2_lo"], n_prot1=kw["n_prot1"], n_prot2=kw["n_prot2"],
                           sums=bool(opts.get("sums")), prot_mode=pm)
    w1q, w2q = prep["w1q"], prep["w2q"]
    if opts.get("uint8"):
        w1q, w2q = w1q.view(np.uint8), w2q.view(np.uint8)
    kvecs = vecs
    if opts.get("wrong"):
        bad = dict(vec)
        bad["o1_scale"] = vec["o1_scale"] * 1.25
        kvecs, _ = ffn_fp8_pack_vectors(**bad)
    t0 = time.time()
    fn = nki.simulate(ffn_half_fp8_fm) if mode == "sim" else (lambda *a, **k: nki.execute(ffn_half_fp8_fm, *a, **k))
    res_k = fn(x_T, w1q, w2q, kvecs, out_dtype=nl.float32, sums=bool(opts.get("sums")), **kw, **opts.get("kw", {}))
    sums_k = None
    if opts.get("sums"):
        res_k, sums_k = res_k
    out = np.asarray(res_k).astype(np.float32)
    secs = time.time() - t0
    upd = out - x_T.astype(np.float32)
    err = float(np.linalg.norm(upd - ref["upd"]) / np.linalg.norm(ref["upd"]))
    # 보호를 끈 같은 입력의 기준값과도 비교(보호가 실제로 값을 바꾸는지)
    res = {"case": name, "D": D, "H": H, "T": T, "B": B, "opts": {k: v for k, v in opts.items()},
           "rel_l2_vs_fp8_ref": err, "finite": bool(np.isfinite(out).all()), "seconds": round(secs, 1),
           "g_clipped_ref": ref["g_clipped"], "h_absmax": ref["h_absmax"]}
    if sums_k is not None:
        from nkidnn.kernels.ffn_fp8 import ffn_fp8_unpack_sums
        hs, gs = ffn_fp8_unpack_sums(np.asarray(sums_k), D, H)
        res["h_sum_rel_l2"] = float(np.linalg.norm(hs - ref["h_sum"]) / np.linalg.norm(ref["h_sum"]))
        res["g_sum_rel_l2"] = float(np.linalg.norm(gs - ref["g_sum"]) / np.linalg.norm(ref["g_sum"]))
        err = max(err, res["h_sum_rel_l2"], res["g_sum_rel_l2"])
    if kw["n_prot1"] or kw["n_prot2"]:
        plain = ffn_half_fp8_ref(x_T, prep["w1_hi"], prep["w2_hi"], vec, batch=B, a2_max=kw["a2_max"], fmt=fmt)
        res["prot_effect_rel_l2"] = float(np.linalg.norm(plain["upd"] - ref["upd"]) / np.linalg.norm(ref["upd"]))
    # 허용치: FP8 반올림은 입력이 조금만 달라도 뒤집힌다. 칩의 double_row 곱은 정확한 곱과 상대 1e-4쯤
    # 다르고(시뮬레이터는 GELU가 1.4e-4 다르다), 그만한 차이가 기준값 자체를 얼마나 움직이는지 재서 허용치로 쓴다.
    alt_vec = dict(vec)
    alt_vec["a1_scale"] = vec["a1_scale"] * (1 + 1e-4)
    alt = ffn_half_fp8_ref(x_T, prep["w1_hi"], prep["w2_hi"], alt_vec, batch=B, a2_max=kw["a2_max"], fmt=fmt,
                           w1_lo=prep["w1_lo"], w2_lo=prep["w2_lo"], n_prot1=kw["n_prot1"], n_prot2=kw["n_prot2"],
                           prot_mode=pm)
    res["ref_sensitivity_1e-4"] = float(np.linalg.norm(alt["upd"] - ref["upd"]) / np.linalg.norm(ref["upd"]))
    tol = 1e-3 if opts.get("tight") else max(3e-3, 1.5 * res["ref_sensitivity_1e-4"])
    res["tol"] = tol
    res["pass"] = bool(res["finite"] and (err > 2e-2 if opts.get("wrong") else err < tol))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", default="all")
    p.add_argument("--mode", choices=["sim", "device"], default="sim")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    names = list(CASES) if args.cases == "all" else args.cases.split(",")
    rng = np.random.default_rng(args.seed)
    results = []
    for name in names:
        D, H, T, B, opts = CASES[name]
        try:
            r = run_case(name, D, H, T, B, opts, args.mode, rng)
        except Exception as exc:  # 케이스 하나가 죽어도 나머지는 돈다
            r = {"case": name, "error": f"{type(exc).__name__}: {str(exc)[:2000]}", "pass": False}
        results.append(r)
        print(json.dumps(r), flush=True)
    print("ALL PASS" if all(r["pass"] for r in results) else "SOME FAILED")


if __name__ == "__main__":
    main()
