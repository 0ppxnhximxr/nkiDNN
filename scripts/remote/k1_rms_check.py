"""K1-T3 확인: 정규화 조각의 RMSNorm 경로(x_norm="rms")를 NumPy fp64 기준과 BF16 모사로 판정하고, 틀린 변형이 걸러지는지 본다.

    # 시뮬레이터(WSL)
    NKIDNN_SRC=<트리> NEURON_LOGICAL_NC_CONFIG=2 bash scripts/sim.sh scripts/remote/k1_rms_check.py --mode sim all
    # 칩(인스턴스). 구성 하나 = 잠금 래퍼 호출 하나
    NKIDNN_SRC=<트리> bash ~/nkidnn/remote/corerun.sh 0 bash ~/nkidnn/remote/run.sh k1_rms_check.py --mode chip <구성>

구성(인자 all이면 전부): bench 드라이버의 문제(입력, 커널 호출, 판정을 그대로 쓴다)에서 잔차 정규화만 RMSNorm으로 바꾼다.
    - 기준·모사: bench.refs.layer_norm을 RMSNorm(x / sqrt(mean(x^2) + eps))으로 바꿔 끼운다. modulate(fp64 기준)와
      modulate_emul(PyTorch BF16 모사: 정규화 출력 bf16 반올림 -> *(1+scale) 반올림 -> +shift 반올림)이 둘 다 이것을 쓴다.
    - 커널: 드라이버의 호출에 x_norm="rms"를 더한다.
    - 입력: 드라이버 입력(잔차 bal: 표준편차 1 + 토큰마다 공통 이동 0.5)에서 토큰 8개마다 하나를 1e-3배로 줄인다(0으로 채운
      텍스트 토큰처럼 크기가 작은 토큰. eps가 결과를 좌우하므로 eps가 틀리면 드러난다).
변형(판정 FAIL이어야 한다, 변이 RED):
    mean   : 커널은 평균을 빼는 LayerNorm(x_norm="layer"), 기준은 RMSNorm. "RMS 경로에 평균 빼기를 넣은 변형"과 같은 계산이다.
    eps100 : 커널의 eps를 100배로.
FP8 FFN(ffn_half_fp8_fm)은 bench 드라이버가 없어 ffn_half_fp8_ref(x_norm="rms")와 갱신항 상대 L2(< 3e-3)로 판정한다.
결과는 구성·변형마다 JSON 한 줄(--out 파일에 덧붙인다)과 사람이 읽는 줄.
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.expanduser(os.environ.get("NKIDNN_SRC", os.path.join(HERE, "..", ".."))))
sys.path.insert(0, SRC)
sys.path.insert(1, HERE)
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np  # noqa: E402

EPS = 1e-6
CASES = [
    "ffn:D=3072,H=8192,L=4224,B=1",
    "ffn:D=3072,H=8192,L=4224,B=1,res=fp32,out=fp32",
    "front:D=3072,L=4224,B=1",
    "front:D=3072,L=4224,B=1,res=fp32",
    "front:D=3072,L=4224,B=1,proj=q",
    "cross:D=2048,N=512,L=4224,B=1",
    "cross:D=2048,N=512,L=4224,B=1,res=fp32,out=fp32",
    "fp8:D=3072,H=8192,L=4224",
    "fp8:D=3072,H=8192,L=4224,res=fp32",
    # 토큰 블록이 512의 배수가 아닌 경우(LN 덩어리 512 + 나머지). 코어당 토큰 800(L=1600, LNC 2)이라 768 블록이 꽉 찬다
    "fp8:D=512,H=1024,L=1600,tok_block=768",
    "fp8:D=512,H=1024,L=1600,tok_block=768,res=fp32",
    "fp8:D=512,H=1024,L=1600,tok_block=384",
    "ffn:D=512,H=1024,L=1600,B=1,tok_block=384",
    "ffn:D=512,H=1024,L=1600,B=1,tok_block=384,res=fp32,out=fp32",
    "front:D=512,L=1600,B=1,tok_block=384",
    "front:D=512,L=1600,B=1,tok_block=384,res=fp32",
    "cross:D=512,N=512,L=1600,B=1,tok_block=384",
    "cross:D=512,N=512,L=1600,B=1,first_block=320",
]
VARIANTS = ("base", "mean", "eps100")
FP8_TOL = 3e-3


def _rms(x, eps=1e-6):
    return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps)


def _small_tokens(x):
    """토큰 8개마다 하나를 1e-3배로(잔차 [B, L, D])."""
    y = x.copy()
    y[:, ::8, :] *= 1e-3
    return y


def _run(kern, args, kw, mode):
    import nki
    if mode == "sim":
        r = nki.simulate(kern)(*args, **kw)
    else:
        r = nki.execute(kern, *args, **kw)
    outs = r if isinstance(r, (tuple, list)) else (r,)
    return [np.asarray(o) for o in outs]


def bench_case(prob, mode, variants):
    from nkidnn.bench import judge as J
    from nkidnn.bench import refs
    from nkidnn.bench.problem import driver_module, parse
    from nkidnn.bench.refs import r16, r32
    p = parse(prob)
    m = driver_module(p.driver)
    rng = np.random.default_rng(p.seed)
    x = m.make_inputs(p, rng)
    x["x"] = _small_tokens(x["x"])
    x["x"] = r16(x["x"]) if p.res == "bf16" else r32(x["x"])
    saved = refs.layer_norm
    refs.layer_norm = _rms            # modulate / modulate_emul이 모듈 전역 layer_norm을 부른다
    try:
        ref = m.ref_fp64(p, x)
        emu = m.ref_bf16_emul(p, x)
    finally:
        refs.layer_norm = saved
    recs = []
    for var in variants:
        call = m.kernel_call(p, x)
        call.kw["x_norm"] = "layer" if var == "mean" else "rms"
        if var == "eps100":
            call.kw["eps"] = 100 * EPS
        t0 = time.time()
        outs = _run(call.kernel, list(call.args.values()), call.kw, mode)
        jd = J.judge(m.items(p, x, outs, ref, emu))
        recs.append({"case": prob, "variant": var, "verdict": jd["verdict"], "max_ratio": jd["max_ratio"],
                     "max_tile_factor": jd["max_tile_factor"], "reasons": jd["reasons"][:3],
                     "errs": {k: (v["err"], v["emu_err"]) for k, v in jd["outputs"].items()},
                     "sec": round(time.time() - t0, 1)})
    return recs


def fp8_case(spec, mode, variants):
    """fp8:D=,H=,L=[,res=fp32][,tok_block=]  -> ffn_half_fp8_fm(x_norm="rms") 대 ffn_half_fp8_ref(x_norm="rms")."""
    from nkidnn.bench.drivers._common import kernel_residual, mods, residual, s1p, weight
    from nkidnn.bench.refs import bf, r16, r32
    from nkidnn.kernels.ffn_fp8 import ffn_fp8_prepare, ffn_half_fp8_fm, ffn_half_fp8_ref
    kv = dict(t.split("=") for t in spec.split(":", 1)[1].split(","))
    D, H, L = int(kv["D"]), int(kv["H"]), int(kv["L"])
    res = kv.get("res", "bf16")
    rng = np.random.default_rng(3)
    x = _small_tokens(residual(rng, 1, L, D, "bal", res))
    x = r16(x) if res == "bf16" else r32(x)
    scale, shift, gate = mods(rng, 1, D)
    w1 = bf(weight(rng, H, D)).astype(np.float32)
    w2 = bf(weight(rng, D, H)).astype(np.float32)
    prep = ffn_fp8_prepare(w1, w2, s1p(scale), shift, gate, a2_amax=4.0)
    x_T = kernel_residual(x, res)
    ref = ffn_half_fp8_ref(x_T, prep["w1_hi"], prep["w2_hi"], prep["vec"], a2_max=prep["kw"]["a2_max"],
                           eps=EPS, x_norm="rms")
    recs = []
    for var in variants:
        kw = dict(prep["kw"])
        if "tok_block" in kv:
            kw["tok_block"] = int(kv["tok_block"])
        kw["x_norm"] = "layer" if var == "mean" else "rms"
        if var == "eps100":
            kw["eps"] = 100 * EPS
        t0 = time.time()
        out = _run(ffn_half_fp8_fm, [x_T, prep["w1q"].view(np.uint8), prep["w2q"].view(np.uint8), prep["vecs"]],
                   kw, mode)[0].astype(np.float64)
        upd = out - x_T.astype(np.float64)
        finite = bool(np.isfinite(out).all())
        err = float(np.linalg.norm(upd - ref["upd"]) / np.linalg.norm(ref["upd"])) if finite else float("nan")
        verdict = "PASS" if finite and err < FP8_TOL else "FAIL"
        recs.append({"case": spec, "variant": var, "verdict": verdict, "upd_err": err, "tol": FP8_TOL,
                     "sec": round(time.time() - t0, 1)})
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="+", help="all | 구성(CASES의 문자열)")
    ap.add_argument("--mode", choices=("sim", "chip"), default="sim")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--out")
    a = ap.parse_args()
    cases = CASES if a.cases == ["all"] else a.cases
    variants = a.variants.split(",")
    bad = 0
    for c in cases:
        recs = fp8_case(c, a.mode, variants) if c.startswith("fp8:") else bench_case(c, a.mode, variants)
        for r in recs:
            r["mode"] = a.mode
            r["src"] = SRC
            want = "PASS" if r["variant"] == "base" else "FAIL"
            r["ok"] = r["verdict"] == want
            bad += not r["ok"]
            tag = "OK  " if r["ok"] else "BAD "
            extra = (f"ratio {r['max_ratio']:.3f} tile {r['max_tile_factor']:.2f}" if "max_ratio" in r
                     and r["max_ratio"] is not None else f"upd_err {r.get('upd_err')}")
            print(f"{tag}{r['verdict']:4s} (want {want}) {c} [{r['variant']}] {extra} {'; '.join(r.get('reasons', []))[:160]}"
                  f" {r['sec']}s", flush=True)
            if a.out:
                with open(a.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"bad {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
