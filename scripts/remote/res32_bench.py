"""잔차 fp32 경로(res32) 전후 측정. 인스턴스에서 실행한다.

커널 하나를 정해진 난수 입력으로 컴파일·실행해 출력을 저장하고, kbench.py(nrtpy device 모드, --profile)로
디바이스 시간과 프로파일 요약을 잰다. 소스 트리(--src)를 바꿔 지금 판(~/nkidnn/src)과 새 판을 같은 입력으로
돌리고, --compare로 두 출력이 비트 단위로 같은지 본다(bf16 잔차에서 새 판이 옛 판과 같아야 한다).

    NEURON_RT_VISIBLE_CORES=0 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/res32_bench.py \
        --kernel ffn --tokens 4096 --batch 1 --x bf16 --src ~/nkidnn/src --tag old
    ... --x bf16 --src ~/nkidnn/r32/src --tag new --compare old
    ... --x fp32 --src ~/nkidnn/r32/src --tag new

kernel: ffn, front_self(q, k, v + RoPE), front_cross(q만), front_final(마지막 층: v 특징 우선, global),
        back(attn_back_fm), cross(cross_half_fm), gemm(패치 임베딩 d_in 64 -> 2048, --x fp32면 out_dtype=fp32).
결과: ~/nkidnn/out/res32/bench_<kernel>_T<T>_B<B>_<x>_<tag>/ (kernel.neff, out<i>.npy, bench.json)
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

OUT = os.path.expanduser("~/nkidnn/out/res32")
RUN = ["bash", os.path.expanduser("~/nkidnn/remote/run.sh")]
D, F, H, HD, N_CTX, PATCH = 2048, 2048, 8192, 128, 512, 64


def jparse(text):
    i = text.find("{")
    return json.loads(text[i:]) if i >= 0 else None


def art_dir(args, tag=None):
    return os.path.join(OUT, f"bench_{args.kernel}_T{args.tokens}_B{args.batch}_{args.x}_{tag or args.tag}")


def build(kernel, T, B, xdt, seed=0):
    """-> (커널, 위치 인자, 키워드 인자, 행렬곱 GFLOP). 입력은 seed로 정해진다(옛 판과 새 판이 같은 입력)."""
    import ml_dtypes
    BF16 = ml_dtypes.bfloat16
    rng = np.random.default_rng(seed)
    L = T // B

    def bf(a):
        return np.asarray(a, np.float32).astype(BF16)

    def rnd(*shape, s=1.0):
        return (rng.standard_normal(shape) * s).astype(np.float32)

    # 실제 잔차와 비슷한 크기: RMS 수백, 큰 채널 몇 개, 토큰별 평균 이동
    x = rnd(D, T, s=300.0) + rnd(1, T, s=100.0)
    x[:8] *= 30
    if kernel == "gemm":
        x = rnd(PATCH, T)
    x = x if xdt == "fp32" else bf(x)
    s1p = 1.0 + rnd(B, D, s=0.5)
    shift = rnd(B, D)
    gate = rnd(B, D)
    if kernel == "ffn":
        from nkidnn.kernels.ffn import ffn_half_fm, ffn_tile_weight
        w1 = bf(rnd(H, D, s=1 / np.sqrt(D)))
        w2 = bf(rnd(D, H, s=1 / np.sqrt(H)))
        return ffn_half_fm, [x, s1p, shift, gate, ffn_tile_weight(w1), ffn_tile_weight(w2)], {}, 4 * D * H * T / 1e9
    if kernel.startswith("front"):
        from nkidnn.kernels.attn_proj import (attn_front_fm, attn_rope_table_fm, attn_tile_qk_weight,
                                              attn_tile_v_weight_tm, attn_tile_weight)
        if kernel == "front_final":
            wv = bf(rnd(256, D, s=1 / np.sqrt(D)))
            return (attn_front_fm, [x, s1p, shift, None, None, attn_tile_weight(wv)],
                    {"layout": "global", "v_layout": "feature"}, 2 * D * 256 * T / 1e9)
        wq = attn_tile_qk_weight(bf(rnd(F, D, s=1 / np.sqrt(D))), HD)
        qn = (1.0 + 0.2 * rng.random(HD)).astype(np.float32)
        if kernel == "front_cross":
            return attn_front_fm, [x, s1p, shift, wq, None, None, qn], {"head_dim": HD}, 2 * D * F * T / 1e9
        wk = attn_tile_qk_weight(bf(rnd(F, D, s=1 / np.sqrt(D))), HD)
        wv = attn_tile_v_weight_tm(bf(rnd(F, D, s=1 / np.sqrt(D))))
        kn = (1.0 + 0.2 * rng.random(HD)).astype(np.float32)
        ang = rng.uniform(0, 2 * np.pi, (L, HD // 2))
        rope = attn_rope_table_fm(np.stack([np.cos(ang), np.sin(ang)]).astype(np.float32))
        return (attn_front_fm, [x, s1p, shift, wq, wk, wv, qn, kn, rope], {"head_dim": HD},
                6 * D * F * T / 1e9)
    if kernel == "back":
        from nkidnn.kernels.attn_proj import attn_back_fm, attn_tile_weight
        o = bf(rnd(B * F, L))
        wo = attn_tile_weight(bf(rnd(D, F, s=1 / np.sqrt(F))))
        return attn_back_fm, [x, o, gate, wo], {}, 2 * D * F * T / 1e9
    if kernel == "cross":
        from nkidnn.kernels.cross_half import cross_half_fm, cross_score_bias, cross_tile_weight
        wq = cross_tile_weight(bf(rnd(F, D, s=1 / np.sqrt(D))))
        wo = cross_tile_weight(bf(rnd(D, F, s=1 / np.sqrt(F))))
        qn = (1.0 + 0.2 * rng.random(HD)).astype(np.float32)
        k = rnd(B, N_CTX, F // HD, HD)
        k = k / np.sqrt((k * k).mean(-1, keepdims=True) + 1e-6)
        k_T = bf(k.reshape(B, N_CTX, F).transpose(0, 2, 1).reshape(B * F, N_CTX))
        v = bf(rnd(N_CTX, B * F))
        gfl = (2 * 2 * D * F * T + 2 * 2 * T * N_CTX * F) / 1e9
        return (cross_half_fm, [x, s1p, shift, gate, wq, qn, wo, k_T, v, cross_score_bias(60.0)],
                {"head_dim": HD}, gfl)
    if kernel == "gemm":
        from nkidnn.kernels.gemm import gemm_fm
        import nki.language as nl
        w = bf(rnd(PATCH, D, s=1 / np.sqrt(PATCH)))
        x = bf(x)                        # 패치 입력은 언제나 bf16. --x fp32는 출력을 fp32로
        kw = {"out_dtype": nl.float32} if xdt == "fp32" else {}
        return gemm_fm, [x, w], kw, 2 * PATCH * D * T / 1e9
    raise SystemExit(f"unknown kernel {kernel}")


def stage_compile(args):
    import nki
    kern, pos, kw, gflop = build(args.kernel, args.tokens, args.batch, args.x)
    # JSON 목록은 튜플로(커널 인자는 목록을 받지 않는다)
    kw = dict(kw, **{k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(args.kw).items()})
    art = art_dir(args)
    os.makedirs(art, exist_ok=True)
    for f in glob.glob(os.path.join(art, "*.neff")) + glob.glob(os.path.join(art, "*.ntff")) + \
            glob.glob(os.path.join(art, "out*.npy")):
        os.remove(f)
    os.environ["NKI_ARTIFACTS_DIR"] = art
    t0 = time.time()
    res = nki.execute(kern, *pos, **kw)
    outs = [np.asarray(o) for o in (res if isinstance(res, (tuple, list)) else (res,))]
    for i, o in enumerate(outs):
        np.save(os.path.join(art, f"out{i}.npy"), o)
    import nkidnn
    print(json.dumps({"compile_execute_s": round(time.time() - t0, 1), "gflop": round(gflop, 3),
                      "outs": [[str(o.dtype), list(o.shape)] for o in outs],
                      "finite": [bool(np.isfinite(o.astype(np.float32)).all()) for o in outs],
                      "src": os.path.dirname(nkidnn.__file__)}))


def measure(args, res):
    art = art_dir(args)
    proc = subprocess.run(RUN + [os.path.expanduser("~/nkidnn/remote/kbench.py"), os.path.join(art, "kernel.neff"),
                                 "--gflop", str(res["gflop"]), "--cores", "2", "--iters", str(args.iters)]
                          + ([] if args.quick else ["--profile"]), capture_output=True, text=True)
    kb = jparse(proc.stdout)
    if kb is None:
        res["kbench_error"] = (proc.stderr or proc.stdout)[-1500:]
        return res
    pr = kb.get("profile", {})

    def g(key):
        k = next((k for k in pr if k.endswith(key)), None)
        return pr.get(k) if k else None

    res.update({
        "device_ms_min": kb["device_ms_min"], "device_ms_mean": kb["device_ms_mean"], "pct_of_peak": kb.get("pct_of_peak"),
        "mfu_profiler": g("profile.mfu_estimated_percent"),
        "active": {e: g(f"profile.{e}_engine_active_time_percent") for e in ("tensor", "scalar", "vector", "gpsimd")},
        "dma_active": g("profile.dma_active_time_percent"),
        "throttle_avg_util_limit": {k.split("profile.")[-1]: round(v, 4) for k, v in pr.items()
                                    if "throttle_avg_util_limit_nc" in k},
        "throttle_activity_1_time": {k.split("profile.")[-1]: round(v, 4) for k, v in pr.items()
                                     if "throttle_activity_1_active_time_nc" in k},
    })
    return res


def compare(args, res):
    a_dir, b_dir = art_dir(args), art_dir(args, args.compare)
    cmp = []
    for fa in sorted(glob.glob(os.path.join(a_dir, "out*.npy"))):
        fb = os.path.join(b_dir, os.path.basename(fa))
        if not os.path.exists(fb):
            cmp.append({"file": os.path.basename(fa), "error": f"missing in {b_dir}"})
            continue
        a, b = np.load(fa), np.load(fb)
        same = a.dtype == b.dtype and a.shape == b.shape and np.array_equal(
            np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8))
        d = {"file": os.path.basename(fa), "bit_identical": bool(same), "dtype": str(a.dtype)}
        if not same and a.shape == b.shape:
            af, bf_ = a.astype(np.float64), b.astype(np.float64)
            d["max_abs_diff"] = float(np.nanmax(np.abs(af - bf_)))
            d["n_diff"] = int((np.ascontiguousarray(a).view(np.uint8) != np.ascontiguousarray(b).view(np.uint8)).sum())
        cmp.append(d)
    res["compare_with"] = args.compare
    res["compare"] = cmp
    res["all_bit_identical"] = bool(cmp) and all(c.get("bit_identical") for c in cmp)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kernel", required=True)
    p.add_argument("--tokens", type=int, default=4096)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--x", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--src", default="~/nkidnn/src")
    p.add_argument("--tag", default="x")
    p.add_argument("--compare", default=None, help="이 tag의 출력과 비트 단위로 비교한다")
    p.add_argument("--kw", default="{}", help='커널 추가 인자 JSON(값이 문자열이면 그대로), 예: {"x_dma": "sync"}')
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--no-bench", action="store_true")
    p.add_argument("--quick", action="store_true", help="kbench를 프로파일 없이(변형 훑기용)")
    p.add_argument("--stage", choices=["all", "compile"], default="all")
    args = p.parse_args()
    if args.stage == "compile":
        sys.path.insert(0, os.path.expanduser(args.src))
        stage_compile(args)
        return
    # 코어는 프로세스가 독점하므로 컴파일·실행은 자식 프로세스에서 하고 끝낸 뒤 kbench를 띄운다.
    proc = subprocess.run(RUN + [os.path.abspath(__file__), "--stage", "compile"] + sys.argv[1:],
                          capture_output=True, text=True)
    res = jparse(proc.stdout)
    if res is None:
        print(json.dumps({"kernel": args.kernel, "compile_error": (proc.stderr or proc.stdout)[-4000:]}, indent=1))
        sys.exit(1)
    res.update({"kernel": args.kernel, "T": args.tokens, "B": args.batch, "x": args.x, "tag": args.tag,
                "kw": json.loads(args.kw)})
    if args.compare:
        res = compare(args, res)
    if not args.no_bench:
        res = measure(args, res)
    with open(os.path.join(art_dir(args), "bench.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
