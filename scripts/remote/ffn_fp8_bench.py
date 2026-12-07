"""ffn_half_fp8_fm 변형을 컴파일하고 디바이스 시간과 프로파일 요약을 잰다. 인스턴스에서 실행한다.

    NEURON_RT_VISIBLE_CORES=1 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/ffn_fp8_bench.py \
        --tokens 8192 --batch 2 --tag v2 --kw '{"w_ring": 6}' [--detail]

입력은 난수(값은 시간에 영향이 없다)이고 출력은 bf16(실제로 쓰는 형태)이다. 시간은 kbench.py(nrtpy device
모드, 호스트 복사 제외)로 잰다. FP8 이상값은 논리 코어 하나(물리 코어 2개)의 double_row 피크
314.4 TFLOPS(물리 코어당 157.2)로 계산한다. --detail이면 ffn_fp8_prof.py로 Tensor Engine 정체를 나눈다.
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time

import ml_dtypes
import numpy as np

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))
OUT = os.path.expanduser("~/nkidnn/out/ffn_fp8")
RUN = ["bash", os.path.expanduser("~/nkidnn/remote/run.sh")]
FP8_PEAK_PER_PCORE = 157.2      # TFLOPS, double_row = BF16 78.6의 두 배


def jparse(text):
    i = text.find("{")
    return json.loads(text[i:]) if i >= 0 else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=8192)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--D", type=int, default=2048)
    p.add_argument("--H", type=int, default=8192)
    p.add_argument("--tag", default="x")
    p.add_argument("--kw", default="{}")
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--detail", action="store_true")
    p.add_argument("--n-prot1", type=int, default=0)
    p.add_argument("--n-prot2", type=int, default=0)
    p.add_argument("--prot-mode", choices=["both", "x"], default="both")
    p.add_argument("--x-fp32", action="store_true", help="잔차를 fp32로 읽고 쓴다")
    p.add_argument("--stage", choices=["all", "compile"], default="all")
    args = p.parse_args()
    D, H, T, B = args.D, args.H, args.tokens, args.batch
    art = os.path.join(OUT, f"bench_T{T}_B{B}_{args.tag}")
    if args.stage == "all":
        # 코어는 프로세스가 독점하므로 컴파일·실행은 자식 프로세스에서 하고 끝낸 뒤 kbench를 띄운다.
        proc = subprocess.run(RUN + [os.path.abspath(__file__), "--stage", "compile"] + sys.argv[1:],
                              capture_output=True, text=True)
        res = jparse(proc.stdout)
        if res is None:
            print(json.dumps({"tag": args.tag, "compile_error": (proc.stderr or proc.stdout)[-3000:]}, indent=1))
            return
        measure(args, art, res)
        return

    import nki
    from nkidnn.kernels.ffn_fp8 import ffn_fp8_prepare, ffn_half_fp8_fm
    rng = np.random.default_rng(0)
    x_T = (rng.standard_normal((D, T)) * 300).astype(np.float32)
    if not args.x_fp32:
        x_T = x_T.astype(ml_dtypes.bfloat16)
    w1 = (rng.standard_normal((H, D)) / np.sqrt(D)).astype(np.float32)
    w2 = (rng.standard_normal((D, H)) / np.sqrt(H)).astype(np.float32)
    s1p = (1 + rng.standard_normal((B, D))).astype(np.float32)
    shift = rng.standard_normal((B, D)).astype(np.float32)
    gate = rng.standard_normal((B, D)).astype(np.float32)
    prep = ffn_fp8_prepare(w1, w2, s1p, shift, gate, a2_amax=8.0, n_prot1=args.n_prot1, n_prot2=args.n_prot2,
                           prot_mode=args.prot_mode)
    kw = dict(prep["kw"], **json.loads(args.kw))
    os.makedirs(art, exist_ok=True)
    for f in glob.glob(os.path.join(art, "*.neff")) + glob.glob(os.path.join(art, "*.ntff")):
        os.remove(f)
    os.environ["NKI_ARTIFACTS_DIR"] = art
    t0 = time.time()
    out = nki.execute(ffn_half_fp8_fm, x_T, prep["w1q"].view(np.uint8), prep["w2q"].view(np.uint8), prep["vecs"], **kw)
    out = np.asarray(out[0] if isinstance(out, (tuple, list)) else out)
    t_comp = time.time() - t0
    gflop = 2 * 2 * D * H * T / 1e9
    # 보호 특징은 수축 축의 칸을 더 쓴다: "both"는 특징 하나에 칸 둘, "x"는 하나. 두 층의 연산량은 같다.
    slots = 2 if args.prot_mode == "both" else 1
    gflop_all = gflop * (1 + slots * (args.n_prot1 / D + args.n_prot2 / H) / 2)
    res = {"tag": args.tag, "T": T, "B": B, "kw": json.loads(args.kw), "n_prot": [args.n_prot1, args.n_prot2],
           "compile_execute_s": round(t_comp, 1), "finite": bool(np.isfinite(out.astype(np.float32)).all()),
           "model_gflop": round(gflop, 1), "gflop_all": round(gflop_all, 1)}
    print(json.dumps(res))


def measure(args, art, res):
    T = args.tokens
    gflop, gflop_all = res["model_gflop"], res["gflop_all"]
    proc = subprocess.run(RUN + [os.path.expanduser("~/nkidnn/remote/kbench.py"), os.path.join(art, "kernel.neff"),
                                 "--gflop", str(gflop), "--cores", "2", "--iters", str(args.iters), "--profile"],
                          capture_output=True, text=True)
    kb = jparse(proc.stdout)
    if kb is None:
        res["kbench_error"] = (proc.stderr or proc.stdout)[-1500:]
        print(json.dumps(res, indent=1))
        return
    ideal = gflop / (2 * FP8_PEAK_PER_PCORE)
    pr = kb.get("profile", {})

    def g(key):
        k = next((k for k in pr if k.endswith(key)), None)
        return pr.get(k) if k else None

    res.update({
        "device_ms_min": kb["device_ms_min"], "device_ms_mean": kb["device_ms_mean"],
        "fp8_ideal_ms": round(ideal, 4), "pct_of_fp8_ideal": round(100 * ideal / kb["device_ms_min"], 2),
        "mfu_profiler": g("profile.mfu_estimated_percent"),
        "active": {e: g(f"profile.{e}_engine_active_time_percent") for e in ("tensor", "scalar", "vector", "gpsimd")},
        "dma_active": g("profile.dma_active_time_percent"),
        "throttle_avg_util_limit": {k.split("profile.")[-1]: round(v, 4) for k, v in pr.items()
                                    if "throttle_avg_util_limit_nc" in k},
        "throttle_activity_1_time": {k.split("profile.")[-1]: round(v, 4) for k, v in pr.items()
                                     if "throttle_activity_1_active_time_nc" in k},
    })
    if args.n_prot1 or args.n_prot2:
        res["gflop_with_prot"] = round(gflop_all, 1)
        res["pct_of_fp8_ideal_incl_prot_work"] = round(100 * gflop_all / (2 * FP8_PEAK_PER_PCORE) / kb["device_ms_min"], 2)
    if args.detail:
        proc = subprocess.run(RUN + [os.path.expanduser("~/nkidnn/remote/ffn_fp8_prof.py"), art, f"f8_{args.tag}_T{T}"],
                              capture_output=True, text=True, env=dict(os.environ, PCORES="2"))
        d = jparse(proc.stdout)
        if d is None:
            res["prof_error"] = (proc.stderr or proc.stdout)[-1500:]
        else:
            for pc in ("pcore0", "pcore1"):
                r = d.get(pc)
                if r:
                    res[pc] = {k: r.get(k) for k in ("span_us", "mm_first_fp8_us", "tail_after_last_mm_us",
                                                     "mm_ideal_us", "mm_excess_us", "ii_512_median_ns",
                                                     "stalls_by_wait", "stall_hist", "excess_by_tenth_us",
                                                     "scalar_busy_us", "vector_busy_us", "gpsimd_busy_us",
                                                     "throttle_50pct", "top_stalls")}
                    res[pc]["top_stalls"] = (res[pc]["top_stalls"] or [])[:6]
    with open(os.path.join(art, "bench.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
