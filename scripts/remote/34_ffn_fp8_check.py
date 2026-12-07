"""ffn_half_fp8_fm(FP8 feed-forward 반쪽)을 실제 Anima 활성값으로 Trn2에서 검증한다. 인스턴스에서 실행한다.

    NEURON_RT_VISIBLE_CORES=1 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/34_ffn_fp8_check.py \
        --mode device --tokens 8192 --batch 2 --wrong

입력은 10_ffn_check.py가 만든 ComfyUI 실제 샘플링 캡처(act_comfy_step10.pt, 블록 0/13/27의 mlp 반쪽 입력)다.
볼 것
1. 정확성: 커널 갱신항(fp32 출력의 out - x)을 같은 식의 NumPy 기준 구현(ffn_half_fp8_ref, ml_dtypes FP8)과 비교.
2. FP8 자체의 품질: 같은 갱신항을 FP32 PyTorch FFN(입력은 bf16 x, bf16 가중치)과 비교하고, PyTorch BF16의
   오차를 같이 적는다. 배율 설계는 가장 단순한 것(plain, ffn_fp8_prepare)이고 a1/a2 배율 방식을 바꿔 본다.
   a1 "bound"는 |xn| <= sqrt(D)에서 나온 증명 가능한 배율, "amax"는 실제 h 최대값에 맞춘 배율이다.
   a2 "amax"는 FP32 g의 최대값에 맞춘 배율, "one"은 배율 1(240 넘는 값은 잘린다)이다.
3. 검사의 검증(--wrong): o1_scale을 1.25배로 틀리게 넣은 변형이 1의 검사에서 걸러져야 한다.
같은 shape면 컴파일은 한 번이다(첫 호출만 nki.execute, 나머지는 그 NEFF를 nrtpy로 돌린다).
"""

import argparse
import glob
import json
import os
import sys
import time

import ml_dtypes
import numpy as np
import torch
import torch.nn.functional as F

SRC = os.path.expanduser("~/nkidnn/src")
OUT = os.path.expanduser("~/nkidnn/out/ffn_fp8")
REAL = os.path.expanduser("~/nkidnn/out/ffn/act_comfy_step10.pt")
BF16 = ml_dtypes.bfloat16
ARG_ORDER = ("x_T", "w1q", "w2q", "vecs")
TOL_REF = 3e-3          # 커널 대 FP8 기준 구현(갱신항 상대 L2)

sys.path.insert(0, SRC)


def log(*a):
    print(*a, flush=True)


def rel_l2(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def to_np_bf16(t):
    return t.contiguous().to(torch.bfloat16).view(torch.int16).numpy().view(BF16)


def make_case(blk, tokens, batch, kind, seed=0):
    D = blk["w1"].shape[1]
    ts = tokens // batch
    if kind == "real":
        x = blk["x"][:batch, :ts, :]
        shift, scale, gate = blk["shift"][:batch], blk["scale"][:batch], blk["gate"][:batch]
    else:
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(batch, ts, D, generator=g) * 300
        x = x + torch.randn(batch, ts, 1, generator=g) * 100
        x[:, :, :8] *= 30
        shift = torch.randn(batch, D, generator=g) * 5
        scale = torch.randn(batch, D, generator=g) * 5
        gate = torch.randn(batch, D, generator=g) * 20
    return {"x": x.to(torch.bfloat16), "shift": shift.to(torch.bfloat16), "scale": scale.to(torch.bfloat16),
            "gate": gate.to(torch.bfloat16), "w1": blk["w1"], "w2": blk["w2"]}


def torch_refs(case):
    """-> (upd32, upd16, g_absmax, h_absmax, imp) 갱신항은 [D, T] fp32 NumPy.

    imp: 특징 중요도(FP8Sim과 같은 정의: 토큰 평균 x_k^2 x 가중치 열의 제곱합). 첫 층 입력(잔차 특징 D개)과 은닉(H개).
    """
    def fm(t):
        B, ts, D = t.shape
        return t.permute(2, 0, 1).reshape(D, B * ts).float().numpy()

    def run(x, shift, scale, gate, w1, w2):
        D = x.shape[-1]
        h = F.layer_norm(x, (D,), eps=1e-6) * (1 + scale[:, None, :]) + shift[:, None, :]
        z = F.linear(h, w1)
        g = F.gelu(z)
        y = F.linear(g, w2)
        return h, g, y

    with torch.inference_mode():
        a32 = [case[k].float() for k in ("x", "shift", "scale", "gate", "w1", "w2")]
        h32, g32, y32 = run(*a32)
        upd32 = case["gate"].float()[:, None, :] * y32
        a16 = [case[k] for k in ("x", "shift", "scale", "gate", "w1", "w2")]
        _, _, y16 = run(*a16)
        upd16 = case["gate"].float()[:, None, :] * y16.float()
        imp = {"h": (h32.pow(2).mean(dim=(0, 1)) * a32[4].pow(2).sum(dim=0)).double().numpy(),
               "g": (g32.pow(2).mean(dim=(0, 1)) * a32[5].pow(2).sum(dim=0)).double().numpy()}
    return fm(upd32), fm(upd16), float(g32.abs().max()), float(h32.abs().max()), imp


class NeffRunner:
    """컴파일된 NEFF를 다른 입력으로 다시 돌린다(같은 shape이면 다시 컴파일하지 않는다)."""

    def __init__(self, neff, out_dtype, out_shape, extra_shape=None):
        from nrtpy import NrtpyModel
        self.model = NrtpyModel.load_from_neff(neff)
        self.in_names = list(self.model.input_tensors_info)
        self.out_dtype, self.out_shape, self.extra_shape = out_dtype, out_shape, extra_shape

    def __call__(self, inputs):
        from nrtpy import NrtpyTensor
        ins = {}
        for name in self.in_names:
            key = next((k for k in ARG_ORDER if name == k or name.endswith(k)), None)
            if key is None:
                raise SystemExit(f"cannot map NEFF input {name} to a kernel argument")
            ins[name] = NrtpyTensor.from_numpy(np.ascontiguousarray(inputs[key]), name=name)
        outs = self.model(inputs=ins)
        main, extra = None, None
        n_main = int(np.prod(self.out_shape)) * np.dtype(self.out_dtype).itemsize
        for o in outs.values():
            a = np.ascontiguousarray(o.numpy()).view(np.uint8).reshape(-1)
            if a.size == n_main and main is None:
                main = a.view(self.out_dtype).reshape(self.out_shape)
            else:
                extra = a.view(np.float32).reshape(self.extra_shape)
        return main if self.extra_shape is None else (main, extra)


class Executor:
    def __init__(self, mode, art_root, info):
        self.mode, self.art_root, self.info = mode, art_root, info
        self.runners = {}

    def __call__(self, variant, inputs, kw):
        import nki
        from nkidnn.kernels.ffn_fp8 import ffn_half_fp8_fm
        args = [inputs[k] for k in ARG_ORDER]
        if self.mode == "sim":
            res = nki.simulate(ffn_half_fp8_fm)(*args, **kw)
            return tuple(np.asarray(a) for a in res) if isinstance(res, (tuple, list)) else np.asarray(res)
        if variant in self.runners:
            return self.runners[variant](inputs)
        art_dir = f"{self.art_root}_{variant}"
        os.makedirs(art_dir, exist_ok=True)
        for f in glob.glob(os.path.join(art_dir, "*.neff")):
            os.remove(f)
        os.environ["NKI_ARTIFACTS_DIR"] = art_dir
        t0 = time.time()
        res = nki.execute(ffn_half_fp8_fm, *args, **kw)
        t_comp = time.time() - t0
        extra_shape = None
        if isinstance(res, (tuple, list)):
            out, extra = np.asarray(res[0]), np.asarray(res[1])
            extra_shape = extra.shape
            res = (out, extra)
        else:
            out = np.asarray(res)
        neffs = glob.glob(os.path.join(art_dir, "*.neff"))
        runner = NeffRunner(neffs[0], np.dtype(out.dtype), out.shape, extra_shape)
        out2 = runner(inputs)
        if extra_shape is not None:
            self.info.setdefault("sums_execute_vs_nrtpy_maxabs", float(np.abs(out2[1] - res[1]).max()))
            out2 = out2[0]
        self.info[variant] = {"first_execute_s": round(t_comp, 1), "neff": neffs[0], "inputs": runner.in_names,
                              "execute_vs_nrtpy_maxabs": float(np.abs(out.astype(np.float32)
                                                                      - out2.astype(np.float32)).max())}
        log(f"compiled {variant}: {self.info[variant]}")
        self.runners[variant] = runner
        return res


def stage_check(args):
    import nki.language as nl
    from nkidnn.kernels.ffn_fp8 import ffn_fp8_pack_vectors, ffn_fp8_prepare, ffn_half_fp8_ref
    src = torch.load(REAL) if args.inputs == "real" else torch.load(REAL)
    log(f"source: {src['source']}")
    kw_extra = json.loads(args.kw)
    nprot1, nprot2 = args.n_prot1, args.n_prot2
    results = {"mode": args.mode, "tokens": args.tokens, "batch": args.batch, "inputs": args.inputs,
               "kw": kw_extra, "n_prot": [nprot1, nprot2], "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG"),
               "compiled": {}, "cases": {}}
    tag = (f"T{args.tokens}_B{args.batch}_p{nprot1}_{nprot2}{'x' if args.prot_mode == 'x' else ''}"
           f"{'_perm' if args.perm else ''}{'_sums' if args.sums else ''}{args.tag}")
    run = Executor(args.mode, os.path.join(OUT, f"art_{tag}"), results["compiled"])
    for bi in [int(b) for b in args.blocks.split(",")]:
        case = make_case(src["blocks"][bi], args.tokens, args.batch, args.inputs)
        t0 = time.time()
        upd32, upd16, g_amax, h_amax, imp = torch_refs(case)
        t_ref = time.time() - t0
        B, ts, D = case["x"].shape
        x_T = to_np_bf16(case["x"].permute(2, 0, 1).reshape(D, B * ts))
        w1 = case["w1"].float().numpy()
        w2 = case["w2"].float().numpy()
        s1p = (1.0 + case["scale"].float()).numpy()
        shift = case["shift"].float().numpy()
        gate = case["gate"].float().numpy()
        if args.perm:
            # 보호 특징이 실제로 중요한 특징이 되도록 특징 순서를 중요도 순으로 바꾼다. 잔차 특징(D)의 순서 바꾸기는
            # 실제 모델에서는 잔차 스트림 전체에 한 번 거는 것이고, 은닉 특징(H)은 이 FFN 안에서만 바꾸면 된다.
            p1 = np.argsort(-imp["h"])
            p2 = np.argsort(-imp["g"])
            x_T = np.ascontiguousarray(x_T[p1])
            s1p, shift, gate = s1p[:, p1], shift[:, p1], gate[:, p1]
            w1 = np.ascontiguousarray(w1[p2][:, p1])
            w2 = np.ascontiguousarray(w2[p1][:, p2])
            upd32, upd16 = upd32[p1], upd16[p1]
            imp = {"h": imp["h"][p1], "g": imp["g"][p2]}
        x32 = x_T.astype(np.float32)
        if args.x_fp32:
            x_T = x32
        entry = {"g_absmax_fp32": g_amax, "h_absmax_fp32": h_amax, "bf16_upd": rel_l2(upd16, upd32),
                 "ref_s": round(t_ref, 1), "schemes": {}}
        log(f"[block {bi}] torch refs in {t_ref:.0f}s | |h|max {h_amax:.1f} |g|max {g_amax:.1f} | "
            f"bf16 upd err {entry['bf16_upd']:.4e}")
        for a1 in args.a1.split(","):
            for a2 in args.a2.split(","):
                prep = ffn_fp8_prepare(w1, w2, s1p, shift, gate, fmt=args.fmt,
                                       a1_amax=None if a1 == "bound" else h_amax,
                                       a2_amax=g_amax if a2 == "amax" else 240.0,
                                       n_prot1=nprot1, n_prot2=nprot2, prot_mode=args.prot_mode)
                kw = dict(prep["kw"], **kw_extra)
                inputs = {"x_T": x_T, "w1q": prep["w1q"].view(np.uint8), "w2q": prep["w2q"].view(np.uint8),
                          "vecs": prep["vecs"]}
                t0 = time.time()
                ref = ffn_half_fp8_ref(x_T, prep["w1_hi"], prep["w2_hi"], prep["vec"], batch=B, a2_max=kw["a2_max"],
                                       fmt=args.fmt, w1_lo=prep["w1_lo"], w2_lo=prep["w2_lo"], n_prot1=nprot1,
                                       n_prot2=nprot2, sums=args.sums, prot_mode=args.prot_mode)
                t_np = time.time() - t0
                t0 = time.time()
                res32 = run("f32", inputs, dict(kw, out_dtype=nl.float32, sums=args.sums))
                sums_k = None
                if args.sums:
                    res32, sums_k = res32
                out32 = np.asarray(res32).astype(np.float32)
                out16 = np.asarray(run("main", inputs, kw)).astype(np.float32) if not args.no_bf16 else None
                t_run = time.time() - t0
                updk = out32 - x32
                r = {"scales": prep["scales"],
                     "kernel_vs_fp8ref": rel_l2(updk, ref["upd"]),
                     "kernel_vs_fp8ref_maxabs_rel": float(np.abs(updk - ref["upd"]).max() / np.abs(ref["upd"]).max()),
                     "kernel_vs_fp32": rel_l2(updk, upd32),
                     "fp8ref_vs_fp32": rel_l2(ref["upd"], upd32),
                     "bf16_vs_fp32": entry["bf16_upd"],
                     "g_clipped": ref["g_clipped"], "h_absmax_scaled": ref["h_absmax"],
                     "finite": bool(np.isfinite(out32).all()), "np_s": round(t_np, 1), "run_s": round(t_run, 1)}
                if out16 is not None:
                    r["bf16out_upd_vs_fp32"] = rel_l2(out16 - x32, upd32)
                    r["bf16out_kernel_vs_fp8ref_out"] = rel_l2(out16, ref["out"])
                    r["finite"] = r["finite"] and bool(np.isfinite(out16).all())
                r["ratio_vs_bf16"] = r["kernel_vs_fp32"] / entry["bf16_upd"]
                r["pass"] = bool(r["finite"] and r["kernel_vs_fp8ref"] < TOL_REF)
                if sums_k is not None:
                    from nkidnn.kernels.ffn_fp8 import ffn_fp8_unpack_sums
                    hs, gs = ffn_fp8_unpack_sums(sums_k, D, w1.shape[0])
                    # h 합이 반올림 전 값의 합인지(맞아야 한다) FP8 값의 합인지 둘 다와 비교한다
                    r["h_sum_vs_ref"] = rel_l2(hs, ref["h_sum"])
                    r["g_sum_vs_ref"] = rel_l2(gs, ref["g_sum"])
                    r["h_sum_vs_ref_of_fp8_values"] = rel_l2(hs, ref["h8_sum"])
                    r["pass"] = r["pass"] and r["h_sum_vs_ref"] < 1e-4 and r["g_sum_vs_ref"] < 1e-3
                    log(f"    sums: h {r['h_sum_vs_ref']:.2e} (vs sum of fp8 values {r['h_sum_vs_ref_of_fp8_values']:.2e}),"
                        f" g {r['g_sum_vs_ref']:.2e}")
                log(f"    a1={a1:5s} a2={a2:4s}: kernel vs fp8 ref {r['kernel_vs_fp8ref']:.3e} "
                    f"(max {r['kernel_vs_fp8ref_maxabs_rel']:.2e}) | vs fp32 {r['kernel_vs_fp32']:.4e} "
                    f"(fp8 ref {r['fp8ref_vs_fp32']:.4e}, bf16 {entry['bf16_upd']:.4e}, x{r['ratio_vs_bf16']:.1f}) "
                    f"| clipped {r['g_clipped']} {'PASS' if r['pass'] else 'FAIL'}  (np {t_np:.0f}s run {t_run:.0f}s)")
                if args.wrong and a1 == args.a1.split(",")[0] and a2 == args.a2.split(",")[0]:
                    bad = dict(prep["vec"])
                    bad["o1_scale"] = prep["vec"]["o1_scale"] * 1.25
                    bvecs, _ = ffn_fp8_pack_vectors(**bad)
                    outw = run("f32", dict(inputs, vecs=bvecs), dict(kw, out_dtype=nl.float32, sums=args.sums))
                    outw = np.asarray(outw[0] if isinstance(outw, tuple) else outw).astype(np.float32)
                    w = {"kernel_vs_fp8ref": rel_l2(outw - x32, ref["upd"])}
                    w["pass_check"] = bool(np.isfinite(outw).all() and w["kernel_vs_fp8ref"] < TOL_REF)
                    r["wrong_o1_scale_x1.25"] = w
                    log(f"    wrong o1_scale x1.25: kernel vs fp8 ref {w['kernel_vs_fp8ref']:.3e} -> "
                        f"{'NOT REJECTED' if w['pass_check'] else 'rejected'}")
                entry["schemes"][f"a1_{a1}__a2_{a2}"] = r
        results["cases"][f"block{bi}"] = entry
    results["all_pass"] = all(s["pass"] for c in results["cases"].values() for s in c["schemes"].values())
    if args.wrong:
        results["wrong_all_rejected"] = all(not s["wrong_o1_scale_x1.25"]["pass_check"]
                                            for c in results["cases"].values() for s in c["schemes"].values()
                                            if "wrong_o1_scale_x1.25" in s)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"check_{args.mode}_{tag}_lnc{results['lnc']}.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=1)
    log(json.dumps({k: v for k, v in results.items() if k != "cases"}))
    log("saved", path)
    sys.exit(0 if results["all_pass"] else 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["sim", "device"], required=True)
    p.add_argument("--tokens", type=int, default=8192, help="T_total = batch * 샘플당 토큰")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--blocks", default="0,13,27")
    p.add_argument("--inputs", choices=["real", "random"], default="real")
    p.add_argument("--a1", default="bound,amax")
    p.add_argument("--a2", default="amax,one")
    p.add_argument("--fmt", default="e4m3")
    p.add_argument("--n-prot1", type=int, default=0)
    p.add_argument("--n-prot2", type=int, default=0)
    p.add_argument("--prot-mode", choices=["both", "x"], default="both", help="x: 활성값의 나머지만 싣는다")
    p.add_argument("--x-fp32", action="store_true", help="잔차를 fp32로 넘긴다(값은 캡처의 bf16 값 그대로)")
    p.add_argument("--wrong", action="store_true")
    p.add_argument("--perm", action="store_true", help="특징을 중요도 순으로 바꿔 보호 특징이 중요한 특징이 되게 한다")
    p.add_argument("--sums", action="store_true", help="토큰 합 출력(sums=True)도 검증한다")
    p.add_argument("--no-bf16", action="store_true", help="bf16 출력 변형을 돌리지 않는다(컴파일 하나 절약)")
    p.add_argument("--tag", default="")
    p.add_argument("--kw", default="{}", help='커널 추가 인자 JSON, 예: {"w_ring": 4}')
    args = p.parse_args()
    torch.set_num_threads(min(6, os.cpu_count()))
    stage_check(args)


if __name__ == "__main__":
    main()
