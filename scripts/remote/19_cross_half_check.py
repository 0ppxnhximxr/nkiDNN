"""cross_half_fm(크로스 어텐션 절반 융합 커널)을 실제 Anima 활성값과 합성 입력으로 검증한다. 인스턴스에서 실행한다.

    # 1) 점수 상한용 k_norm 가중치를 체크포인트에서 꺼낸다(13_attn_proj_check.py --mode prep의 입력 파일을 쓴다)
    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/19_cross_half_check.py --mode prep
    # 2) 시뮬레이터(부분 블록, 블록 안 샘플 경계, 부분 key 타일)
    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/19_cross_half_check.py --mode sim --tokens 1000 --batch 2 --ctx 300
    # 3) 칩. 변형마다 첫 케이스만 nki.execute로 컴파일하고 나머지 블록은 그 NEFF를 nrtpy로 돌린다
    NEURON_RT_VISIBLE_CORES=0 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/19_cross_half_check.py --mode device \
        --tokens 8192 --batch 2 --three --wrong
    # 합성 입력(작은 모델 등): --synthetic D,F,head_dim,N
    ... --synthetic 1024,1024,128,77 --tokens 1000 --batch 2

기준값(FP32)은 커널과 같은 bf16 입력(x, 가중치, bf16로 반올림한 shift/scale/gate, bf16 K/V)을 FP32로 계산한
cosmos_predict2.CrossAttentionHalf와 같은 식이다. 같은 계산을 PyTorch BF16(기준 구현의 BF16 모드와 같은 반올림)으로
돌린 오차도 재서 커널 오차가 그 1.5배 이하인지 본다. residual이 커서 bf16 출력에서는 갱신항이 반올림에 묻히므로
fp32 출력 변형(out_dtype=float32)으로 갱신항 gate * W_o o의 오차를 따로 본다. --three는 지금의 세 커널 경로
(attn_front_fm -> attention_fm -> attn_back_fm)를 같은 입력으로 돌려 융합 커널과 직접 비교한다.
"""

import argparse
import glob
import json
import math
import os
import sys
import time

import ml_dtypes
import numpy as np
import torch
import torch.nn.functional as F

SRC = os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/src"))
OUT = os.path.expanduser("~/nkidnn/out/cross_half")
MODEL = os.path.expanduser("~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")
DATA = os.path.expanduser("~/nkidnn/out/attn_proj/attn_inputs_step10.pt")
KNORM = os.path.join(OUT, "k_norm_weights.pt")
BLOCKS = (0, 13, 27)
BF16 = ml_dtypes.bfloat16
TOL_RATIO = 1.5

sys.path.insert(0, SRC)


def log(*a):
    print(*a, flush=True)


def rel_l2(a, b):
    a = torch.as_tensor(np.asarray(a, dtype=np.float64)) if not torch.is_tensor(a) else a.double()
    b = torch.as_tensor(np.asarray(b, dtype=np.float64)) if not torch.is_tensor(b) else b.double()
    return float((a - b).norm() / b.norm())


def to_np_bf16(t):
    return t.contiguous().to(torch.bfloat16).view(torch.int16).numpy().view(BF16)


def fm(t):
    """[B, L, D] -> [D, B*L] fp32 NumPy."""
    B, L, D = t.shape
    return t.permute(2, 0, 1).reshape(D, B * L).float().numpy()


# --------------------------------------------------------------------------- 기준 식


def half_ref(x, sh, sc, g, wq, qn, k, v, wo, dh, softmax_scale=None):
    """CrossAttentionHalf.forward와 같은 식. x [B, L, D], sh/sc/g [B, D], k/v [B, N, F].

    입력 dtype 그대로 계산한다(전부 bf16이면 기준 구현의 BF16 모드와 같은 반올림, fp32면 FP32 기준).
    반환: (out [B, L, D], 갱신항 gate * y [B, L, D] fp32)
    """
    B, L, D = x.shape
    N = k.shape[1]
    H = wq.shape[0] // dh
    h = F.layer_norm(x, (D,), eps=1e-6)
    h = (h * (1 + sc[:, None, :]) + sh[:, None, :]).to(x.dtype)
    q = F.rms_norm(F.linear(h, wq).view(B, L, H, dh), (dh,), qn, eps=1e-6)
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.view(B, N, H, dh).transpose(1, 2),
                                       v.view(B, N, H, dh).transpose(1, 2), scale=softmax_scale)
    y = F.linear(o.transpose(1, 2).reshape(B, L, H * dh), wo)
    out = torch.addcmul(x, g[:, None, :].to(x.dtype), y.to(x.dtype))
    return out, g[:, None, :].float() * y.float()


def score_stats(case):
    """FP32 기준 q와 K의 실제 점수 통계: query별 최대 점수의 최소/최대."""
    x, sh, sc = (case[n].float() for n in ("x", "shift", "scale"))
    B, L, D = x.shape
    dh = case["dh"]
    wq, qn = case["wq"].float(), case["qn"].float()
    H = wq.shape[0] // dh
    k = case["k"].float()
    N = k.shape[1]
    with torch.inference_mode():
        h = F.layer_norm(x, (D,), eps=1e-6) * (1 + sc[:, None]) + sh[:, None]
        q = F.rms_norm(F.linear(h, wq).view(B, L, H, dh), (dh,), qn, eps=1e-6)
        s = torch.einsum("blhd,bnhd->bhln", q, k.view(B, N, H, dh)) * (case.get("sm_scale") or 1 / math.sqrt(dh))
        m = s.max(-1).values
    return float(m.min()), float(m.max())


# --------------------------------------------------------------------------- 입력


def stage_prep(args):
    from safetensors import safe_open
    out = {}
    with safe_open(MODEL, framework="pt") as f:
        keys = list(f.keys())
        for i in BLOCKS:
            hit = [k for k in keys if k.endswith(f"blocks.{i}.cross_attn.k_norm.weight") and "llm_adapter" not in k]
            assert len(hit) == 1, hit
            out[i] = f.get_tensor(hit[0]).clone()
            log(i, hit[0], out[i].shape, out[i].dtype)
    os.makedirs(OUT, exist_ok=True)
    torch.save(out, KNORM)
    log("saved", KNORM)


def real_case(data, kn, bi, tokens, batch, ctx):
    src = data["blocks"][bi]["cross"]
    ts = tokens // batch
    assert batch <= src["x"].shape[0] and ts <= src["x"].shape[1]
    b16 = lambda t: t.to(torch.bfloat16)  # noqa: E731
    N = src["k_ctx"].shape[1] if ctx is None else ctx
    case = {"name": f"block{bi}", "x": b16(src["x"][:batch, :ts]), "shift": b16(src["shift"][:batch]),
            "scale": b16(src["scale"][:batch]), "gate": b16(src["gate"][:batch]), "wq": src["wq"], "wo": src["wo"],
            "qn": src["qn"], "k": b16(src["k_ctx"][:batch, :N]), "v": b16(src["v_ctx"][:batch, :N]), "dh": 128}
    from nkidnn.kernels.attention import qk_norm_score_bound
    from nkidnn.models.kernelized import block_score_max
    bound = qk_norm_score_bound(case["qn"].float().tolist(), kn[bi].float().tolist(), 128)
    case["score_max"] = block_score_max([bound])[0]
    case["bound"] = bound
    return case


def synthetic_case(spec, tokens, batch, seed=0):
    D, Fd, dh, N = (int(s) for s in spec.split(","))
    gen = torch.Generator().manual_seed(seed)
    ts = tokens // batch
    H = Fd // dh
    x = torch.randn(batch, ts, D, generator=gen) * 300 + torch.randn(batch, ts, 1, generator=gen) * 100
    x[:, :, :8] *= 30
    sh, sc = (torch.randn(batch, D, generator=gen) * 5 for _ in range(2))
    g = torch.randn(batch, D, generator=gen) * 20
    wq = torch.randn(Fd, D, generator=gen) / math.sqrt(D)
    wo = torch.randn(D, Fd, generator=gen) / math.sqrt(Fd)
    qn = 1.0 + 0.5 * torch.rand(dh, generator=gen)
    kn = 1.0 + 0.5 * torch.rand(dh, generator=gen)
    k = torch.randn(batch, N, H, dh, generator=gen)
    k = F.rms_norm(k, (dh,), kn, eps=1e-6)
    # 일부 key를 q 방향 근처로 만들지는 않는다(합성 입력은 모양 검증용). 뒤쪽 일부는 0으로 채운 패딩처럼 둔다.
    k[:, N - N // 4:] = 0.0
    v = torch.randn(batch, N, H, dh, generator=gen)
    v[:, N - N // 4:] = 0.0
    b16 = lambda t: t.to(torch.bfloat16)  # noqa: E731
    case = {"name": f"syn_D{D}_F{Fd}_dh{dh}_N{N}", "x": b16(x), "shift": b16(sh), "scale": b16(sc), "gate": b16(g),
            "wq": b16(wq), "wo": b16(wo), "qn": b16(qn), "k": b16(k.reshape(batch, N, Fd)),
            "v": b16(v.reshape(batch, N, Fd)), "dh": dh}
    from nkidnn.kernels.attention import qk_norm_score_bound
    from nkidnn.models.kernelized import block_score_max
    bound = qk_norm_score_bound(case["qn"].float().tolist(), kn.tolist(), dh)
    case["score_max"] = block_score_max([bound])[0]
    case["bound"] = bound
    return case


def refs(case):
    f32 = lambda n: case[n].float()  # noqa: E731
    with torch.inference_mode():
        o32, u32 = half_ref(*[f32(n) for n in ("x", "shift", "scale", "gate", "wq", "qn", "k", "v", "wo")],
                            case["dh"])
        o16, u16 = half_ref(*[case[n] for n in ("x", "shift", "scale", "gate", "wq", "qn", "k", "v", "wo")],
                            case["dh"])
    return {"out32": fm(o32), "upd32": fm(u32), "out16": fm(o16.float()), "upd16": fm(u16)}


def kernel_inputs(case, wrong=None):
    from nkidnn.kernels.cross_half import cross_score_bias, cross_tile_weight
    x = case["x"]
    B, ts, D = x.shape
    N, Fd = case["k"].shape[1], case["k"].shape[2]
    cache = case.setdefault("_tiled", {})
    if "wq_t" not in cache:
        cache["wq_t"] = cross_tile_weight(to_np_bf16(case["wq"]))
        cache["wo_t"] = cross_tile_weight(to_np_bf16(case["wo"]))
    g = case["gate"].float()
    if wrong == "gate_omitted":
        g = torch.ones_like(g)
    qn = case["qn"].float()
    if wrong == "norm_weight_omitted":
        qn = torch.ones_like(qn)
    inp = {"x_T": to_np_bf16(x.permute(2, 0, 1).reshape(D, B * ts)),
           "scale1p": (1.0 + case["scale"].float()).numpy(), "shift": case["shift"].float().numpy(),
           "gate": g.numpy(), "wq_t": cache["wq_t"], "q_norm_w": qn.numpy(), "wo_t": cache["wo_t"],
           "k_T": to_np_bf16(case["k"].permute(0, 2, 1).reshape(B * Fd, N)),
           "v": to_np_bf16(case["v"].permute(1, 0, 2).reshape(N, B * Fd)),
           "score_bias": cross_score_bias(case["score_max"])}
    return inp


ARGS = ("x_T", "scale1p", "shift", "gate", "wq_t", "q_norm_w", "wo_t", "k_T", "v", "score_bias")


def judge(case, r, out, out_f32=None):
    x = np.asarray(case["_x_fm"], np.float32)
    o = np.asarray(out, np.float32)
    res = {"out_kernel": rel_l2(o, r["out32"]), "out_bf16": rel_l2(r["out16"], r["out32"]),
           "upd_via_out_kernel": rel_l2(o - x, r["upd32"]), "upd_via_out_bf16": rel_l2(r["out16"] - x, r["upd32"])}
    res["ratio_out"] = res["out_kernel"] / res["out_bf16"]
    res["ratio_upd_via_out"] = res["upd_via_out_kernel"] / res["upd_via_out_bf16"]
    ok = np.isfinite(o).all() and res["ratio_out"] <= TOL_RATIO and res["ratio_upd_via_out"] <= TOL_RATIO
    if out_f32 is not None:
        of = np.asarray(out_f32, np.float32)
        res["upd_kernel_f32"] = rel_l2(of - x, r["upd32"])
        res["upd_bf16"] = rel_l2(r["upd16"], r["upd32"])
        res["ratio_upd"] = res["upd_kernel_f32"] / res["upd_bf16"]
        ok = ok and np.isfinite(of).all() and res["ratio_upd"] <= TOL_RATIO
    res["finite"] = bool(np.isfinite(o).all())
    res["pass"] = bool(ok)
    return res


def fmt(r):
    s = (f"out {r['out_kernel']:.3e}/{r['out_bf16']:.3e} x{r['ratio_out']:.2f} | upd via bf16 out "
         f"{r['upd_via_out_kernel']:.3e}/{r['upd_via_out_bf16']:.3e} x{r['ratio_upd_via_out']:.2f}")
    if "upd_kernel_f32" in r:
        s += f" | upd(f32 out) {r['upd_kernel_f32']:.3e}/{r['upd_bf16']:.3e} x{r['ratio_upd']:.2f}"
    return s + (" PASS" if r["pass"] else " FAIL")


# --------------------------------------------------------------------------- 세 커널 경로


def three_kernel(run, case, tag):
    """attn_front_fm(q만) -> attention_fm -> attn_back_fm. 반환: out(bf16), out(fp32 갱신)."""
    import nki.language as nl
    from nkidnn.kernels.attention import attention_fm
    from nkidnn.kernels.attn_proj import attn_back_fm, attn_front_fm, attn_tile_qk_weight, attn_tile_weight
    x = case["x"]
    B, ts, D = x.shape
    dh = case["dh"]
    N, Fd = case["k"].shape[1], case["k"].shape[2]
    H = Fd // dh
    cache = case.setdefault("_tiled3", {})
    if "wq" not in cache:
        cache["wq"] = attn_tile_qk_weight(to_np_bf16(case["wq"]), dh)
        cache["wo"] = attn_tile_weight(to_np_bf16(case["wo"]))
    inp = kernel_inputs(case)
    fargs = [("x_T", inp["x_T"]), ("scale1p", inp["scale1p"]), ("shift", inp["shift"]), ("wq_t", cache["wq"]),
             ("wk_t", None), ("wv_t", None), ("q_norm_w", inp["q_norm_w"])]
    (q,) = run(f"three_front{tag}", attn_front_fm, fargs, {"head_dim": dh})
    (o,) = run(f"three_attn{tag}", attention_fm, [("q_T", q), ("k_T", inp["k_T"]), ("v", inp["v"])],
               {"heads": B * H, "score_max": case["score_max"]})
    bargs = [("x_T", inp["x_T"]), ("o_T", o), ("gate", inp["gate"]), ("wo_t", cache["wo"])]
    (ob,) = run(f"three_back{tag}", attn_back_fm, bargs, {})
    (ob32,) = run(f"three_back_f32{tag}", attn_back_fm, bargs, {"out_dtype": nl.float32})
    return ob, ob32


# --------------------------------------------------------------------------- 실행 경로


class Runner:
    """sim: 시뮬레이터. device: 변형마다 첫 호출만 nki.execute로 컴파일하고 이후는 NEFF를 nrtpy로 돌린다.

    (13_attn_proj_check.py의 Runner와 같다. 그 파일을 고치는 중일 수 있어 복사해 둔다.)
    """

    def __init__(self, mode, art_root, info):
        self.mode, self.art_root, self.info = mode, art_root, info
        self.neffs = {}

    def __call__(self, variant, kernel, args, kw):
        import nki
        pos = [a for _, a in args]
        if self.mode == "sim":
            r = nki.simulate(kernel)(*pos, **kw)
            return tuple(np.asarray(o) for o in (r if isinstance(r, tuple) else (r,)))
        if variant in self.neffs:
            return self._nrt(variant, args)
        art = f"{self.art_root}_{variant}"
        os.makedirs(art, exist_ok=True)
        for f in glob.glob(os.path.join(art, "*.neff")):
            os.remove(f)
        os.environ["NKI_ARTIFACTS_DIR"] = art
        t0 = time.time()
        r = nki.execute(kernel, *pos, **kw)
        outs = tuple(np.asarray(o) for o in (r if isinstance(r, tuple) else (r,)))
        neff = glob.glob(os.path.join(art, "*.neff"))[0]
        from nrtpy import NrtpyModel
        model = NrtpyModel.load_from_neff(neff)
        self.neffs[variant] = (model, [o.dtype for o in outs], [o.shape for o in outs], None)
        again = self._nrt(variant, args, outs)
        self.info[variant] = {"first_execute_s": round(time.time() - t0, 1), "neff": neff,
                              "inputs": list(model.input_tensors_info),
                              "execute_vs_nrtpy_maxabs": max(float(np.abs(a.astype(np.float32) - b.astype(np.float32)).max())
                                                             for a, b in zip(outs, again))}
        log(f"compiled {variant}: {self.info[variant]}")
        return outs

    def _nrt(self, variant, args, ref_outs=None):
        from nrtpy import NrtpyTensor
        model, dtypes, shapes, order = self.neffs[variant]
        ins = {}
        amap = {n: a for n, a in args if a is not None}
        for name in model.input_tensors_info:
            key = next((k for k in sorted(amap, key=len, reverse=True) if name == k or name.endswith(k)), None)
            if key is None:
                raise SystemExit(f"cannot map NEFF input {name}")
            ins[name] = NrtpyTensor.from_numpy(np.ascontiguousarray(amap[key]), name=name)
        res = model(inputs=ins)
        raw = [np.ascontiguousarray(v.numpy()) for v in res.values()]
        if order is None:
            order = []
            for i, (dt, shp) in enumerate(zip(dtypes, shapes)):
                for j, a in enumerate(raw):
                    if j in order:
                        continue
                    vv = a.view(np.uint8).view(dt).reshape(shp)
                    if ref_outs is None or np.array_equal(vv.view(np.uint8), np.ascontiguousarray(ref_outs[i]).view(np.uint8)):
                        order.append(j)
                        break
                else:
                    raise SystemExit(f"cannot match NEFF output for kernel output {i}")
            self.neffs[variant] = (model, dtypes, shapes, order)
        return tuple(raw[order[i]].view(np.uint8).view(dtypes[i]).reshape(shapes[i]) for i in range(len(dtypes)))


def stage_check(args):
    import nki.language as nl
    from nkidnn.kernels.cross_half import cross_half_fm
    kw = json.loads(args.kw)
    for item in args.set:
        # key=value (정수, 실수, true/false/none, 그 밖은 문자열). job 명령에 작은따옴표를 못 써서 JSON 대신 쓴다.
        key, val = item.split("=", 1)
        low = val.lower()
        if low in ("true", "false", "none"):
            kw[key] = {"true": True, "false": False, "none": None}[low]
        elif ":" in val:
            kw[key] = tuple(int(x) for x in val.split(":"))       # 정수 튜플: 256:256
        else:
            try:
                kw[key] = int(val)
            except ValueError:
                try:
                    kw[key] = float(val)
                except ValueError:
                    kw[key] = val
    shape_tag = f"T{args.tokens}_B{args.batch}" + (f"_N{args.ctx}" if args.ctx else "") + \
        (f"_syn{args.synthetic.replace(',', '-')}" if args.synthetic else "")
    results = {"mode": args.mode, "tokens": args.tokens, "batch": args.batch, "ctx": args.ctx,
               "synthetic": args.synthetic, "kw": kw, "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG"),
               "compiled": {}, "cases": {}}
    art_root = os.path.join(OUT, f"art_{shape_tag}{args.tag}")
    run = Runner(args.mode, art_root, results["compiled"])
    if args.synthetic:
        cases = [synthetic_case(args.synthetic, args.tokens, args.batch, seed=s) for s in range(args.seeds)]
    else:
        data = torch.load(DATA, mmap=True)
        kn = torch.load(KNORM)
        log("inputs:", data["source"])
        cases = [real_case(data, kn, int(b), args.tokens, args.batch, args.ctx) for b in args.blocks.split(",")]
    for ci, case in enumerate(cases):
        t0 = time.time()
        r = refs(case)
        case["_x_fm"] = fm(case["x"].float())
        inp = kernel_inputs(case)
        kargs = [(k, inp[k]) for k in ARGS]
        (o,) = run("fused", cross_half_fm, kargs, dict(kw, head_dim=case["dh"]))
        of = None
        if args.f32:
            (of,) = run("fused_f32", cross_half_fm, kargs, dict(kw, head_dim=case["dh"], out_dtype=nl.float32))
        res = judge(case, r, o, of)
        lo, hi = score_stats(case)
        c_round = math.ceil(case["score_max"] / math.log(2)) * math.log(2)
        res.update({"score_max": case["score_max"], "bound": case["bound"], "row_max_min": lo, "row_max_max": hi,
                    "window_margin": lo - (c_round - 60.0)})
        key = case["name"]
        log(f"[{key:28s} {shape_tag}] FUSED {fmt(res)}  (row max {lo:.2f}..{hi:.2f}, C {case['score_max']:.2f}, "
            f"margin {res['window_margin']:.1f})")
        if args.three:
            ob, ob32 = three_kernel(run, case, "")
            r3 = judge(case, r, ob, ob32)
            res["three"] = r3
            res["fused_vs_three_out"] = rel_l2(np.asarray(o, np.float32), np.asarray(ob, np.float32))
            if of is not None:
                x = case["_x_fm"]
                res["fused_vs_three_upd"] = rel_l2(np.asarray(of, np.float32) - x, np.asarray(ob32, np.float32) - x)
            log(f"[{key:28s} {shape_tag}] THREE {fmt(r3)}")
            log(f"    fused vs three: out {res['fused_vs_three_out']:.3e}"
                + (f", upd {res['fused_vs_three_upd']:.3e}" if "fused_vs_three_upd" in res else ""))
        if args.wrong and ci == 0:
            bad = {}
            for w, wkw in (("softmax_scale_x1.1", {"softmax_scale": 1.1 / math.sqrt(case["dh"])}),
                           ("gate_omitted", {}), ("norm_weight_omitted", {})):
                wi = kernel_inputs(case, wrong=w)
                wargs = [(k, wi[k]) for k in ARGS]
                (o1,) = run(f"wrong_{w}" if wkw else "fused", cross_half_fm, wargs, dict(kw, head_dim=case["dh"], **wkw))
                o2 = None
                if args.f32:
                    (o2,) = run(f"wrong_{w}_f32" if wkw else "fused_f32", cross_half_fm, wargs,
                                dict(kw, head_dim=case["dh"], out_dtype=nl.float32, **wkw))
                rw = judge(case, r, o1, o2)
                bad[w] = rw
                log(f"    wrong {w:22s}: {fmt(rw)}")
            res["wrong_variants"] = bad
        res["s"] = round(time.time() - t0, 1)
        results["cases"][key] = res
    results["all_pass"] = all(c["pass"] for c in results["cases"].values())
    if args.wrong:
        results["wrong_all_fail"] = all(not w["pass"] for c in results["cases"].values()
                                        for w in c.get("wrong_variants", {}).values())
    if args.three:
        results["three_all_pass"] = all(c["three"]["pass"] for c in results["cases"].values())
    path = os.path.join(OUT, f"check_{args.mode}_{shape_tag}_lnc{results['lnc']}{args.tag}.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=1)
    log(json.dumps({k: v for k, v in results.items() if k != "cases"}))
    log("saved", path)
    sys.exit(0 if results["all_pass"] and (not args.wrong or results["wrong_all_fail"]) else 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["prep", "sim", "device"], required=True)
    p.add_argument("--tokens", type=int, default=8192)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--blocks", default=",".join(str(b) for b in BLOCKS))
    p.add_argument("--ctx", type=int, default=None, help="실제 입력의 context 길이를 앞에서 이만큼만 쓴다")
    p.add_argument("--synthetic", default=None, help="D,F,head_dim,N 합성 입력")
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--kw", default="{}", help="cross_half_fm 추가 인자 JSON")
    p.add_argument("--set", action="append", default=[], help="cross_half_fm 추가 인자 key=value (여러 번)")
    p.add_argument("--f32", action="store_true", help="fp32 출력 변형으로 갱신항도 본다")
    p.add_argument("--three", action="store_true", help="세 커널 경로와도 비교한다")
    p.add_argument("--wrong", action="store_true")
    p.add_argument("--tag", default="")
    args = p.parse_args()
    torch.set_num_threads(min(8, os.cpu_count()))
    if args.mode == "prep":
        stage_prep(args)
    else:
        stage_check(args)


if __name__ == "__main__":
    main()
