"""잔차 fp32 경로(res32) 검증: fp32 잔차를 받은 커널이 반올림하지 않은 잔차로 계산하는지 본다. 인스턴스에서 실행한다.

    # 시뮬레이터(경계 shape: 부분 토큰 타일, 블록 안 샘플 경계)
    NKIDNN_SRC=~/nkidnn/r32/src bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/res32_check.py --kernel ffn --mode sim \
        --tokens 1000 --batch 2 --blocks 13
    # 칩. 변형마다 첫 케이스만 nki.execute로 컴파일하고 나머지는 그 NEFF를 nrtpy로 돌린다
    NKIDNN_SRC=~/nkidnn/r32/src NEURON_RT_VISIBLE_CORES=0 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/res32_check.py \
        --kernel ffn --mode device --tokens 8192 --batch 2 --wrong

kernel: ffn(ffn_half_fm), back(attn_back_fm), front(attn_front_fm: self q/k/v + RoPE, cross q, final 마지막 층 v),
        cross(cross_half_fm), gemm(gemm_fm 패치 임베딩 out_dtype=fp32).
입력
  real:   ComfyUI FP32 샘플링 캡처(10스텝, 블록 0/13/27)의 잔차 그대로(fp32, 대부분 bf16로 나타낼 수 없는 값).
          변조 벡터와 가중치는 기존 검사와 같이 bf16 값이다.
  stress: 토큰마다 큰 공통 이동(|C| 1e4..3e4) 위에 작은 내용(표준편차 50, 큰 채널 8개는 1000)을 얹은 잔차. bf16 간격
          (64..128)이 내용과 같은 크기라 bf16으로 반올림하면 내용 대부분이 사라진다. LayerNorm은 이동을 지운다.
기준값(FP32 PyTorch, 같은 bf16 가중치·변조)
  ref32: fp32 잔차 x로 계산.  ref16x: bf16(x)로 계산(bf16 잔차의 기준값).  bf16: 전부 PyTorch BF16(기준 구현의 BF16 모드).
판정
  품질: 커널 오차(ref32 대비)가 PyTorch BF16 오차의 1.5배 이하(커널 합격 기준).
  증거: 커널 출력이 ref32에 ref16x보다 분명히 가깝다(잔차 출력과 stress 입력은 절반 이하. real 입력의 LayerNorm
        뒤 값은 가깝기만 하면 된다: bf16 잔차의 반올림이 행렬곱 입력의 bf16 반올림과 같은 크기라서).
  대조: 일부러 틀린 변형(gate, 정규화 가중치, RoPE 방향, K 타일 빼먹기)은 품질 판정에서 떨어져야 한다. 같은 커널에
        bf16(x)를 넣은 결과(bf16 잔차 경로)는 stress 입력의 증거 판정에서 떨어져야 한다.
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
OUT = os.path.expanduser("~/nkidnn/out/res32")
MODEL = os.path.expanduser("~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")
ATTN_DATA = os.path.expanduser("~/nkidnn/out/attn_proj/attn_inputs_step10.pt")
FFN_DATA = os.path.expanduser("~/nkidnn/out/ffn/act_comfy_step10.pt")
KNORM = os.path.expanduser("~/nkidnn/out/cross_half/k_norm_weights.pt")
BF16 = ml_dtypes.bfloat16
HD = 128
TOL_RATIO = 1.5
EVID = 0.5            # 증거 판정: 커널-ref32 오차 < EVID x 커널-ref16x 오차

sys.path.insert(0, SRC)


def log(*a):
    print(*a, flush=True)


def rel(a, b):
    a = a.double() if torch.is_tensor(a) else torch.from_numpy(np.asarray(a, dtype=np.float64))
    b = b.double() if torch.is_tensor(b) else torch.from_numpy(np.asarray(b, dtype=np.float64))
    return float((a - b).norm() / b.norm())


def to_np_bf16(t):
    return t.contiguous().to(torch.bfloat16).view(torch.int16).numpy().view(BF16)


def fm(t):
    """[B, L, F] -> [F, B*L] fp32 NumPy."""
    B, L, Fd = t.shape
    return t.permute(2, 0, 1).reshape(Fd, B * L).float().numpy()


def x_input(x32, kind):
    """커널 입력 x_T [D, B*L]: kind "fp32"면 fp32 그대로, "bf16"이면 bf16(x)."""
    B, L, D = x32.shape
    a = x32.permute(2, 0, 1).reshape(D, B * L)
    return np.ascontiguousarray(a.float().numpy()) if kind == "fp32" else to_np_bf16(a)


def stress_x(B, L, D, seed=0):
    g = torch.Generator().manual_seed(1000 + seed)
    off = (torch.rand(B, L, 1, generator=g) * 2e4 + 1e4) * torch.sign(torch.randn(B, L, 1, generator=g))
    r = torch.randn(B, L, D, generator=g) * 50
    r[:, :, :8] *= 20
    return (off + r).float()


def bf16_share(x32):
    """bf16로 정확히 나타낼 수 있는 원소의 비율(입력이 정말 fp32 값인지 기록한다)."""
    return float((x32.to(torch.bfloat16).float() == x32).double().mean())


# --------------------------------------------------------------------------- 실행 경로


class Runner:
    """sim: 시뮬레이터. device: 변형마다 첫 호출만 nki.execute로 컴파일하고 이후는 NEFF를 nrtpy로 돌린다."""

    def __init__(self, mode, art_root, info):
        self.mode, self.art_root, self.info = mode, art_root, info
        self.neffs = {}

    extra = {}                 # --kw: 모든 호출에 더하는 커널 인자(변형 검증용)

    def __call__(self, variant, kernel, args, kw):
        import nki
        pos = [a for _, a in args]
        kw = dict(kw, **self.extra)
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


# --------------------------------------------------------------------------- 판정 도우미


def residual_judge(out_k, x_in_fm, r, stress, upd_bf):
    """잔차를 갱신하는 커널(ffn, back, cross)의 fp32 출력 판정.

    out_k: 커널 출력 [D, T] fp32. x_in_fm: 커널이 받은 잔차(fp32 경로는 x, bf16 경로는 bf16(x)) [D, T] fp32.
    r: {"out32", "upd32", "out16x", "upd16x"} [D, T] fp32. upd_bf: PyTorch BF16 갱신항.
    """
    o = np.asarray(out_k, np.float32)
    x_in = np.asarray(x_in_fm, np.float32)
    upd = o - x_in
    # fp32 출력에서 out - x로 꺼낸 갱신항은 fp32(x + upd)의 반올림(|x|의 ulp/2)보다 정확할 수 없다. 잔차가 크고
    # 갱신항이 작으면(stress 입력의 블록 0) 이 바닥이 갱신항의 수 %다. 품질 판정은 같은 반올림을 거친 기준
    # 갱신항 fp32(x + upd32) - x와 비교한다(바닥도 같이 적는다).
    upd32_r = (x_in + np.asarray(r["upd32"], np.float32)) - x_in
    res = {"out_vs_ref32": rel(o, r["out32"]), "out_vs_ref16x": rel(o, r["out16x"]),
           "ref16x_vs_ref32_out": rel(r["out16x"], r["out32"]),
           "upd_vs_ref32_raw": rel(upd, r["upd32"]), "upd_repr_floor": rel(upd32_r, r["upd32"]),
           "upd_vs_ref32": rel(upd, upd32_r), "upd_vs_ref16x": rel(upd, r["upd16x"]),
           "ref16x_vs_ref32_upd": rel(r["upd16x"], r["upd32"]), "bf16_upd": rel(upd_bf, r["upd32"]),
           "finite": bool(np.isfinite(o).all())}
    res["ratio_upd"] = res["upd_vs_ref32"] / res["bf16_upd"]
    res["evid_out"] = res["out_vs_ref32"] < EVID * res["out_vs_ref16x"]
    lim = EVID if stress else 1.0
    res["evid_ln"] = res["upd_vs_ref32"] < lim * res["upd_vs_ref16x"]
    res["quality"] = bool(res["finite"] and res["ratio_upd"] <= TOL_RATIO)
    res["evidence"] = bool(res["evid_out"] and (res["evid_ln"] or not res.get("has_ln", True)))
    return res


def fmt_res(r):
    return (f"out {r['out_vs_ref32']:.2e} vs ref32 / {r['out_vs_ref16x']:.2e} vs ref16x | upd {r['upd_vs_ref32']:.3e} "
            f"vs ref32 / {r['upd_vs_ref16x']:.3e} vs ref16x (ref16x-ref32 {r['ref16x_vs_ref32_upd']:.3e}, fp32 floor "
            f"{r['upd_repr_floor']:.1e}) | bf16 upd "
            f"{r['bf16_upd']:.3e} x{r['ratio_upd']:.2f} | quality {'ok' if r['quality'] else 'FAIL'} evidence "
            f"{'ok' if r['evidence'] else 'FAIL'}")


# --------------------------------------------------------------------------- ffn


def ffn_ref(x, sh, sc, g, w1, w2):
    D = x.shape[-1]
    h = F.layer_norm(x, (D,), eps=1e-6) * (1 + sc[:, None, :]) + sh[:, None, :]
    y = F.linear(F.gelu(F.linear(h, w1)), w2)
    return torch.addcmul(x, g[:, None, :], y), g[:, None, :].float() * y.float()


def check_ffn(args, run, results):
    import nki.language as nl
    from nkidnn.kernels.ffn import ffn_half_fm, ffn_tile_weight
    data = torch.load(FFN_DATA, mmap=True)
    log("inputs:", data["source"])
    B, ts = args.batch, args.tokens // args.batch
    order = ("x_T", "scale1p", "shift", "gate", "w1_t", "w2_t")
    first = True
    for bi in [int(b) for b in args.blocks.split(",")]:
        blk = data["blocks"][bi]
        w1, w2 = blk["w1"], blk["w2"]
        w1_t, w2_t = ffn_tile_weight(to_np_bf16(w1)), ffn_tile_weight(to_np_bf16(w2))
        sh, sc, g = (blk[k][:B].to(torch.bfloat16) for k in ("shift", "scale", "gate"))
        for kind in args.inputs.split(","):
            x32 = blk["x"][:B, :ts].float() if kind == "real" else stress_x(B, ts, w1.shape[1], bi)
            t0 = time.time()
            with torch.inference_mode():
                o32, u32 = ffn_ref(x32, sh.float(), sc.float(), g.float(), w1.float(), w2.float())
                x16f = x32.to(torch.bfloat16).float()
                o16x, u16x = ffn_ref(x16f, sh.float(), sc.float(), g.float(), w1.float(), w2.float())
                _, ubf = ffn_ref(x32.to(torch.bfloat16), sh, sc, g, w1, w2)
            r = {"out32": fm(o32), "upd32": fm(u32), "out16x": fm(o16x), "upd16x": fm(u16x)}
            ubf = fm(ubf)
            x32_fm = fm(x32)
            base = {"scale1p": (1.0 + sc.float()).numpy(), "shift": sh.float().numpy(), "gate": g.float().numpy(),
                    "w1_t": w1_t, "w2_t": w2_t}
            a32 = dict(base, x_T=x_input(x32, "fp32"))
            (ok,) = run("ffn_fp32", ffn_half_fm, [(k, a32[k]) for k in order], {})
            res = residual_judge(ok, x32_fm, r, kind == "stress", ubf)
            res.update({"bf16_exact_share": bf16_share(x32), "ref_s": round(time.time() - t0, 1)})
            # 대조 1: 같은 커널에 bf16(x) (bf16 잔차 경로, fp32 출력으로 갱신항을 본다)
            a16 = dict(base, x_T=x_input(x32, "bf16"))
            (ob,) = run("ffn_bf16_out32", ffn_half_fm, [(k, a16[k]) for k in order], {"out_dtype": nl.float32})
            res["bf16_path"] = residual_judge(ob, a16["x_T"].astype(np.float32), r, kind == "stress", ubf)
            key = f"block{bi}_{kind}"
            log(f"[{key:16s}] fp32 x : {fmt_res(res)}")
            log(f"[{key:16s}] bf16 x : {fmt_res(res['bf16_path'])}")
            if args.wrong and first:
                bad = dict(a32, gate=(g.float() * 1.25).numpy())
                (ow,) = run("ffn_fp32", ffn_half_fm, [(k, bad[k]) for k in order], {})
                res["wrong_gate_x1.25"] = residual_judge(ow, x32_fm, r, kind == "stress", ubf)
                log(f"    wrong gate x1.25: {fmt_res(res['wrong_gate_x1.25'])}")
            first = False
            results["cases"][key] = res


# --------------------------------------------------------------------------- back


def check_back(args, run, results):
    import nki.language as nl
    from nkidnn.kernels.attn_proj import attn_back_fm, attn_tile_weight
    data = torch.load(ATTN_DATA, mmap=True)
    log("inputs:", data["source"])
    c13 = _load_check13()
    B, ts = args.batch, args.tokens // args.batch
    first = True
    for bi in [int(b) for b in args.blocks.split(",")]:
        for half in [h for h in args.halves.split(",") if h in ("self", "cross")]:
            src = data["blocks"][bi][half]
            g = src["gate"][:B].to(torch.bfloat16)
            wo = src["wo"]
            wo_t = attn_tile_weight(to_np_bf16(wo))
            # 어텐션 출력: 기존 검사(13)와 같이 실제 잔차에서 FP32로 계산한 기준 어텐션 출력을 bf16으로
            case = c13.make_case(data["blocks"][bi], half, "real", args.tokens, B, data["rope"])
            f32 = lambda t: None if t is None else t.float()  # noqa: E731
            with torch.inference_mode():
                r32f = c13.front_ref(src["x"][:B, :ts].float(), *[f32(case[k]) for k in ("shift", "scale", "wq", "wk",
                                                                                         "wv", "qn", "kn")],
                                     case["rope"], torch.float32)
                o16 = c13.attn_out(case, r32f["q"], r32f.get("k"), r32f.get("v")).to(torch.bfloat16)
                y32 = F.linear(o16.float(), wo.float())
                u32 = g.float()[:, None, :] * y32
                ybf = F.linear(o16, wo)
                ubf = g.float()[:, None, :] * ybf.float()
            for kind in args.inputs.split(","):
                x32 = src["x"][:B, :ts].float() if kind == "real" else stress_x(B, ts, wo.shape[0], bi)
                t0 = time.time()
                x16f = x32.to(torch.bfloat16).float()
                r = {"out32": fm(x32 + u32), "upd32": fm(u32), "out16x": fm(x16f + u32), "upd16x": fm(u32)}
                x32_fm = fm(x32)
                o_T = to_np_bf16(o16.permute(0, 2, 1).reshape(B * o16.shape[2], ts))
                args32 = [("x_T", x_input(x32, "fp32")), ("o_T", o_T), ("gate", g.float().numpy()), ("wo_t", wo_t)]
                (ok,) = run("back_fp32", attn_back_fm, args32, {})
                res = residual_judge(ok, x32_fm, r, kind == "stress", fm(ubf))
                res["has_ln"] = False           # 갱신항은 x를 읽지 않는다(증거는 잔차 출력만)
                res["evidence"] = bool(res["evid_out"])
                res.update({"bf16_exact_share": bf16_share(x32), "ref_s": round(time.time() - t0, 1)})
                args16 = [("x_T", x_input(x32, "bf16"))] + args32[1:]
                (ob,) = run("back_bf16_out32", attn_back_fm, args16, {"out_dtype": nl.float32})
                rb = residual_judge(ob, args16[0][1].astype(np.float32), r, kind == "stress", fm(ubf))
                rb["evidence"] = bool(rb["evid_out"])
                res["bf16_path"] = rb
                key = f"block{bi}_{half}_{kind}"
                log(f"[{key:20s}] fp32 x : {fmt_res(res)}")
                log(f"[{key:20s}] bf16 x : {fmt_res(rb)}")
                if args.wrong and first:
                    bad = [args32[0], args32[1], ("gate", np.ones_like(g.float().numpy())), args32[3]]
                    (ow,) = run("back_fp32", attn_back_fm, bad, {})
                    res["wrong_gate_omitted"] = residual_judge(ow, x32_fm, r, kind == "stress", fm(ubf))
                    log(f"    wrong gate omitted: {fmt_res(res['wrong_gate_omitted'])}")
                first = False
                results["cases"][key] = res


# --------------------------------------------------------------------------- front


def _load_check13():
    import importlib.util
    spec = importlib.util.spec_from_file_location("check13", os.path.expanduser("~/nkidnn/remote/13_attn_proj_check.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _load_check19():
    import importlib.util
    spec = importlib.util.spec_from_file_location("check19", os.path.expanduser("~/nkidnn/remote/19_cross_half_check.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def final_weight():
    from safetensors import safe_open
    with safe_open(MODEL, framework="pt") as f:
        key = [k for k in f.keys() if k.endswith("final_layer.linear.weight") and "llm_adapter" not in k]
        assert len(key) == 1, key
        return f.get_tensor(key[0]).to(torch.bfloat16).clone()


def check_front(args, run, results):
    from nkidnn.kernels.attn_proj import attn_front_fm, attn_tile_weight
    c13 = _load_check13()
    data = torch.load(ATTN_DATA, mmap=True)
    log("inputs:", data["source"])
    B, ts = args.batch, args.tokens // args.batch
    fkw = {"head_dim": HD}
    wfin = final_weight() if "final" in args.halves.split(",") else None
    first = {}
    for bi in [int(b) for b in args.blocks.split(",")]:
        for half in args.halves.split(","):
            src_half = "cross" if half == "final" else half
            for kind in args.inputs.split(","):
                case = c13.make_case(data["blocks"][bi], src_half, "real", args.tokens, B, data["rope"])
                x32 = (data["blocks"][bi][src_half]["x"][:B, :ts].float() if kind == "real"
                       else stress_x(B, ts, case["wq"].shape[1], bi))
                if half == "final":
                    # 마지막 층: LayerNorm·변조 뒤 선형층 하나(v만, 특징 우선, global). 변조는 블록 27 크로스 절반 값을
                    # 대신 쓴다(커널 경로 검증용). 가중치는 실제 마지막 층(64행)을 256행으로 채운 것.
                    wv = torch.zeros(256, wfin.shape[1], dtype=torch.bfloat16)
                    wv[:wfin.shape[0]] = wfin
                    case.update(wq=None, wk=None, wv=wv, qn=None, kn=None, rope=None)
                t0 = time.time()
                refs = {}
                f32 = lambda t: None if t is None else t.float()  # noqa: E731
                with torch.inference_mode():
                    common = [f32(case[k]) for k in ("shift", "scale", "wq", "wk", "wv", "qn", "kn")]
                    refs["r32"] = c13.front_ref(x32, *common, case["rope"], torch.float32)
                    refs["r16x"] = c13.front_ref(x32.to(torch.bfloat16).float(), *common, case["rope"], torch.float32)
                    refs["rbf"] = c13.front_ref(x32.to(torch.bfloat16), *[case[k] for k in ("shift", "scale", "wq", "wk",
                                                                                          "wv", "qn", "kn")],
                                                case["rope"], torch.bfloat16)
                inp = {"scale1p": (1.0 + case["scale"].float()).numpy(), "shift": case["shift"].float().numpy()}
                if half == "final":
                    inp["wv_t"] = attn_tile_weight(to_np_bf16(case["wv"]))
                    kw = dict(fkw, layout="global", v_layout="feature")
                    names = ["v"]
                else:
                    case["x"] = x32.to(torch.bfloat16)          # front_inputs가 가중치·표를 만든다(x는 아래에서 바꾼다)
                    inp.update({k: v for k, v in c13.front_inputs(case).items() if k not in ("x_T", "scale1p", "shift")})
                    kw = fkw
                    names = ["q"] if half == "cross" else ["q", "k", "v"]
                order = c13.FRONT_ARGS

                def run_front(xkind, variant_tag, inp_=None):
                    a = dict(inp if inp_ is None else inp_, x_T=x_input(x32, xkind))
                    return run(f"front_{half}_{variant_tag}", attn_front_fm, [(k, a.get(k)) for k in order], kw)

                def to_blf(outs):
                    o = {}
                    for nm, a in zip(names, outs):
                        if half == "final":
                            o[nm] = c13.tm(np.asarray(a, np.float32), B)           # [F, T] global -> [B, L, F]
                        elif nm == "v":
                            o[nm] = c13.from_sample_tm(a, B)
                        else:
                            o[nm] = c13.from_sample_fm(a, B)
                    return o

                def judge(outs):
                    ko = to_blf(outs)
                    res = {"finite": bool(all(np.isfinite(np.asarray(a, np.float32)).all() for a in outs))}
                    ok_q, ok_e = res["finite"], True
                    for nm in names:
                        r32, r16x, rbf = refs["r32"][nm].float(), refs["r16x"][nm].float(), refs["rbf"][nm].float()
                        res[f"{nm}_vs_ref32"] = rel(ko[nm], r32)
                        res[f"{nm}_vs_ref16x"] = rel(ko[nm], r16x)
                        res[f"{nm}_ref16x_vs_ref32"] = rel(r16x, r32)
                        res[f"{nm}_bf16"] = rel(rbf, r32)
                        res[f"{nm}_ratio"] = res[f"{nm}_vs_ref32"] / res[f"{nm}_bf16"]
                        ok_q = ok_q and res[f"{nm}_ratio"] <= TOL_RATIO
                        lim = EVID if kind == "stress" else 1.0
                        ok_e = ok_e and res[f"{nm}_vs_ref32"] < lim * res[f"{nm}_vs_ref16x"]
                    if half != "final":
                        with torch.inference_mode():
                            g = lambda d, nm: (d[nm].float() if nm in d else None)  # noqa: E731
                            att = {t: c13.attn_out(case, g(refs[t], "q"), g(refs[t], "k"), g(refs[t], "v"))
                                   for t in ("r32", "r16x", "rbf")}
                            ak = c13.attn_out(case, ko["q"], ko.get("k"), ko.get("v"))
                        res["attn_vs_ref32"] = rel(ak, att["r32"])
                        res["attn_vs_ref16x"] = rel(ak, att["r16x"])
                        res["attn_bf16"] = rel(att["rbf"], att["r32"])
                        res["attn_ratio"] = res["attn_vs_ref32"] / res["attn_bf16"]
                        ok_q = ok_q and res["attn_ratio"] <= TOL_RATIO
                    res["quality"], res["evidence"] = bool(ok_q), bool(ok_e)
                    return res

                def fmt(r):
                    s = " | ".join(f"{nm} {r[nm + '_vs_ref32']:.3e}/{r[nm + '_vs_ref16x']:.3e} "
                                   f"(ref16x {r[nm + '_ref16x_vs_ref32']:.2e}, bf16 {r[nm + '_bf16']:.3e} x{r[nm + '_ratio']:.2f})"
                                   for nm in names)
                    if "attn_ratio" in r:
                        s += f" | attn {r['attn_vs_ref32']:.3e}/{r['attn_vs_ref16x']:.3e} x{r['attn_ratio']:.2f}"
                    return s + f" | quality {'ok' if r['quality'] else 'FAIL'} evidence {'ok' if r['evidence'] else 'FAIL'}"

                res = judge(run_front("fp32", "fp32"))
                res.update({"bf16_exact_share": bf16_share(x32), "ref_s": round(time.time() - t0, 1)})
                res["bf16_path"] = judge(run_front("bf16", "bf16"))
                key = f"block{bi}_{half}_{kind}"
                log(f"[{key:20s}] fp32 x : {fmt(res)}")
                log(f"[{key:20s}] bf16 x : {fmt(res['bf16_path'])}")
                if args.wrong and half not in first and half != "final":
                    first[half] = True
                    for w in (["rope_reversed", "norm_weight_omitted"] if half == "self" else ["norm_weight_omitted"]):
                        wi = dict(inp)
                        if w == "rope_reversed":
                            wi["rope_T"] = inp["rope_T"].copy()
                            wi["rope_T"][1] *= -1.0
                        else:
                            wi["q_norm_w"] = np.ones_like(inp["q_norm_w"])
                            if "k_norm_w" in inp:
                                wi["k_norm_w"] = np.ones_like(inp["k_norm_w"])
                        rw = judge(run_front("fp32", "fp32", wi))
                        res[f"wrong_{w}"] = rw
                        log(f"    wrong {w:20s}: {fmt(rw)}")
                results["cases"][key] = res


# --------------------------------------------------------------------------- cross


def check_cross(args, run, results):
    import nki.language as nl
    from nkidnn.kernels.cross_half import cross_half_fm
    c19 = _load_check19()
    data = torch.load(ATTN_DATA, mmap=True)
    kn = torch.load(KNORM)
    log("inputs:", data["source"])
    B, ts = args.batch, args.tokens // args.batch
    first = True
    for bi in [int(b) for b in args.blocks.split(",")]:
        for kind in args.inputs.split(","):
            case = c19.real_case(data, kn, bi, args.tokens, B, args.ctx)
            src = data["blocks"][bi]["cross"]
            x32 = src["x"][:B, :ts].float() if kind == "real" else stress_x(B, ts, case["wq"].shape[1], bi)
            t0 = time.time()
            f = lambda n: case[n].float()  # noqa: E731
            names = ("shift", "scale", "gate", "wq", "qn", "k", "v", "wo")
            with torch.inference_mode():
                o32, u32 = c19.half_ref(x32, *[f(n) for n in names], case["dh"])
                o16x, u16x = c19.half_ref(x32.to(torch.bfloat16).float(), *[f(n) for n in names], case["dh"])
                _, ubf = c19.half_ref(x32.to(torch.bfloat16), *[case[n] for n in names], case["dh"])
            r = {"out32": fm(o32), "upd32": fm(u32), "out16x": fm(o16x), "upd16x": fm(u16x)}
            ubf = fm(ubf)
            x32_fm = fm(x32)
            case["x"] = x32.to(torch.bfloat16)
            inp = c19.kernel_inputs(case)
            kw = {"head_dim": case["dh"]}
            a32 = dict(inp, x_T=x_input(x32, "fp32"))
            (ok,) = run("cross_fp32", cross_half_fm, [(k, a32[k]) for k in c19.ARGS], kw)
            res = residual_judge(ok, x32_fm, r, kind == "stress", ubf)
            res.update({"bf16_exact_share": bf16_share(x32), "ref_s": round(time.time() - t0, 1)})
            a16 = dict(inp, x_T=x_input(x32, "bf16"))
            (ob,) = run("cross_bf16_out32", cross_half_fm, [(k, a16[k]) for k in c19.ARGS], dict(kw, out_dtype=nl.float32))
            res["bf16_path"] = residual_judge(ob, a16["x_T"].astype(np.float32), r, kind == "stress", ubf)
            key = f"block{bi}_{kind}"
            log(f"[{key:16s}] fp32 x : {fmt_res(res)}")
            log(f"[{key:16s}] bf16 x : {fmt_res(res['bf16_path'])}")
            if args.wrong and first:
                for w in ("gate_omitted", "norm_weight_omitted"):
                    wi = dict(c19.kernel_inputs(case, wrong=w), x_T=a32["x_T"])
                    (ow,) = run("cross_fp32", cross_half_fm, [(k, wi[k]) for k in c19.ARGS], kw)
                    res[f"wrong_{w}"] = residual_judge(ow, x32_fm, r, kind == "stress", ubf)
                    log(f"    wrong {w:20s}: {fmt_res(res[f'wrong_{w}'])}")
            first = False
            results["cases"][key] = res


# --------------------------------------------------------------------------- gemm


def check_gemm(args, run, results):
    import nki.language as nl
    from nkidnn.kernels.gemm import gemm_fm
    rng = np.random.default_rng(0)
    d_in, d_out, T = args.d_in, 2048, args.tokens
    x = rng.standard_normal((d_in, T)).astype(np.float32).astype(BF16)
    w = (rng.standard_normal((d_in, d_out)) / np.sqrt(d_in)).astype(np.float32).astype(BF16)
    ref = w.astype(np.float64).T @ x.astype(np.float64)
    a = [("x_T", x), ("w", w)]
    (o32,) = run("gemm_out32", gemm_fm, a, {"out_dtype": nl.float32})
    (o16,) = run("gemm_bf16", gemm_fm, a, {})
    res = {"fp32_out_vs_ref": rel(o32, ref), "bf16_out_vs_ref": rel(np.asarray(o16, np.float32), ref),
           "rounded_ref_vs_ref": rel(ref.astype(np.float32).astype(BF16).astype(np.float32), ref),
           "out32_dtype": str(np.asarray(o32).dtype), "finite": bool(np.isfinite(o32).all())}
    res["quality"] = bool(res["finite"] and res["fp32_out_vs_ref"] < 1e-5 and res["bf16_out_vs_ref"] < 3e-3)
    res["evidence"] = bool(res["fp32_out_vs_ref"] < 0.1 * res["bf16_out_vs_ref"])
    log(f"[gemm T={T}] fp32 out {res['fp32_out_vs_ref']:.3e} | bf16 out {res['bf16_out_vs_ref']:.3e} "
        f"(rounded ref {res['rounded_ref_vs_ref']:.3e}) | quality {res['quality']} evidence {res['evidence']}")
    if args.wrong:
        (ow,) = run("gemm_out32_skipk0", gemm_fm, a, {"out_dtype": nl.float32, "skip_k": 0})
        e = rel(ow, ref)
        res["wrong_skip_k0"] = {"fp32_out_vs_ref": e, "quality": bool(np.isfinite(ow).all() and e < 1e-5)}
        log(f"    wrong skip_k=0: {e:.3e} -> {'NOT REJECTED' if res['wrong_skip_k0']['quality'] else 'rejected'}")
    results["cases"]["gemm"] = res


# --------------------------------------------------------------------------- main


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kernel", choices=["ffn", "back", "front", "cross", "gemm"], required=True)
    p.add_argument("--mode", choices=["sim", "device"], required=True)
    p.add_argument("--tokens", type=int, default=8192)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--blocks", default="0,13,27")
    p.add_argument("--halves", default="self,cross,final", help="front/back: self, cross, final(front만)")
    p.add_argument("--inputs", default="real,stress")
    p.add_argument("--ctx", type=int, default=None, help="cross: context 길이를 앞에서 이만큼만")
    p.add_argument("--d-in", type=int, default=64, help="gemm: 입력 특징 수(패치 임베딩 64)")
    p.add_argument("--wrong", action="store_true")
    p.add_argument("--tag", default="")
    p.add_argument("--kw", default="{}", help='모든 커널 호출에 더할 인자 JSON, 예: {"x32_load": "a"}')
    args = p.parse_args()
    torch.set_num_threads(min(8, os.cpu_count()))
    import nkidnn.kernels.attn_proj  # noqa: F401  (NKIDNN_SRC의 패키지를 먼저 올린다: 기존 검사 모듈이 경로를 바꿔도 이것을 쓴다)
    import nkidnn
    log("nkidnn from", os.path.dirname(nkidnn.__file__))
    shape_tag = f"T{args.tokens}_B{args.batch}" + (f"_N{args.ctx}" if args.ctx else "")
    results = {"kernel": args.kernel, "mode": args.mode, "tokens": args.tokens, "batch": args.batch,
               "src": os.path.dirname(nkidnn.__file__), "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG"),
               "compiled": {}, "cases": {}}
    run = Runner(args.mode, os.path.join(OUT, f"art_{args.kernel}_{shape_tag}{args.tag}"), results["compiled"])
    run.extra = json.loads(args.kw)
    results["kw"] = run.extra
    {"ffn": check_ffn, "back": check_back, "front": check_front, "cross": check_cross, "gemm": check_gemm}[args.kernel](
        args, run, results)
    cases = results["cases"].values()
    results["all_quality"] = all(c["quality"] for c in cases)
    results["all_evidence"] = all(c["evidence"] for c in cases)
    wrong = [v for c in cases for k, v in c.items() if k.startswith("wrong_")]
    results["wrong_all_rejected"] = all(not w["quality"] for w in wrong) if wrong else None
    stress_b16 = [c["bf16_path"] for k, c in results["cases"].items() if "bf16_path" in c and k.endswith("stress")]
    results["bf16_path_stress_rejected"] = all(not b["evidence"] for b in stress_b16) if stress_b16 else None
    path = os.path.join(OUT, f"check_{args.kernel}_{args.mode}_{shape_tag}{args.tag}.json")
    os.makedirs(OUT, exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=1)
    log(json.dumps({k: v for k, v in results.items() if k not in ("cases",)}))
    log("saved", path)
    ok = results["all_quality"] and results["all_evidence"] and results["wrong_all_rejected"] is not False \
        and results["bf16_path_stress_rejected"] is not False
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
