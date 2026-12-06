"""attn_front_fm, attn_back_fm을 실제 Anima 가중치와 실제 활성값으로 검증한다. 인스턴스에서 실행한다.

    # 1) ComfyUI 캡처(10스텝)와 체크포인트에서 블록 0/13/27의 self/cross 어텐션 절반 입력을 만들고,
    #    기준 식이 캡처된 self_attn.out, cross_attn.out을 재현하는지 확인한다
    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/13_attn_proj_check.py --mode prep
    # 2) 시뮬레이터(부분 타일, 샘플 경계가 블록 안에 걸리는 shape)
    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/13_attn_proj_check.py --mode sim --tokens 1000
    # 3) 칩. 변형마다 첫 케이스만 nki.execute로 컴파일하고 나머지는 그 NEFF를 nrtpy로 돌린다
    NEURON_RT_VISIBLE_CORES=0 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/13_attn_proj_check.py --mode device --tokens 8192

기준값은 같은 bf16 입력(x, 가중치, bf16로 반올림한 shift/scale/gate, fp32 RoPE 표)을 FP32로 계산한
독립 구현(cosmos_predict2)과 같은 식이다. 같은 입력을 PyTorch BF16으로 돌린 오차도 재서 커널 오차가
그 1.5배 이하인지 본다. q, k는 softmax로 들어가므로 q, k, v 각각의 상대 L2와 함께
SDPA(q, k, v)를 FP32로 계산한 어텐션 출력의 오차도 본다(커널 q/k/v 대 기준 q/k/v, bf16 q/k/v 대 기준).
뒤 커널은 갱신된 residual과 갱신항(gate * W_o o, fp32 출력 변형)을 따로 본다.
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
OUT = os.path.expanduser("~/nkidnn/out/attn_proj")
MODEL = os.path.expanduser("~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")
COMFY_CAPTURE = os.path.expanduser("~/nkidnn/out/capture/step10_blocks.pt")
DATA = os.path.join(OUT, "attn_inputs_step10.pt")
BLOCKS = (0, 13, 27)
BF16 = ml_dtypes.bfloat16
TOL_RATIO = 1.5
HD = 128

sys.path.insert(0, SRC)


def log(*a):
    print(*a, flush=True)


def rel_l2(a, b):
    a = torch.as_tensor(np.asarray(a, dtype=np.float64)) if not torch.is_tensor(a) else a.double()
    b = torch.as_tensor(np.asarray(b, dtype=np.float64)) if not torch.is_tensor(b) else b.double()
    return float((a - b).norm() / b.norm())


# --------------------------------------------------------------------------- 기준 식


def rope_split_half(x, rope):
    """cosmos_predict2.apply_rope_split_half와 같은 식. x [B, L, H, dh], rope [2, L, dh/2] fp32."""
    from nkidnn.models.cosmos_predict2 import apply_rope_split_half
    return apply_rope_split_half(x, rope)


def front_ref(x, shift, scale, wq, wk, wv, qn, kn, rope, compute_dtype):
    """SelfAttentionHalf 앞부분: h, q, k, v. x [B, L, D]. 입력 dtype 그대로 계산(bf16이면 기준 구현과 같은 반올림)."""
    D = x.shape[-1]
    h = F.layer_norm(x, (D,), eps=1e-6) * (1 + scale[:, None, :]) + shift[:, None, :]
    h = h.to(compute_dtype)
    B, L, _ = h.shape
    res = {}
    for nm, w, nw in (("q", wq, qn), ("k", wk, kn), ("v", wv, None)):
        if w is None:
            continue
        y = F.linear(h, w)
        if nw is not None:
            y = y.view(B, L, -1, HD)
            y = F.rms_norm(y, (HD,), nw, eps=1e-6)
            if rope is not None:
                y = rope_split_half(y, rope)
            y = y.reshape(B, L, -1)
        res[nm] = y
    return res


def sdpa(q, k, v):
    """[B, L, H*dh] -> fp32 SDPA 출력 [B, L, H*dh]."""
    B, Lq, Fq = q.shape
    Lk = k.shape[1]
    H = Fq // HD
    o = F.scaled_dot_product_attention(q.float().view(B, Lq, H, HD).transpose(1, 2),
                                       k.float().view(B, Lk, H, HD).transpose(1, 2),
                                       v.float().view(B, Lk, H, HD).transpose(1, 2))
    return o.transpose(1, 2).reshape(B, Lq, Fq)


def fm(t):
    """[B, L, F] -> [F, B*L] fp32 NumPy."""
    B, L, Fd = t.shape
    return t.permute(2, 0, 1).reshape(Fd, B * L).float().numpy()


def tm(a, B):
    """[F, B*L] NumPy -> [B, L, F] torch fp32."""
    Fd, T = a.shape
    return torch.from_numpy(np.asarray(a, dtype=np.float32)).reshape(Fd, B, T // B).permute(1, 2, 0)


def from_sample_fm(a, B):
    """q, k 출력 [B*F, L] (샘플 우선, 특징 우선) -> [B, L, F] torch fp32."""
    BF, L = a.shape
    return torch.from_numpy(np.asarray(a, dtype=np.float32)).reshape(B, BF // B, L).permute(0, 2, 1)


def from_sample_tm(a, B):
    """v 출력 [L, B*F] (토큰 우선) -> [B, L, F] torch fp32."""
    L, BF = a.shape
    return torch.from_numpy(np.asarray(a, dtype=np.float32)).reshape(L, B, BF // B).permute(1, 0, 2)


def to_np_bf16(t):
    return t.contiguous().to(torch.bfloat16).view(torch.int16).numpy().view(BF16)


# --------------------------------------------------------------------------- 입력 준비


def stage_prep(args):
    from safetensors.torch import load_file
    from nkidnn.models import cosmos_predict2 as cp2
    sd = cp2.strip_state_dict_prefix(load_file(MODEL))
    model = cp2.build_model(sd, dtype=torch.float32)
    del sd
    d = torch.load(COMFY_CAPTURE, mmap=True)
    c = d["calls"][0]
    rope = model.pos_embedder(1, 64, 64)                       # [2, 4096, 64] fp32, 1024x1024 격자
    out = {"source": f"ComfyUI fp32 capture step {d['step']} sigma {d['sigma']:.4f}, batch 2, 1024x1024",
           "rope": rope.clone(), "blocks": {}}
    with torch.inference_mode():
        for i in BLOCKS:
            k = f"block{i:02d}"
            blk = model.blocks[i]
            emb, lora = c[f"{k}.emb"], c[f"{k}.adaln_lora"]
            B = emb.shape[0]
            D = emb.shape[-1]
            x_in = c[f"{k}.x_in"].reshape(B, -1, D)

            def mods(half):
                m = (c[f"{k}.adaln_mod.{half}"] + lora)[:, 0]
                return m.chunk(3, dim=-1)

            sa, ca = blk.self_attn, blk.cross_attn
            # 기준 식이 캡처를 재현하는지(fp32 입력 그대로): self_attn.out = output_proj(SDPA(...))
            sh, sc, g = mods("self_attn")
            r = front_ref(x_in, sh, sc, sa.q_proj.weight, sa.k_proj.weight, sa.v_proj.weight, sa.q_norm.weight,
                          sa.k_norm.weight, rope, torch.float32)
            sa_out = F.linear(sdpa(r["q"], r["k"], r["v"]), sa.output_proj.weight)
            cap_sa = c[f"{k}.self_attn.out"].reshape(B, -1, D)
            x_mid = torch.addcmul(x_in, g[:, None], cap_sa)
            sh2, sc2, g2 = mods("cross_attn")
            ctx = c[f"{k}.crossattn_emb"]
            r2 = front_ref(x_mid, sh2, sc2, ca.q_proj.weight, None, None, ca.q_norm.weight, None, None,
                           torch.float32)
            kc = F.rms_norm(F.linear(ctx, ca.k_proj.weight).view(B, -1, 16, HD), (HD,), ca.k_norm.weight,
                            eps=1e-6).reshape(B, ctx.shape[1], -1)
            vc = F.linear(ctx, ca.v_proj.weight)
            ca_out = F.linear(sdpa(r2["q"], kc, vc), ca.output_proj.weight)
            cap_ca = c[f"{k}.cross_attn.out"].reshape(B, -1, D)
            chk = {"self_attn_out_rel": rel_l2(sa_out, cap_sa), "cross_attn_out_rel": rel_l2(ca_out, cap_ca),
                   "self_in_rel": rel_l2(F.layer_norm(x_in, (D,), eps=1e-6) * (1 + sc[:, None]) + sh[:, None],
                                         c[f"{k}.self_attn.in"].reshape(B, -1, D)),
                   "gate_sa_absmax": g.abs().max().item(), "gate_ca_absmax": g2.abs().max().item(),
                   "q_absmax": r["q"].abs().max().item(), "k_absmax": r["k"].abs().max().item()}
            log(f"block {i}: {json.dumps(chk)}")
            w = lambda t: t.detach().to(torch.bfloat16).clone()  # noqa: E731  체크포인트가 bf16이라 그대로다
            out["blocks"][i] = {
                "self": {"x": x_in.clone(), "shift": sh.clone(), "scale": sc.clone(), "gate": g.clone(),
                         "wq": w(sa.q_proj.weight), "wk": w(sa.k_proj.weight), "wv": w(sa.v_proj.weight),
                         "wo": w(sa.output_proj.weight), "qn": w(sa.q_norm.weight), "kn": w(sa.k_norm.weight)},
                "cross": {"x": x_mid.clone(), "shift": sh2.clone(), "scale": sc2.clone(), "gate": g2.clone(),
                          "wq": w(ca.q_proj.weight), "wo": w(ca.output_proj.weight), "qn": w(ca.q_norm.weight),
                          "k_ctx": kc.clone(), "v_ctx": vc.clone()},
                "check": chk}
    os.makedirs(OUT, exist_ok=True)
    torch.save(out, DATA)
    log("saved", DATA)


# --------------------------------------------------------------------------- 케이스


def make_case(blk, half, kind, tokens, batch, rope_full, seed=0):
    """-> 입력(bf16로 반올림한 torch 텐서)과 기준값. kind: real(캡처) / random."""
    src = blk[half]
    ts = tokens // batch
    D = src["wq"].shape[1]
    if kind == "real":
        x = src["x"][:batch, :ts]
        sh, sc, g = src["shift"][:batch], src["scale"][:batch], src["gate"][:batch]
    else:
        gen = torch.Generator().manual_seed(seed)
        x = torch.randn(batch, ts, D, generator=gen) * 300 + torch.randn(batch, ts, 1, generator=gen) * 100
        x[:, :, :8] *= 30
        sh, sc = (torch.randn(batch, D, generator=gen) * 5 for _ in range(2))
        g = torch.randn(batch, D, generator=gen) * 20
    b16 = lambda t: t.to(torch.bfloat16)  # noqa: E731
    case = {"half": half, "x": b16(x), "shift": b16(sh), "scale": b16(sc), "gate": b16(g), "batch": batch,
            "tokens": tokens, "wq": src["wq"], "wo": src["wo"], "qn": src["qn"]}
    if half == "self":
        case.update(wk=src["wk"], wv=src["wv"], kn=src["kn"], rope=rope_full[:, :ts].contiguous())
    else:
        case.update(wk=None, wv=None, kn=None, rope=None, k_ctx=src["k_ctx"][:batch], v_ctx=src["v_ctx"][:batch])
    return case


def front_refs(case):
    f32 = lambda t: None if t is None else t.float()  # noqa: E731
    with torch.inference_mode():
        r32 = front_ref(*[f32(case[k]) for k in ("x", "shift", "scale", "wq", "wk", "wv", "qn", "kn")],
                        case["rope"], torch.float32)
        r16 = front_ref(*[case[k] for k in ("x", "shift", "scale", "wq", "wk", "wv", "qn", "kn")],
                        case["rope"], torch.bfloat16)
    return r32, r16


def attn_out(case, q, k, v):
    if case["half"] == "self":
        return sdpa(q, k, v)
    return sdpa(q, case["k_ctx"], case["v_ctx"])        # cross: k, v는 텍스트에서 밖에서 구한 fp32 값


def front_inputs(case, wrong=None):
    from nkidnn.kernels.attn_proj import (attn_rope_table_fm, attn_tile_qk_weight, attn_tile_v_weight_tm,
                                          attn_tile_weight)
    x = case["x"]
    B, ts, D = x.shape
    inp = {"x_T": to_np_bf16(x.permute(2, 0, 1).reshape(D, B * ts)),
           "scale1p": (1.0 + case["scale"].float()).numpy(), "shift": case["shift"].float().numpy()}
    cache = case.setdefault("_tiled", {})
    if "wq_t" not in cache:
        cache["wq_t"] = attn_tile_qk_weight(to_np_bf16(case["wq"]), HD)
        if case["wk"] is not None:
            cache["wk_t"] = attn_tile_qk_weight(to_np_bf16(case["wk"]), HD)
            cache["wv_t"] = attn_tile_v_weight_tm(to_np_bf16(case["wv"]))
        cache["wo_t"] = attn_tile_weight(to_np_bf16(case["wo"]))
    inp["wq_t"] = cache["wq_t"]
    inp["q_norm_w"] = case["qn"].float().numpy()
    if case["wk"] is not None:
        inp["wk_t"], inp["wv_t"] = cache["wk_t"], cache["wv_t"]
        inp["k_norm_w"] = case["kn"].float().numpy()
        inp["rope_T"] = attn_rope_table_fm(case["rope"].numpy())
    if wrong == "rope_reversed":
        inp["rope_T"] = inp["rope_T"].copy()
        inp["rope_T"][1] *= -1.0                            # 회전 방향을 뒤집는다(짝 순서를 바꾼 것과 같다)
    if wrong == "norm_weight_omitted":
        inp["q_norm_w"] = np.ones_like(inp["q_norm_w"])
        if "k_norm_w" in inp:
            inp["k_norm_w"] = np.ones_like(inp["k_norm_w"])
    return inp


FRONT_ARGS = ("x_T", "scale1p", "shift", "wq_t", "wk_t", "wv_t", "q_norm_w", "k_norm_w", "rope_T")


def judge_front(case, outs, refs):
    r32, r16 = refs
    names = ["q"] if case["half"] == "cross" else ["q", "k", "v"]
    B = case["batch"]
    k_out = {nm: (from_sample_tm(o, B) if nm == "v" else from_sample_fm(o, B)) for nm, o in zip(names, outs)}
    res = {}
    for nm in names:
        res[f"{nm}_kernel"] = rel_l2(k_out[nm], r32[nm])
        res[f"{nm}_bf16"] = rel_l2(r16[nm].float(), r32[nm])
        res[f"{nm}_ratio"] = res[f"{nm}_kernel"] / res[f"{nm}_bf16"]
    get = lambda d, nm: d.get(nm)  # noqa: E731
    with torch.inference_mode():
        a32 = attn_out(case, r32["q"], get(r32, "k"), get(r32, "v"))
        ak = attn_out(case, k_out["q"], k_out.get("k"), k_out.get("v"))
        a16 = attn_out(case, r16["q"].float(), (r16["k"].float() if "k" in r16 else None),
                       (r16["v"].float() if "v" in r16 else None))
    res["attn_kernel"] = rel_l2(ak, a32)
    res["attn_bf16"] = rel_l2(a16, a32)
    res["attn_ratio"] = res["attn_kernel"] / res["attn_bf16"]
    res["finite"] = bool(all(np.isfinite(np.asarray(o, dtype=np.float32)).all() for o in outs))
    res["pass"] = bool(res["finite"] and all(res[f"{nm}_ratio"] <= TOL_RATIO for nm in names)
                       and res["attn_ratio"] <= TOL_RATIO)
    res["_attn32"] = a32
    return res


def fmt_front(r):
    s = " | ".join(f"{nm} {r[nm + '_kernel']:.3e}/{r[nm + '_bf16']:.3e} x{r[nm + '_ratio']:.2f}"
                   for nm in "qkv" if nm + "_kernel" in r)
    return (s + f" | attn {r['attn_kernel']:.3e}/{r['attn_bf16']:.3e} x{r['attn_ratio']:.2f} "
            f"{'PASS' if r['pass'] else 'FAIL'}")


def back_case(case, a32):
    """뒤 커널 입력: 기준 어텐션 출력(fp32)을 bf16으로. 기준 residual, 갱신항."""
    B = case["batch"]
    o16 = a32.to(torch.bfloat16)
    x16, g16, wo16 = case["x"], case["gate"], case["wo"]
    with torch.inference_mode():
        y32 = F.linear(o16.float(), wo16.float())
        upd32 = g16.float()[:, None, :] * y32
        out32 = x16.float() + upd32
        y16 = F.linear(o16, wo16)
        out16 = torch.addcmul(x16, g16[:, None, :], y16)
        upd16 = g16.float()[:, None, :] * y16.float()
    # 어텐션 코어 출력과 같은 샘플 우선 배치 [B*F, L]
    return {"o_T": to_np_bf16(o16.permute(0, 2, 1).reshape(o16.shape[0] * o16.shape[2], o16.shape[1])),
            "x_T": to_np_bf16(x16.permute(2, 0, 1).reshape(x16.shape[2], -1)),
            "gate": g16.float().numpy(), "out32": fm(out32), "upd32": fm(upd32), "out16": fm(out16),
            "upd16": fm(upd16), "B": B}


def judge_back(bc, out, out_f32):
    x = bc["x_T"].astype(np.float32)
    r = {"out_kernel": rel_l2(np.asarray(out, np.float32), bc["out32"]), "out_bf16": rel_l2(bc["out16"], bc["out32"]),
         "upd_kernel_f32": rel_l2(np.asarray(out_f32, np.float32) - x, bc["upd32"]),
         "upd_bf16": rel_l2(bc["upd16"], bc["upd32"]),
         "upd_via_out_kernel": rel_l2(np.asarray(out, np.float32) - x, bc["upd32"]),
         "upd_via_out_bf16": rel_l2(bc["out16"] - x, bc["upd32"])}
    r["ratio_out"] = r["out_kernel"] / r["out_bf16"]
    r["ratio_upd"] = r["upd_kernel_f32"] / r["upd_bf16"]
    r["ratio_upd_via_out"] = r["upd_via_out_kernel"] / r["upd_via_out_bf16"]
    r["pass"] = bool(np.isfinite(np.asarray(out, np.float32)).all() and r["ratio_out"] <= TOL_RATIO
                     and r["ratio_upd"] <= TOL_RATIO and r["ratio_upd_via_out"] <= TOL_RATIO)
    return r


def fmt_back(r):
    return (f"out {r['out_kernel']:.3e}/{r['out_bf16']:.3e} x{r['ratio_out']:.2f} | upd(f32 out) "
            f"{r['upd_kernel_f32']:.3e}/{r['upd_bf16']:.3e} x{r['ratio_upd']:.2f} | upd via bf16 out "
            f"{r['upd_via_out_kernel']:.3e}/{r['upd_via_out_bf16']:.3e} x{r['ratio_upd_via_out']:.2f} "
            f"{'PASS' if r['pass'] else 'FAIL'}")


# --------------------------------------------------------------------------- 실행 경로


class Runner:
    """sim: 시뮬레이터. device: 변형마다 첫 호출만 nki.execute로 컴파일하고 이후는 NEFF를 nrtpy로 돌린다."""

    def __init__(self, mode, art_root, info):
        self.mode, self.art_root, self.info = mode, art_root, info
        self.neffs = {}

    def __call__(self, variant, kernel, args, kw):
        """args: [(이름, 배열 또는 None)]. 반환: 출력 배열 튜플."""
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
            key = next((k for k in amap if name == k or name.endswith(k)), None)
            if key is None:
                raise SystemExit(f"cannot map NEFF input {name}")
            ins[name] = NrtpyTensor.from_numpy(np.ascontiguousarray(amap[key]), name=name)
        res = model(inputs=ins)
        raw = [np.ascontiguousarray(v.numpy()) for v in res.values()]
        if order is None:
            # 첫 실행에서 nki.execute 출력과 값을 맞대 출력 순서를 정한다
            order = []
            for i, (dt, shp) in enumerate(zip(dtypes, shapes)):
                for j, a in enumerate(raw):
                    if j in order:
                        continue
                    v = a.view(np.uint8).view(dt).reshape(shp)
                    if ref_outs is None or np.array_equal(v.view(np.uint8), np.ascontiguousarray(ref_outs[i]).view(np.uint8)):
                        order.append(j)
                        break
                else:
                    raise SystemExit(f"cannot match NEFF output for kernel output {i}")
            self.neffs[variant] = (model, dtypes, shapes, order)
        return tuple(raw[order[i]].view(np.uint8).view(dtypes[i]).reshape(shapes[i]) for i in range(len(dtypes)))


def stage_check(args):
    import nki.language as nl
    from nkidnn.kernels.attn_proj import attn_back_fm, attn_front_fm
    data = torch.load(DATA)
    log("inputs:", data["source"])
    fkw = {"tok_block": args.tok_block, "head_dim": HD, **json.loads(args.kw)}
    bkw = json.loads(args.bkw)
    results = {"mode": args.mode, "tokens": args.tokens, "batch": args.batch, "front_kw": fkw, "back_kw": bkw,
               "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG"), "compiled": {}, "cases": {}}
    art_root = os.path.join(OUT, f"art_T{args.tokens}_B{args.batch}{args.tag}")
    run = Runner(args.mode, art_root, results["compiled"])
    halves = args.halves.split(",")
    for bi in [int(b) for b in args.blocks.split(",")]:
        for half in halves:
            for kind in args.inputs.split(","):
                case = make_case(data["blocks"][bi], half, kind, args.tokens, args.batch, data["rope"])
                t0 = time.time()
                refs = front_refs(case)
                inp = front_inputs(case)
                fargs = [(k, inp.get(k)) for k in FRONT_ARGS]
                outs = run(f"front_{half}", attn_front_fm, fargs, fkw)
                rf = judge_front(case, outs, refs)
                a32 = rf.pop("_attn32")
                bc = back_case(case, a32)
                bargs = [("x_T", bc["x_T"]), ("o_T", bc["o_T"]), ("gate", bc["gate"]), ("wo_t", inp_wo(case))]
                (ob,) = run("back", attn_back_fm, bargs, bkw)
                (ob32,) = run("back_f32", attn_back_fm, bargs, dict(bkw, out_dtype=nl.float32))
                rb = judge_back(bc, ob, ob32)
                key = f"block{bi}_{half}_{kind}"
                results["cases"][key] = {"front": rf, "back": rb, "s": round(time.time() - t0, 1)}
                log(f"[{key:22s} T={args.tokens}] FRONT {fmt_front(rf)}")
                log(f"[{key:22s} T={args.tokens}] BACK  {fmt_back(rb)}")
                if args.wrong and kind == args.inputs.split(",")[0] and bi == int(args.blocks.split(",")[0]):
                    bad = {}
                    for w in (["rope_reversed", "norm_weight_omitted"] if half == "self" else ["norm_weight_omitted"]):
                        wi = front_inputs(case, wrong=w)
                        o = run(f"front_{half}", attn_front_fm, [(k, wi.get(k)) for k in FRONT_ARGS], fkw)
                        r = judge_front(case, o, refs)
                        r.pop("_attn32")
                        bad[w] = r
                        log(f"    wrong front {w:20s}: {fmt_front(r)}")
                    # 뒤: head 두 개의 순서를 바꾼 o(배치 실수), gate를 빼먹은 경우
                    o_sw = bc["o_T"].copy()
                    o_sw[0:HD], o_sw[HD:2 * HD] = bc["o_T"][HD:2 * HD], bc["o_T"][0:HD]
                    for w, bargs_w in (("o_heads_swapped", [("x_T", bc["x_T"]), ("o_T", o_sw), ("gate", bc["gate"]),
                                                            ("wo_t", inp_wo(case))]),
                                       ("gate_omitted", [("x_T", bc["x_T"]), ("o_T", bc["o_T"]),
                                                         ("gate", np.ones_like(bc["gate"])), ("wo_t", inp_wo(case))])):
                        (o1,) = run("back", attn_back_fm, bargs_w, bkw)
                        (o2,) = run("back_f32", attn_back_fm, bargs_w, dict(bkw, out_dtype=nl.float32))
                        r = judge_back(bc, o1, o2)
                        bad[w] = r
                        log(f"    wrong back  {w:20s}: {fmt_back(r)}")
                    results["cases"][key]["wrong_variants"] = bad
    results["all_pass"] = all(c["front"]["pass"] and c["back"]["pass"] for c in results["cases"].values())
    if args.wrong:
        results["wrong_all_fail"] = all(not w["pass"] for c in results["cases"].values()
                                        for w in c.get("wrong_variants", {}).values())
    path = os.path.join(OUT, f"check_{args.mode}_T{args.tokens}_B{args.batch}_lnc{results['lnc']}{args.tag}.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=1)
    log(json.dumps({k: v for k, v in results.items() if k != "cases"}))
    log("saved", path)
    sys.exit(0 if results["all_pass"] else 1)


def inp_wo(case):
    return case["_tiled"]["wo_t"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["prep", "sim", "device"], required=True)
    p.add_argument("--tokens", type=int, default=8192)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--blocks", default=",".join(str(b) for b in BLOCKS))
    p.add_argument("--halves", default="self,cross")
    p.add_argument("--inputs", default="real,random")
    p.add_argument("--tok-block", type=int, default=512)
    p.add_argument("--kw", default="{}", help="attn_front_fm 추가 인자 JSON")
    p.add_argument("--bkw", default="{}", help="attn_back_fm 추가 인자 JSON")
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
