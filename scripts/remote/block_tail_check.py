"""block_tail_fm(블록 뒷부분 융합 커널)을 실제 Anima 활성값과 합성 입력으로 검증한다. 인스턴스에서 실행한다.

    # 1) 체크포인트와 ComfyUI 캡처(10스텝)에서 블록 0/13/27의 입력, 변조, 가중치, 다음 블록(1/14) 앞단을 만든다
    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/block_tail_check.py --mode prep
    # 2) 시뮬레이터(합성: D,F,H,head_dim,N)
    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/block_tail_check.py --mode sim --synthetic 256,256,1024,128,77 \
        --tokens 1000 --batch 2 --four
    # 3) 칩. 변형마다 첫 케이스만 nki.execute로 컴파일하고 나머지 블록은 그 NEFF를 nrtpy로 돌린다
    NEURON_RT_VISIBLE_CORES=0 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/block_tail_check.py --mode device \
        --tokens 8192 --batch 2 --four --wrong

입력: x(블록 입력, 캡처), o_sa = bf16(SDPA_fp32(셀프 앞단_fp32(x))) (커널과 네 커널 경로가 같은 값을 받는다).
기준값(FP32)은 같은 bf16 입력(x, o_sa, 가중치, bf16로 반올림한 변조 벡터, bf16 K/V, fp32 RoPE)을 FP32로 계산한
cosmos_predict2의 세 절반과 다음 블록 앞단이다. 같은 계산을 PyTorch BF16(기준 구현 BF16 모드의 반올림)으로 돌린
오차를 재서 커널 오차가 그 1.5배 이하인지 본다: x3, 갱신항(x3 - x), 다음 블록 q/k/v, 그리고 q/k/v로 FP32 SDPA를
돌린 셀프 어텐션 출력. --four는 지금의 네 커널 경로(attn_back_fm -> cross_half_fm -> ffn_half_fm ->
attn_front_fm)를 같은 입력으로 돌려 직접 비교한다. 블록 27(또는 --last)은 마지막 블록 판(x3만)이다.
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
OUT = os.path.expanduser("~/nkidnn/out/block_tail")
MODEL = os.path.expanduser("~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")
CAPTURE = os.path.expanduser("~/nkidnn/out/capture/step10_blocks.pt")
DATA = os.path.join(OUT, "tail_inputs_step10.pt")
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


def from_sample_fm(a, B):
    """[B*F, L] (샘플 우선) -> [B, L, F] torch fp32."""
    BF, L = a.shape
    return torch.from_numpy(np.asarray(a, dtype=np.float32)).reshape(B, BF // B, L).permute(0, 2, 1)


def from_sample_tm(a, B):
    """[L, B*F] (토큰 우선) -> [B, L, F] torch fp32."""
    L, BF = a.shape
    return torch.from_numpy(np.asarray(a, dtype=np.float32)).reshape(L, B, BF // B).permute(1, 0, 2)


# --------------------------------------------------------------------------- 기준 식


def _ln_mod(x, sh, sc, dtype):
    D = x.shape[-1]
    h = F.layer_norm(x, (D,), eps=1e-6)
    return (h * (1 + sc[:, None, :]) + sh[:, None, :]).to(dtype)


def front(x, sh, sc, wq, wk, wv, qn, kn, rope, dh, dtype):
    """SelfAttentionHalf 앞부분: q, k, v [B, L, F]."""
    from nkidnn.models.cosmos_predict2 import apply_rope_split_half
    h = _ln_mod(x, sh, sc, dtype)
    B, L, _ = h.shape
    out = []
    for w, nw in ((wq, qn), (wk, kn), (wv, None)):
        y = F.linear(h, w)
        if nw is not None:
            y = apply_rope_split_half(F.rms_norm(y.view(B, L, -1, dh), (dh,), nw, eps=1e-6), rope).reshape(B, L, -1)
        out.append(y)
    return out


def sdpa(q, k, v, dh, scale=None):
    """[B, Lq, H*dh] -> [B, Lq, H*dh] (입력 dtype)."""
    B, Lq, Fq = q.shape
    Lk = k.shape[1]
    H = Fq // dh
    o = F.scaled_dot_product_attention(q.view(B, Lq, H, dh).transpose(1, 2), k.view(B, Lk, H, dh).transpose(1, 2),
                                       v.view(B, Lk, H, dh).transpose(1, 2), scale=scale)
    return o.transpose(1, 2).reshape(B, Lq, Fq)


def chain(case, dtype):
    """B -> C -> F (-> N). 입력 dtype은 dtype으로 맞춘다(bf16이면 기준 구현 BF16 모드와 같은 반올림)."""
    c = lambda t: None if t is None else t.to(dtype)  # noqa: E731
    dh = case["dh"]
    x, o = c(case["x"]), c(case["o_sa"])
    sa, ca, ff, nx = case["sa"], case["ca"], case["ff"], case["nx"]
    B, L, D = x.shape
    x1 = torch.addcmul(x, c(sa["gate"])[:, None], F.linear(o, c(sa["wo"])).to(dtype))
    h = _ln_mod(x1, c(ca["shift"]), c(ca["scale"]), dtype)
    H = ca["wq"].shape[0] // dh
    q = F.rms_norm(F.linear(h, c(ca["wq"])).view(B, L, H, dh), (dh,), c(ca["qn"]), eps=1e-6).reshape(B, L, -1)
    o2 = sdpa(q, c(ca["k"]), c(ca["v"]), dh, case.get("sm_scale"))
    x2 = torch.addcmul(x1, c(ca["gate"])[:, None], F.linear(o2, c(ca["wo"])).to(dtype))
    h = _ln_mod(x2, c(ff["shift"]), c(ff["scale"]), dtype)
    x3 = torch.addcmul(x2, c(ff["gate"])[:, None], F.linear(F.gelu(F.linear(h, c(ff["w1"]))), c(ff["w2"])).to(dtype))
    res = {"x3": x3}
    if nx is not None:
        q, k, v = front(x3, c(nx["shift"]), c(nx["scale"]), c(nx["wq"]), c(nx["wk"]), c(nx["wv"]), c(nx["qn"]),
                        c(nx["kn"]), case["rope"], dh, dtype)
        res.update(q=q, k=k, v=v)
    return res


# --------------------------------------------------------------------------- 입력


def stage_prep(args):
    from safetensors.torch import load_file
    from nkidnn.models import cosmos_predict2 as cp2
    sd = cp2.strip_state_dict_prefix(load_file(MODEL))
    model = cp2.build_model(sd, dtype=torch.float32)
    del sd
    d = torch.load(CAPTURE, mmap=True)
    c = d["calls"][0]
    rope = model.pos_embedder(1, 64, 64)                       # [2, 4096, 64] fp32, 1024x1024 격자
    out = {"source": f"ComfyUI fp32 capture step {d['step']} sigma {d['sigma']:.4f}, batch 2, 1024x1024",
           "rope": rope.clone(), "blocks": {}}
    w = lambda t: t.detach().to(torch.bfloat16).clone()  # noqa: E731  체크포인트가 bf16이라 그대로다
    nblk = len(model.blocks)
    with torch.inference_mode():
        for i in BLOCKS:
            k = f"block{i:02d}"
            blk = model.blocks[i]
            emb, lora = c[f"{k}.emb"], c[f"{k}.adaln_lora"]
            B, D = emb.shape[0], emb.shape[-1]
            x_in = c[f"{k}.x_in"].reshape(B, -1, D)
            ctx = c[f"{k}.crossattn_emb"]

            def mods(half):
                m = (c[f"{k}.adaln_mod.{half}"] + lora)[:, 0]
                return [t.clone() for t in m.chunk(3, dim=-1)]
            x_out = blk(x_in, emb, lora, ctx, rope)
            chk = {"block_out_vs_capture": float((x_out - c[f"{k}.x_out"].reshape(B, -1, D)).norm()
                                                 / c[f"{k}.x_out"].norm())}
            sa, ca, mlp = blk.self_attn, blk.cross_attn, blk.mlp
            kc, vc = ca.context_kv(ctx)
            ent = {"x": x_in.clone(), "check": chk}
            sh, sc, g = mods("self_attn")
            ent["sa"] = {"shift": sh, "scale": sc, "gate": g, "wq": w(sa.q_proj.weight), "wk": w(sa.k_proj.weight),
                         "wv": w(sa.v_proj.weight), "wo": w(sa.output_proj.weight), "qn": w(sa.q_norm.weight),
                         "kn": w(sa.k_norm.weight)}
            sh, sc, g = mods("cross_attn")
            ent["ca"] = {"shift": sh, "scale": sc, "gate": g, "wq": w(ca.q_proj.weight), "wo": w(ca.output_proj.weight),
                         "qn": w(ca.q_norm.weight), "kn": w(ca.k_norm.weight),
                         "k": kc.reshape(B, kc.shape[1], -1).clone(), "v": vc.reshape(B, vc.shape[1], -1).clone()}
            sh, sc, g = mods("mlp")
            ent["ff"] = {"shift": sh, "scale": sc, "gate": g, "w1": w(mlp.layer1.weight), "w2": w(mlp.layer2.weight)}
            ent["nx"] = None
            if i + 1 < nblk:
                nb = model.blocks[i + 1].self_attn
                sh, sc, _ = (t[:, 0].clone() for t in nb.modulation(emb, lora))
                ent["nx"] = {"shift": sh, "scale": sc, "wq": w(nb.q_proj.weight), "wk": w(nb.k_proj.weight),
                             "wv": w(nb.v_proj.weight), "qn": w(nb.q_norm.weight), "kn": w(nb.k_norm.weight)}
            log(f"block {i}: {json.dumps(chk)} next={'yes' if ent['nx'] is not None else 'no'}")
            out["blocks"][i] = ent
    os.makedirs(OUT, exist_ok=True)
    torch.save(out, DATA)
    log("saved", DATA)


def _o_sa(case):
    """셀프 어텐션 출력(커널 입력): bf16 입력으로 FP32 앞단과 SDPA를 계산하고 bf16로 반올림한다."""
    sa = case["sa_full"]
    f = lambda t: t.float()  # noqa: E731
    with torch.inference_mode():
        q, k, v = front(f(case["x"]), f(sa["shift"]), f(sa["scale"]), f(sa["wq"]), f(sa["wk"]), f(sa["wv"]),
                        f(sa["qn"]), f(sa["kn"]), case["rope"], case["dh"], torch.float32)
        return sdpa(q, k, v, case["dh"]).to(torch.bfloat16)


def _score_max(case, kn):
    from nkidnn.kernels.attention import qk_norm_score_bound
    from nkidnn.models.kernelized import block_score_max
    bound = qk_norm_score_bound(case["ca"]["qn"].float().tolist(), kn.float().tolist(), case["dh"])
    case["score_max"] = block_score_max([bound])[0]
    case["bound"] = bound


def real_case(data, bi, tokens, batch, ctx, last):
    src = data["blocks"][bi]
    ts = tokens // batch
    assert batch <= src["x"].shape[0] and ts <= src["x"].shape[1]
    b16 = lambda t: t.to(torch.bfloat16)  # noqa: E731
    N = src["ca"]["k"].shape[1] if ctx is None else ctx
    sa, ca, ff = src["sa"], src["ca"], src["ff"]
    case = {"name": f"block{bi}", "x": b16(src["x"][:batch, :ts]), "dh": 128,
            "rope": data["rope"][:, :ts].contiguous(),
            "sa_full": {k_: (b16(v_[:batch]) if k_ in ("shift", "scale", "gate") else v_) for k_, v_ in sa.items()},
            "ca": {"shift": b16(ca["shift"][:batch]), "scale": b16(ca["scale"][:batch]), "gate": b16(ca["gate"][:batch]),
                   "wq": ca["wq"], "wo": ca["wo"], "qn": ca["qn"],
                   "k": b16(ca["k"][:batch, :N]), "v": b16(ca["v"][:batch, :N])},
            "ff": {"shift": b16(ff["shift"][:batch]), "scale": b16(ff["scale"][:batch]),
                   "gate": b16(ff["gate"][:batch]), "w1": ff["w1"], "w2": ff["w2"]},
            "nx": None}
    case["sa"] = {"gate": case["sa_full"]["gate"], "wo": sa["wo"]}
    if src["nx"] is not None and not last:
        nx = src["nx"]
        case["nx"] = {"shift": b16(nx["shift"][:batch]), "scale": b16(nx["scale"][:batch]), "wq": nx["wq"],
                      "wk": nx["wk"], "wv": nx["wv"], "qn": nx["qn"], "kn": nx["kn"]}
    case["o_sa"] = _o_sa(case)
    _score_max(case, ca["kn"])
    return case


def synthetic_case(spec, tokens, batch, last, seed=0):
    D, Fd, Hd, dh, N = (int(s) for s in spec.split(","))
    gen = torch.Generator().manual_seed(seed)
    ts = tokens // batch
    H = Fd // dh
    rn = lambda *s: torch.randn(*s, generator=gen)  # noqa: E731
    b16 = lambda t: t.to(torch.bfloat16)  # noqa: E731
    x = rn(batch, ts, D) * 300 + rn(batch, ts, 1) * 100
    x[:, :, :8] *= 30
    kn = 1.0 + 0.5 * torch.rand(dh, generator=gen)
    k = F.rms_norm(rn(batch, N, H, dh), (dh,), kn, eps=1e-6)
    k[:, N - N // 4:] = 0.0                                   # 0으로 채운 패딩 토큰처럼
    v = rn(batch, N, H, dh)
    v[:, N - N // 4:] = 0.0
    half = dh // 2
    pos = torch.arange(ts, dtype=torch.float32)[:, None]
    freq = 1.0 / (100.0 ** (torch.arange(half, dtype=torch.float32) / half))
    ang = pos * freq
    rope = torch.stack([ang.cos(), ang.sin()])                 # [2, L, dh/2]
    case = {"name": f"syn_D{D}_F{Fd}_H{Hd}_dh{dh}_N{N}", "x": b16(x), "dh": dh, "rope": rope,
            "o_sa": b16(rn(batch, ts, Fd)),
            "sa": {"gate": b16(rn(batch, D) * 20), "wo": b16(rn(D, Fd) / math.sqrt(Fd))},
            "ca": {"shift": b16(rn(batch, D) * 5), "scale": b16(rn(batch, D) * 5), "gate": b16(rn(batch, D) * 20),
                   "wq": b16(rn(Fd, D) / math.sqrt(D)), "wo": b16(rn(D, Fd) / math.sqrt(Fd)),
                   "qn": b16(1.0 + 0.5 * torch.rand(dh, generator=gen)),
                   "k": b16(k.reshape(batch, N, Fd)), "v": b16(v.reshape(batch, N, Fd))},
            "ff": {"shift": b16(rn(batch, D) * 2), "scale": b16(rn(batch, D) * 2), "gate": b16(rn(batch, D) * 10),
                   "w1": b16(rn(Hd, D) / math.sqrt(D)), "w2": b16(rn(D, Hd) / math.sqrt(Hd))},
            "nx": None}
    if not last:
        case["nx"] = {"shift": b16(rn(batch, D) * 2), "scale": b16(rn(batch, D) * 2),
                      "wq": b16(rn(Fd, D) / math.sqrt(D)), "wk": b16(rn(Fd, D) / math.sqrt(D)),
                      "wv": b16(rn(Fd, D) / math.sqrt(D)),
                      "qn": b16(1.0 + 0.5 * torch.rand(dh, generator=gen)),
                      "kn": b16(1.0 + 0.5 * torch.rand(dh, generator=gen))}
    _score_max(case, kn)
    return case


def refs(case):
    with torch.inference_mode():
        r32 = chain(case, torch.float32)
        r16 = chain(case, torch.bfloat16)
    return r32, r16


def kernel_inputs(case, wrong=None):
    from nkidnn.kernels.attn_proj import (attn_rope_table_fm, attn_tile_qk_weight, attn_tile_v_weight_tm,
                                          attn_tile_weight)
    from nkidnn.kernels.cross_half import cross_score_bias, cross_tile_weight
    from nkidnn.kernels.ffn import ffn_tile_weight
    x, dh = case["x"], case["dh"]
    B, ts, D = x.shape
    sa, ca, ff, nx = case["sa"], case["ca"], case["ff"], case["nx"]
    N, Fd = ca["k"].shape[1], ca["k"].shape[2]
    cache = case.setdefault("_tiled", {})
    if "sa_wo" not in cache:
        cache["sa_wo"] = attn_tile_weight(to_np_bf16(sa["wo"]))
        cache["ca_wq"] = cross_tile_weight(to_np_bf16(ca["wq"]))
        cache["ca_wo"] = attn_tile_weight(to_np_bf16(ca["wo"]))
        cache["ff_w1"] = ffn_tile_weight(to_np_bf16(ff["w1"]))
        cache["ff_w2"] = ffn_tile_weight(to_np_bf16(ff["w2"]))
        if nx is not None:
            cache["nx_wq"] = attn_tile_qk_weight(to_np_bf16(nx["wq"]), dh)
            cache["nx_wk"] = attn_tile_qk_weight(to_np_bf16(nx["wk"]), dh)
            cache["nx_wv"] = attn_tile_v_weight_tm(to_np_bf16(nx["wv"]))
    f = lambda t: t.float().numpy()  # noqa: E731
    one = lambda t: torch.ones_like(t.float()).numpy()  # noqa: E731
    inp = {"x_T": to_np_bf16(x.permute(2, 0, 1).reshape(D, B * ts)),
           "o_sa": to_np_bf16(case["o_sa"].permute(0, 2, 1).reshape(B * Fd, ts)),
           "sa_gate": one(sa["gate"]) if wrong == "sa_gate_omitted" else f(sa["gate"]),
           "sa_wo": cache["sa_wo"],
           "ca_s1p": (1.0 + ca["scale"].float()).numpy(), "ca_shift": f(ca["shift"]), "ca_gate": f(ca["gate"]),
           "ca_wq": cache["ca_wq"], "ca_qn": one(ca["qn"]) if wrong == "ca_qnorm_omitted" else f(ca["qn"]),
           "ca_wo": cache["ca_wo"],
           "k_T": to_np_bf16(ca["k"].permute(0, 2, 1).reshape(B * Fd, N)),
           "v": to_np_bf16(ca["v"].permute(1, 0, 2).reshape(N, B * Fd)),
           "ca_bias": cross_score_bias(case["score_max"]),
           "ff_s1p": (1.0 + ff["scale"].float()).numpy(), "ff_shift": f(ff["shift"]),
           "ff_gate": one(ff["gate"]) if wrong == "ff_gate_omitted" else f(ff["gate"]),
           "ff_w1": cache["ff_w1"], "ff_w2": cache["ff_w2"]}
    if nx is not None:
        inp.update({"nx_s1p": (1.0 + nx["scale"].float()).numpy(), "nx_shift": f(nx["shift"]),
                    "nx_wq": cache["nx_wq"], "nx_wk": cache["nx_wk"], "nx_wv": cache["nx_wv"],
                    "nx_qn": one(nx["qn"]) if wrong == "nx_qnorm_omitted" else f(nx["qn"]),
                    "nx_kn": f(nx["kn"]), "rope_T": attn_rope_table_fm(case["rope"].numpy())})
    return inp


ARGS = ("x_T", "o_sa", "sa_gate", "sa_wo", "ca_s1p", "ca_shift", "ca_gate", "ca_wq", "ca_qn", "ca_wo", "k_T", "v",
        "ca_bias", "ff_s1p", "ff_shift", "ff_gate", "ff_w1", "ff_w2")
NX_ARGS = ("nx_s1p", "nx_shift", "nx_wq", "nx_wk", "nx_wv", "nx_qn", "nx_kn", "rope_T")


def kargs_of(inp):
    names = ARGS + (NX_ARGS if "nx_wq" in inp else ())
    return [(k, inp[k]) for k in names]


# --------------------------------------------------------------------------- 판정


def judge(case, r32, r16, outs, attn=True):
    """outs: {"x3": [D, T] np, (q, k: [B*F, L], v: [L, B*F])}. 반환: 지표와 통과 여부."""
    B = case["x"].shape[0]
    x = fm(case["x"].float())
    res = {}
    o = np.asarray(outs["x3"], np.float32)
    x32, x16 = fm(r32["x3"]), fm(r16["x3"].float())
    res["x3"] = (rel_l2(o, x32), rel_l2(x16, x32))
    res["upd"] = (rel_l2(o - x, x32 - x), rel_l2(x16 - x, x32 - x))
    finite = bool(np.isfinite(o).all())
    if "q" in outs:
        qk = {"q": from_sample_fm(outs["q"], B), "k": from_sample_fm(outs["k"], B), "v": from_sample_tm(outs["v"], B)}
        for nm in ("q", "k", "v"):
            res[nm] = (rel_l2(qk[nm], r32[nm]), rel_l2(r16[nm].float(), r32[nm]))
            finite = finite and bool(torch.isfinite(qk[nm]).all())
        if attn:
            dh = case["dh"]
            with torch.inference_mode():
                a32 = sdpa(r32["q"], r32["k"], r32["v"], dh)
                ak = sdpa(qk["q"], qk["k"], qk["v"], dh)
                a16 = sdpa(r16["q"].float(), r16["k"].float(), r16["v"].float(), dh)
            res["attn"] = (rel_l2(ak, a32), rel_l2(a16, a32))
    ok = finite
    for key, (e, eb) in list(res.items()):
        ratio = e / eb if eb > 0 else float("inf")
        res[key] = {"kernel": e, "bf16": eb, "ratio": ratio}
        ok = ok and ratio <= TOL_RATIO
    res["finite"] = finite
    res["pass"] = bool(ok)
    return res


def fmt(r):
    s = " | ".join(f"{k} {v['kernel']:.2e}/{v['bf16']:.2e} x{v['ratio']:.2f}" for k, v in r.items()
                   if isinstance(v, dict) and "kernel" in v)
    return s + (" PASS" if r["pass"] else " FAIL")


# 네 커널 경로와의 차이 허용치(같은 입력, 같은 bf16 저장 지점이라 차이는 누산 순서와 bf16 끝자리뿐이어야 한다):
# PyTorch BF16 대 FP32 오차의 이 비율 이하. 잘못된 상수를 넣은 대조 커널은 이 검사에서도 걸러져야 한다.
FOUR_TOL = {"x3": 0.1, "q": 0.5, "k": 0.5, "v": 0.5}


def compare(a, b, res=None):
    """두 커널 경로 출력의 상대 L2와 최대 절대 차이. res(judge 결과)를 주면 허용치 판정도 붙인다."""
    out = {}
    ok = True
    for k in a:
        x, y = np.asarray(a[k], np.float32), np.asarray(b[k], np.float32)
        out[k] = {"rel_l2": rel_l2(x, y), "max_abs": float(np.abs(x - y).max())}
        if res is not None and k in res:
            lim = FOUR_TOL[k] * res[k]["bf16"]
            out[k]["limit"] = lim
            ok = ok and out[k]["rel_l2"] <= lim
    out["pass"] = bool(ok)
    return out


# --------------------------------------------------------------------------- 네 커널 경로


def four_kernel(run, case, inp, tag):
    from nkidnn.kernels.attn_proj import attn_back_fm, attn_front_fm
    from nkidnn.kernels.cross_half import cross_half_fm
    from nkidnn.kernels.ffn import ffn_half_fm
    dh = case["dh"]
    (x1,) = run(f"four_back{tag}", attn_back_fm, [("x_T", inp["x_T"]), ("o_T", inp["o_sa"]),
                                                  ("gate", inp["sa_gate"]), ("wo_t", inp["sa_wo"])], {})
    (x2,) = run(f"four_cross{tag}", cross_half_fm,
                [("x_T", x1), ("scale1p", inp["ca_s1p"]), ("shift", inp["ca_shift"]), ("gate", inp["ca_gate"]),
                 ("wq_t", inp["ca_wq"]), ("q_norm_w", inp["ca_qn"]), ("wo_t", inp["ca_wo"]), ("k_T", inp["k_T"]),
                 ("v", inp["v"]), ("score_bias", inp["ca_bias"])], {"head_dim": dh})
    (x3,) = run(f"four_ffn{tag}", ffn_half_fm,
                [("x_T", x2), ("scale1p", inp["ff_s1p"]), ("shift", inp["ff_shift"]), ("gate", inp["ff_gate"]),
                 ("w1_t", inp["ff_w1"]), ("w2_t", inp["ff_w2"])], {})
    outs = {"x3": x3}
    if "nx_wq" in inp:
        q, k, v = run(f"four_front{tag}", attn_front_fm,
                      [("x_T", x3), ("scale1p", inp["nx_s1p"]), ("shift", inp["nx_shift"]), ("wq_t", inp["nx_wq"]),
                       ("wk_t", inp["nx_wk"]), ("wv_t", inp["nx_wv"]), ("q_norm_w", inp["nx_qn"]),
                       ("k_norm_w", inp["nx_kn"]), ("rope_T", inp["rope_T"])], {"head_dim": dh})
        outs.update(q=q, k=k, v=v)
    fin = {nm: bool(np.isfinite(np.asarray(a, np.float32)).all()) for nm, a in (("x1", x1), ("x2", x2), *outs.items())}
    if not all(fin.values()):
        log(f"    four-kernel path non-finite: {fin}")
    return outs


# --------------------------------------------------------------------------- 실행 경로


class Runner:
    """sim: 시뮬레이터. device: 변형마다 첫 호출만 nki.execute로 컴파일하고 이후는 NEFF를 nrtpy로 돌린다.
    (19_cross_half_check.py의 Runner와 같다.)"""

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
            # NEFF 출력에는 커널 안 HBM 임시 버퍼도 있을 수 있다. nki.execute 결과와 가장 가까운 것을 고른다(같으면 0).
            names = list(res.keys())
            order = []
            for i, (dt, shp) in enumerate(zip(dtypes, shapes)):
                best = None
                for j, a in enumerate(raw):
                    if j in order or a.nbytes != int(np.prod(shp)) * np.dtype(dt).itemsize:
                        continue
                    vv = a.view(np.uint8).view(dt).reshape(shp).astype(np.float32)
                    d = float(np.nanmax(np.abs(vv - np.asarray(ref_outs[i], np.float32)))) if ref_outs is not None else 0.0
                    if not np.isfinite(d):
                        d = float("inf")
                    if best is None or d < best[0]:
                        best = (d, j)
                if best is None:
                    raise SystemExit(f"cannot match NEFF output for kernel output {i}: {names}")
                if best[0] != 0.0:
                    log(f"    NOTE {variant}: output {i} differs between nki.execute and nrtpy run "
                        f"(max abs {best[0]:.4g}, NEFF output {names[best[1]]})")
                order.append(best[1])
            self.neffs[variant] = (model, dtypes, shapes, order)
        return tuple(raw[order[i]].view(np.uint8).view(dtypes[i]).reshape(shapes[i]) for i in range(len(dtypes)))


def parse_set(items, kw):
    for item in items:
        # key=value (정수, 실수, true/false/none, a:b 정수 튜플, a/b 문자열 튜플, 그 밖은 문자열)
        key, val = item.split("=", 1)
        low = val.lower()
        if low in ("true", "false", "none"):
            kw[key] = {"true": True, "false": False, "none": None}[low]
        elif ":" in val:
            kw[key] = tuple(int(x) for x in val.split(":"))
        elif "/" in val:
            kw[key] = tuple(None if x == "none" else x for x in val.split("/"))
        elif "," in val:
            kw[key] = tuple(float(x) for x in val.split(","))
        else:
            try:
                kw[key] = int(val)
            except ValueError:
                try:
                    kw[key] = float(val)
                except ValueError:
                    kw[key] = val
    return kw


def outs_dict(o, has_nx):
    if has_nx:
        return {"x3": o[0], "q": o[1], "k": o[2], "v": o[3]}
    return {"x3": o[0]}


def stage_check(args):
    import nki.language as nl
    from nkidnn.kernels.block_tail import block_tail_fm
    kw = parse_set(args.set, json.loads(args.kw))
    shape_tag = f"T{args.tokens}_B{args.batch}" + (f"_N{args.ctx}" if args.ctx else "") + \
        (f"_syn{args.synthetic.replace(',', '-')}" if args.synthetic else "") + ("_last" if args.last else "")
    results = {"mode": args.mode, "tokens": args.tokens, "batch": args.batch, "ctx": args.ctx,
               "synthetic": args.synthetic, "last": args.last, "kw": {k: str(v) for k, v in kw.items()},
               "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG"), "compiled": {}, "cases": {}}
    art_root = os.path.join(OUT, f"art_{shape_tag}{args.tag}")
    run = Runner(args.mode, art_root, results["compiled"])
    if args.synthetic:
        cases = [synthetic_case(args.synthetic, args.tokens, args.batch, args.last, seed=s) for s in range(args.seeds)]
    else:
        data = torch.load(DATA, mmap=True)
        log("inputs:", data["source"])
        cases = [real_case(data, int(b), args.tokens, args.batch, args.ctx, args.last) for b in args.blocks.split(",")]
    for ci, case in enumerate(cases):
        t0 = time.time()
        r32, r16 = refs(case)
        inp = kernel_inputs(case)
        has_nx = case["nx"] is not None
        variant = "fused" if has_nx else "fused_last"
        o = run(variant, block_tail_fm, kargs_of(inp), dict(kw, head_dim=case["dh"]))
        outs = outs_dict(o, has_nx)
        res = judge(case, r32, r16, outs, attn=not args.no_attn)
        key = case["name"]
        log(f"[{key:28s} {shape_tag}] FUSED {fmt(res)}")
        if args.f32 and not has_nx:
            (of,) = run("fused_last_f32", block_tail_fm, kargs_of(inp), dict(kw, head_dim=case["dh"],
                                                                             out_dtype=nl.float32))
            rf = judge(case, r32, r16, {"x3": of}, attn=False)
            res["f32_out"] = rf
            log(f"    fp32 out: {fmt(rf)}")
        if args.four:
            o4 = four_kernel(run, case, inp, "" if has_nx else "_last")
            r4 = judge(case, r32, r16, o4, attn=not args.no_attn)
            res["four"] = r4
            res["fused_vs_four"] = compare(outs, o4, res)
            res["pass"] = res["pass"] and res["fused_vs_four"]["pass"]
            log(f"[{key:28s} {shape_tag}] FOUR  {fmt(r4)}")
            log("    fused vs four: " + ", ".join(f"{k} {v['rel_l2']:.2e} (max {v['max_abs']:.3g}, lim {v.get('limit', 0):.1e})"
                                                 for k, v in res["fused_vs_four"].items() if k != "pass")
                + (" OK" if res["fused_vs_four"]["pass"] else " FAIL"))
            if args.dump:
                np.savez(os.path.join(OUT, f"dump_{shape_tag}{args.tag}_{key}.npz"),
                         **{f"fused_{k}": np.asarray(v, np.float32) for k, v in outs.items()},
                         **{f"four_{k}": np.asarray(v, np.float32) for k, v in o4.items()})
        if args.wrong and ci == 0:
            bad = {}
            ws = [("softmax_scale_x1.1", {"softmax_scale": 1.1 / math.sqrt(case["dh"])}),
                  ("sa_gate_omitted", {}), ("ff_gate_omitted", {}), ("ca_qnorm_omitted", {})]
            if has_nx:
                ws.append(("nx_qnorm_omitted", {}))
            for w, wkw in ws:
                wi = kernel_inputs(case, wrong=w)
                ow = run(f"wrong_{w}" if wkw else variant, block_tail_fm, kargs_of(wi),
                         dict(kw, head_dim=case["dh"], **wkw))
                rw = judge(case, r32, r16, outs_dict(ow, has_nx), attn=False)
                if args.four:
                    rw["vs_four"] = compare(outs_dict(ow, has_nx), o4, rw)
                    rw["pass"] = rw["pass"] and rw["vs_four"]["pass"]
                bad[w] = rw
                extra = ""
                if "vs_four" in rw:
                    extra = " | vs four " + ", ".join(f"{k} {v['rel_l2'] / max(v['limit'], 1e-30):.1f}x lim"
                                                      for k, v in rw["vs_four"].items() if k != "pass")
                log(f"    wrong {w:20s}: {fmt(rw)}{extra}")
            res["wrong_variants"] = bad
        res["s"] = round(time.time() - t0, 1)
        results["cases"][key] = res
    results["all_pass"] = all(c["pass"] for c in results["cases"].values())
    if args.wrong:
        results["wrong_all_fail"] = all(not w["pass"] for c in results["cases"].values()
                                        for w in c.get("wrong_variants", {}).values())
    if args.four:
        results["four_all_pass"] = all(c["four"]["pass"] for c in results["cases"].values())
    path = os.path.join(OUT, f"check_{args.mode}_{shape_tag}_lnc{results['lnc']}{args.tag}.json")
    os.makedirs(OUT, exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=1)
    log(json.dumps({k: v for k, v in results.items() if k not in ("cases", "compiled")}))
    log("saved", path)
    sys.exit(0 if results["all_pass"] and (not args.wrong or results["wrong_all_fail"]) else 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["prep", "sim", "device"], required=True)
    p.add_argument("--tokens", type=int, default=8192)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--blocks", default=",".join(str(b) for b in BLOCKS))
    p.add_argument("--ctx", type=int, default=None, help="실제 입력의 context 길이를 앞에서 이만큼만 쓴다")
    p.add_argument("--synthetic", default=None, help="D,F,H,head_dim,N 합성 입력")
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--last", action="store_true", help="마지막 블록 판(다음 블록 앞단 없음)")
    p.add_argument("--kw", default="{}", help="block_tail_fm 추가 인자 JSON")
    p.add_argument("--set", action="append", default=[], help="block_tail_fm 추가 인자 key=value (여러 번)")
    p.add_argument("--f32", action="store_true", help="마지막 블록 판에서 fp32 출력 변형도 본다")
    p.add_argument("--four", action="store_true", help="네 커널 경로와도 비교한다")
    p.add_argument("--wrong", action="store_true")
    p.add_argument("--no-attn", action="store_true", help="q/k/v로 SDPA 출력 오차를 재지 않는다(느린 CPU 계산)")
    p.add_argument("--dump", action="store_true", help="융합/네 커널 출력을 npz로 남긴다(--four와 같이)")
    p.add_argument("--tag", default="")
    args = p.parse_args()
    torch.set_num_threads(min(8, os.cpu_count()))
    if args.mode == "prep":
        stage_prep(args)
    else:
        stage_check(args)


if __name__ == "__main__":
    main()
