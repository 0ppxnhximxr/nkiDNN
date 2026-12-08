"""front 드라이버: `attn_front_fm`(nkidnn/kernels/attn_proj.py). h = LN(x)(1+scale) + shift에서 q, k, v.

기술자: `front:D=,F=,dh=128,L=,B=,proj=qkv|q|v,norm=layer|rms,res=bf16|fp32,inp=bal|big|tiny`
- norm=rms: MOSS용(커널 인자 x_norm="rms", K1-T3). 기준·모사는 RMSNorm으로 계산한다(가중치는 1+scale에 접는다).
- res=fp32: 잔차 입력이 fp32(출력 q, k, v는 bf16 그대로).
- inp: 잔차 분포(_common.residual). 기본은 res=fp32면 big, 아니면 bal. tiny면 Wq, Wk도 2^-10배(q, k의 제곱 평균이
  norm_eps 근처).
- proj=qkv: 셀프 어텐션 앞단. q, k = RoPE(RMSNorm_head(h W^T)), v = h Wv^T. q, k는 [B*F, L](sample), v는
  토큰 우선 [L, B*F]. 실행기의 셀프 앞단과 같은 호출.
- proj=q: 크로스 어텐션 q만(RMSNorm, RoPE 없음). [B*F, L].
- proj=v: 마지막 층(LayerNorm·변조·선형층). v만, layout="global", v_layout="feature" -> [F, B*L].
입력: 잔차, 변조 scale·shift, Wq·Wk·Wv [F, D], q/k 정규화 가중치 [dh] ~ 1 + 0.2 N(bf16 값), RoPE 표: 각도
    U(-pi, pi), 앞 min(L, 77)토큰은 회전 없음(텍스트 토큰처럼 cos 1, sin 0).
기준(fp64): 위 식. RoPE는 split-half.
모사(SelfAttentionHalf / CrossAttentionHalf 앞부분을 BF16으로): he = normalize(x), t = r16(he W^T),
    t = r16(t * rstd * w)(F.rms_norm), q/k = r16(rope_fp32(t)), v = r16(he Wv^T).
틀린 변형: rope(sin x 인자, 기본 -1 = 회전 방향 반대. proj=qkv), qnorm(q 정규화 가중치 x 인자, 기본 1.25.
    proj=qkv|q), scale(1+scale x 인자, 기본 1.25. 모든 proj), noq(q 가중치를 빼고 부른다. 커널은 k, v 둘만 내고
    판정은 출력 개수가 모자라 거른다. proj=qkv), eps(LayerNorm eps x 인자, 기본 10. 모든 proj), normeps(q·k RMSNorm
    eps x 인자, 기본 10. proj=qkv|q. 둘 다 inp=tiny에서만 수치로 보인다), xround(res=fp32에서 잔차 입력을 bf16 값으로
    반올림. 토큰별 공통 이동이 큰 inp=shift에서 수치로 걸린다: D 256 시뮬레이터 비율 qkv 20.2, q 17.2, v 20.2. inp=big은
    공통 이동이 50뿐이라 0.75~0.99로 통과한다).
"""

import math
import sys

import numpy as np

from nkidnn.bench.drivers._common import (TINY, Call, Wrong, inp_key, kernel_residual, kw_opts, mods, positive,
                                          residual, s1p, standard_run, to_fm, weight, xround_wrong)
from nkidnn.bench.judge import Item, outputs_items
from nkidnn.bench.problem import Key
from nkidnn.bench.refs import (bf, bf_vals, linear_emul, modulate, modulate_emul, rms_norm, rms_norm_emul, rope_emul,
                               rope_split_half)

EPS = 1e-6
NORM_EPS = 1e-6
N_UNROTATED = 77
KEYS = (
    Key("D", int), Key("F", int, "=D"), Key("dh", int, 128), Key("L", int), Key("B", int, 1),
    Key("proj", str, "qkv", ("qkv", "q", "v")),
    Key("norm", str, "layer", ("layer", "rms")),
    Key("res", str, "bf16", ("bf16", "fp32")),
    inp_key(),
)
BOOL_OPTS = ("ln_keep_d", "ln_presum")
OPTS = (Key("tok_block", int, None), Key("first_block", int, None), Key("w_ring", int, None),
        Key("ln_keep_d", bool, None), Key("ln_presum", bool, None), Key("x_dma_split", int, None),
        Key("qk_defer", int, None), Key("qk_store", str, None), Key("rsqrt_engine", str, None))
WRONGS = {"rope": Wrong(-1.0, float, "RoPE 표의 sin x 인자(-1이면 회전 방향 반대)"),
          "qnorm": Wrong(1.25, float, "q 정규화 가중치 x 인자"),
          "scale": Wrong(1.25, float, "커널에 넘기는 1+scale x 인자"),
          "noq": Wrong(0, int, "q 가중치를 빼고 부른다(출력이 k, v 둘. 출력 개수 판정의 음성 대조)"),
          "eps": Wrong(10.0, float, "커널의 LayerNorm eps x 인자(inp=tiny에서만 수치로 보인다)"),
          "normeps": Wrong(10.0, float, "커널의 q·k RMSNorm eps x 인자(inp=tiny에서만 수치로 보인다)"),
          "xround": Wrong(0, int, "res=fp32에서 잔차 입력을 bf16 값으로 반올림(inp=shift에서 수치로 걸린다)")}


def validate(p):
    positive(p, "D", "F", "dh", "L", "B")


def make_inputs(p, rng):
    x = residual(rng, p.B, p.L, p.D, p.inp, p.res)
    scale, shift, _ = mods(rng, p.B, p.D)
    wq, wk, wv = (weight(rng, p.F, p.D) for _ in range(3))
    if p.inp == "tiny":
        wq, wk = wq * TINY, wk * TINY
    qn = bf_vals(1.0 + 0.2 * rng.standard_normal(p.dh))
    kn = bf_vals(1.0 + 0.2 * rng.standard_normal(p.dh))
    ang = rng.uniform(-math.pi, math.pi, size=(p.L, p.dh // 2))
    ang[:min(p.L, N_UNROTATED)] = 0.0
    cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    return {"x": x, "scale": scale, "shift": shift, "wq": wq, "wk": wk, "wv": wv, "qn": qn, "kn": kn,
            "cos": cos, "sin": sin}


def _heads(t, p):
    """[B, L, F] -> [B, H, L, dh]."""
    B, L, F = t.shape
    return t.reshape(B, L, F // p.dh, p.dh).transpose(0, 2, 1, 3)


def _qk_out(t, p):
    """[B, H, L, dh] -> [B*F, L]."""
    B, H, L, dh = t.shape
    return np.ascontiguousarray(t.transpose(0, 1, 3, 2).reshape(B * H * dh, L))


def _v_out(v, p):
    if p.proj == "v":
        return to_fm(v)                                        # [F, B*L]
    B, L, F = v.shape
    return np.ascontiguousarray(v.transpose(1, 0, 2).reshape(L, B * F))     # [L, B*F]


def _names(p):
    return {"qkv": ("q", "k", "v"), "q": ("q",), "v": ("v",)}[p.proj]


def ref_fp64(p, x):
    h = modulate(x["x"], 1.0 + x["scale"].astype(np.float64), x["shift"], EPS, p.norm)
    r = {}
    for nm in _names(p):
        if nm == "v":
            r["v"] = _v_out(h @ x["wv"].T, p)
            continue
        t = rms_norm(_heads(h @ x["w" + nm].T, p), x[nm + "n"].astype(np.float64), NORM_EPS)
        if p.proj == "qkv":
            t = rope_split_half(t, x["cos"].astype(np.float64), x["sin"].astype(np.float64))
        r[nm] = _qk_out(t, p)
    return r


def ref_bf16_emul(p, x):
    he = modulate_emul(x["x"], x["scale"], x["shift"], p.res, EPS, p.norm)
    r = {}
    for nm in _names(p):
        if nm == "v":
            r["v"] = _v_out(linear_emul(he, x["wv"]), p)
            continue
        t = rms_norm_emul(_heads(linear_emul(he, x["w" + nm]), p), x[nm + "n"].astype(np.float64), NORM_EPS)
        if p.proj == "qkv":
            t = rope_emul(t, x["cos"].astype(np.float64), x["sin"].astype(np.float64))
        r[nm] = _qk_out(t, p)
    return r


def torch_bf16(p, x):
    """SelfAttentionHalf / CrossAttentionHalf 앞부분을 BF16으로(인스턴스 CPU)."""
    from nkidnn.bench import torchref as tr
    F = tr.torch().nn.functional
    xt = tr.residual(x["x"], p.res)
    h = tr.normalize(xt, x["scale"], x["shift"], EPS, p.norm)
    H = p.F // p.dh
    r = {}
    for nm in _names(p):
        if nm == "v":
            r["v"] = _v_out(tr.np64(F.linear(h, tr.t16(x["wv"]))), p)
            continue
        t = F.linear(h, tr.t16(x["w" + nm])).view(p.B, p.L, H, p.dh)
        t = F.rms_norm(t, (p.dh,), tr.t16(x[nm + "n"]), eps=NORM_EPS)
        if p.proj == "qkv":
            t = tr.rope_split_half(t, x["cos"], x["sin"])
        r[nm] = _qk_out(tr.np64(t).transpose(0, 2, 1, 3), p)          # [B, L, H, dh] -> [B, H, L, dh]
    return r


def gflop(p):
    n = {"qkv": 3, "q": 1, "v": 1}[p.proj]
    return 2.0 * n * p.B * p.L * p.D * p.F / 1e9


def kernel_call(p, x):
    from nkidnn.kernels.attn_proj import (attn_front_fm, attn_rope_table_fm, attn_tile_qk_weight,
                                          attn_tile_v_weight_tm, attn_tile_weight)
    args = {"x_T": kernel_residual(x["x"], p.res), "scale1p": s1p(x["scale"]), "shift": x["shift"]}
    kw = {"head_dim": p.dh, "eps": EPS, "norm_eps": NORM_EPS}
    if p.proj == "qkv":
        kw.update(wq_t=attn_tile_qk_weight(bf(x["wq"]), p.dh), wk_t=attn_tile_qk_weight(bf(x["wk"]), p.dh),
                  wv_t=attn_tile_v_weight_tm(bf(x["wv"])), q_norm_w=x["qn"], k_norm_w=x["kn"],
                  rope_T=attn_rope_table_fm(np.stack([x["cos"], x["sin"]])))
    elif p.proj == "q":
        kw.update(wq_t=attn_tile_qk_weight(bf(x["wq"]), p.dh), q_norm_w=x["qn"])
    else:
        kw.update(wv_t=attn_tile_weight(bf(x["wv"])), layout="global", v_layout="feature")
    if p.norm != "layer":
        kw["x_norm"] = p.norm                   # RMSNorm(K1-T3, nkidnn/kernels/norm.py)
    kw.update(kw_opts(p, BOOL_OPTS))
    return Call(attn_front_fm, args, kw)


def wrongs(p):
    def rope(call, x, f):
        from nkidnn.kernels.attn_proj import attn_rope_table_fm
        call.kw["rope_T"] = attn_rope_table_fm(np.stack([x["cos"], (x["sin"] * f).astype(np.float32)]))
        return call

    def qnorm(call, x, f):
        call.kw["q_norm_w"] = (x["qn"].astype(np.float64) * f).astype(np.float32)
        return call

    def scale(call, x, f):
        call.args["scale1p"] = (call.args["scale1p"].astype(np.float64) * f).astype(np.float32)
        return call

    def noq(call, x, _):
        call.kw.pop("wq_t", None)
        call.kw.pop("q_norm_w", None)
        return call

    def eps(call, x, f):
        call.kw["eps"] = EPS * f
        return call

    def normeps(call, x, f):
        call.kw["norm_eps"] = NORM_EPS * f
        return call
    w = {"scale": scale, "eps": eps}
    if p.proj in ("qkv", "q"):
        w["qnorm"] = qnorm
        w["normeps"] = normeps
    if p.proj == "qkv":
        w["rope"] = rope
        w["noq"] = noq
    if p.res == "fp32":
        w["xround"] = xround_wrong
    return w


def run(p, x, mode, art_dir=None):
    return standard_run(sys.modules[__name__], p, x, mode, art_dir)


def items(p, x, outs, ref, emu):
    def make(nm, o):
        axis = 0 if (nm == "v" and p.proj == "qkv") else 1
        return Item(nm, o, ref[nm], emu[nm], axis=axis, expect_dtype="bfloat16")
    return outputs_items(list(_names(p)), outs, make)
