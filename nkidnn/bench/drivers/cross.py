"""cross 드라이버: `cross_half_fm`(nkidnn/kernels/cross_half.py). 크로스 어텐션 절반 융합.

out = x + gate * W_o SDPA(RMSNorm_head(W_q h), K, V), h = LN(x)(1+scale) + shift.
기술자: `cross:D=,F=,dh=128,N=,L=,B=,pad=0|1,res=bf16|fp32,out=bf16|fp32,inp=bal|big|tiny`
- N: context(키) 길이. pad=1이면 context 뒤 절반의 K, V를 0으로 둔다(Anima처럼 0으로 채운 토큰. 커널은 빼지 않는다).
- inp: 잔차 분포(_common.residual). 기본은 res=fp32면 big, 아니면 bal. tiny면 W_q도 2^-10배(q의 제곱 평균이 norm_eps
  근처).
입력: 잔차, 변조 scale·shift·gate, W_q [F, D], W_o [D, F], q 정규화 가중치 [dh] ~ 1 + 0.2 N, K [B, H, N, dh]는 행 RMS
    1(모델의 k_norm 뒤와 같은 꼴), V ~ N(0, 1). bf16 값. exp 오프셋 C = scale*dh*max|w_q|*(1+2^-8)^2(점수 상한),
    커널 입력 score_bias = cross_score_bias(C).
기준(fp64): 위 식.
모사(CrossAttentionHalf를 BF16으로): he = normalize(x), q = r16(he W_q^T), q = r16(q*rstd*w)(F.rms_norm),
    o = SDPA 모사(refs.sdpa_emul), y = r16(o W_o^T), out = r16(x + gate*y)(res=fp32면 fp32). 갱신항 모사 = gate*y.
틀린 변형: gate(gate 벡터 x 인자, 기본 1.25), qnorm(q 정규화 가중치 x 인자, 기본 1.25), eps(LayerNorm eps x 인자,
    기본 10), normeps(q RMSNorm eps x 인자, 기본 10. 둘 다 inp=tiny에서만 보인다), 잔차형 공통
    (_common.RESIDUAL_WRONGS): gaterow, updtail, res=fp32면 xround, outround.
"""

import math
import sys

import numpy as np

from nkidnn.bench.drivers._common import (RESIDUAL_WRONGS, TINY, Call, Wrong, inp_key, kernel_residual, kw_opts,
                                          mods, positive, residual, residual_items, residual_wrongs, s1p,
                                          standard_run, to_fm, unit_rows, weight)
from nkidnn.bench.problem import Key
from nkidnn.bench.refs import (bf, bf_vals, gated_residual_emul, linear_emul, modulate, modulate_emul, r16,
                               rms_norm, rms_norm_emul, sdpa, sdpa_emul)

EPS = 1e-6
NORM_EPS = 1e-6
KEYS = (
    Key("D", int), Key("F", int, "=D"), Key("dh", int, 128), Key("N", int, doc="context 길이"), Key("L", int),
    Key("B", int, 1), Key("pad", int, 0, (0, 1)),
    Key("res", str, "bf16", ("bf16", "fp32")),
    Key("out", str, "bf16", ("bf16", "fp32")),
    inp_key(),
)
BOOL_OPTS = ("keep_d", "defer_last_o", "v_stage", "ln1_pe", "ln_sum_pe", "no_reorder")
OPTS = (Key("tok_block", int, None), Key("first_block", int, None), Key("w_ring", int, None),
        Key("keep_d", bool, None), Key("n_hn", int, None), Key("epi_engine", str, None),
        Key("rms_lag", int, None), Key("apply_lag", int, None), Key("epi_lag", int, None), Key("evac_lag", int, None),
        Key("xr_ahead", int, None), Key("defer_last_o", bool, None), Key("v_stage", bool, None),
        Key("ln1_pe", bool, None), Key("ln_sum_pe", bool, None), Key("no_reorder", bool, None))
WRONGS = {"gate": Wrong(1.25, float, "gate 벡터 x 인자"),
          "qnorm": Wrong(1.25, float, "q 정규화 가중치 x 인자"),
          "eps": Wrong(10.0, float, "커널의 LayerNorm eps x 인자(inp=tiny에서만 수치로 보인다)"),
          "normeps": Wrong(10.0, float, "커널의 q RMSNorm eps x 인자(inp=tiny에서만 수치로 보인다)"),
          **RESIDUAL_WRONGS}


def validate(p):
    positive(p, "D", "F", "dh", "N", "L", "B")
    if p.res == "fp32" and p.out != "fp32":
        raise ValueError("cross: res=fp32 needs out=fp32")


def scale_of(p):
    return 1.0 / math.sqrt(p.dh)


def make_inputs(p, rng):
    x = residual(rng, p.B, p.L, p.D, p.inp, p.res)
    scale, shift, gate = mods(rng, p.B, p.D)
    wq, wo = weight(rng, p.F, p.D), weight(rng, p.D, p.F)
    if p.inp == "tiny":
        wq = wq * TINY
    qn = bf_vals(1.0 + 0.2 * rng.standard_normal(p.dh))
    H = p.F // p.dh
    k = r16(unit_rows(rng, (p.B, H, p.N, p.dh), 1.0))
    v = r16(rng.standard_normal((p.B, H, p.N, p.dh)))
    if p.pad:
        k[:, :, p.N // 2:] = 0.0
        v[:, :, p.N // 2:] = 0.0
    C = scale_of(p) * p.dh * float(np.abs(qn).max()) * (1 + 2.0 ** -8) ** 2
    return {"x": x, "scale": scale, "shift": shift, "gate": gate, "wq": wq, "wo": wo, "qn": qn, "k": k, "v": v,
            "C": C}


def _bh(t, p):
    """[B, L, F] -> [B*H, L, dh]."""
    B, L, F = t.shape
    return t.reshape(B, L, F // p.dh, p.dh).transpose(0, 2, 1, 3).reshape(B * (F // p.dh), L, p.dh)


def _unbh(o, p):
    """[B*H, L, dh] -> [B, L, F]."""
    H = p.F // p.dh
    return o.reshape(p.B, H, p.L, p.dh).transpose(0, 2, 1, 3).reshape(p.B, p.L, p.F)


def _kv(x, p):
    H = p.F // p.dh
    return x["k"].reshape(p.B * H, p.N, p.dh), x["v"].reshape(p.B * H, p.N, p.dh)


def ref_fp64(p, x):
    h = modulate(x["x"], 1.0 + x["scale"].astype(np.float64), x["shift"], EPS)
    q = rms_norm(_bh(h @ x["wq"].T, p), x["qn"].astype(np.float64), NORM_EPS)
    k, v = _kv(x, p)
    y = _unbh(sdpa(q, k, v, scale_of(p)), p) @ x["wo"].T
    upd = x["gate"][:, None, :] * y
    return {"out": to_fm(x["x"] + upd), "upd": to_fm(upd)}


def ref_bf16_emul(p, x):
    he = modulate_emul(x["x"], x["scale"], x["shift"], p.res, EPS)
    q = rms_norm_emul(_bh(linear_emul(he, x["wq"]), p), x["qn"].astype(np.float64), NORM_EPS)
    k, v = _kv(x, p)
    y = linear_emul(_unbh(sdpa_emul(q, k, v, scale_of(p)), p), x["wo"])
    return {"out": to_fm(gated_residual_emul(x["x"], x["gate"], y, p.res)), "upd": to_fm(x["gate"][:, None, :] * y)}


def torch_bf16(p, x):
    """CrossAttentionHalf를 BF16으로(인스턴스 CPU). K, V는 이미 정규화한 bf16 값."""
    from nkidnn.bench import torchref as tr
    T = tr.torch()
    F = T.nn.functional
    H = p.F // p.dh
    xt = tr.residual(x["x"], p.res)
    h = tr.normalize(xt, x["scale"], x["shift"], EPS)
    q = F.rms_norm(F.linear(h, tr.t16(x["wq"])).view(p.B, p.L, H, p.dh), (p.dh,), tr.t16(x["qn"]), eps=NORM_EPS)
    o = F.scaled_dot_product_attention(q.transpose(1, 2), tr.t16(x["k"]), tr.t16(x["v"]))
    y = F.linear(o.transpose(1, 2).reshape(p.B, p.L, p.F), tr.t16(x["wo"]))
    return {"out": to_fm(tr.np64(tr.gated_residual(xt, x["gate"], y)))}


def gflop(p):
    return (2.0 * p.B * p.L * p.D * p.F * 2 + 4.0 * p.B * p.L * p.N * p.F) / 1e9


def kernel_call(p, x):
    import nki.language as nl
    from nkidnn.kernels.cross_half import cross_half_fm, cross_score_bias, cross_tile_weight
    B, F, N = p.B, p.F, p.N
    H = F // p.dh
    args = {"x_T": kernel_residual(x["x"], p.res), "scale1p": s1p(x["scale"]), "shift": x["shift"],
            "gate": x["gate"], "wq_t": cross_tile_weight(bf(x["wq"])), "q_norm_w": x["qn"],
            "wo_t": cross_tile_weight(bf(x["wo"])),
            "k_T": bf(np.ascontiguousarray(x["k"].transpose(0, 1, 3, 2).reshape(B * F, N))),
            "v": bf(np.ascontiguousarray(x["v"].transpose(2, 0, 1, 3).reshape(N, B * H * p.dh))),
            "score_bias": cross_score_bias(x["C"])}
    kw = {"head_dim": p.dh, "eps": EPS, "norm_eps": NORM_EPS}
    kw.update(kw_opts(p, BOOL_OPTS))
    if p.out == "fp32" and p.res == "bf16":
        kw["out_dtype"] = nl.float32
    return Call(cross_half_fm, args, kw)


def wrongs(p):
    def gate(call, x, f):
        call.args["gate"] = (call.args["gate"].astype(np.float64) * f).astype(np.float32)
        return call

    def qnorm(call, x, f):
        call.args["q_norm_w"] = (call.args["q_norm_w"].astype(np.float64) * f).astype(np.float32)
        return call

    def eps(call, x, f):
        call.kw["eps"] = EPS * f
        return call

    def normeps(call, x, f):
        call.kw["norm_eps"] = NORM_EPS * f
        return call
    return {"gate": gate, "qnorm": qnorm, "eps": eps, "normeps": normeps, **residual_wrongs(p)}


def run(p, x, mode, art_dir=None):
    return standard_run(sys.modules[__name__], p, x, mode, art_dir)


def items(p, x, outs, ref, emu):
    return residual_items(p, x, outs, ref, emu)
