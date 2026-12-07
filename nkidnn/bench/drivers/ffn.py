"""ffn 드라이버: `ffn_half_fm`(nkidnn/kernels/ffn.py). out = x + gate * (W2 act(W1 h + b1) + b2), h = LN(x)(1+scale) + shift.

기술자: `ffn:D=,H=,L=,B=,act=gelu|gelu_tanh|silu|relu|identity,bias=0|1,norm=layer|rms,res=bf16|fp32,out=bf16|fp32,
          inp=bal|big|tiny`
- res: 잔차(x_T) dtype. res=fp32면 출력도 fp32이고 갱신항이 판정에 들어간다(judge.py).
- out: 출력 dtype. res=bf16, out=fp32는 검증용 변형(out_dtype=float32)이고 갱신항(참고값)을 함께 기록한다.
- norm: 정규화. rms는 MOSS용으로 커널에 아직 없다(K1-T3). 커널에 norm="rms"를 넘기고, 기준·모사는 LayerNorm 대신
  RMSNorm(가중치는 호스트가 1+scale에 접는다)으로 계산한다. 모사의 RMSNorm 반올림 자리는 커널이 생긴 뒤 torch와 대조한다.
- inp: 입력 분포(_common.residual). 기본은 res=fp32면 big, 아니면 bal.
입력: 잔차(_common.residual), 변조 scale·shift·gate, W1 [H, D], W2 [D, H], bias b1 [H], b2 [D](bias=1). bf16 값.
기준(fp64): 위 식 그대로.
모사(FeedForwardHalf를 BF16으로): he = normalize(x) (refs.modulate_emul), a = r16(he W1^T + b1), g = r16(act(a)),
    y = r16(g W2^T + b2), out = addcmul(x, gate, y) = r16(x + gate*y)(res=fp32면 fp32). 갱신항 모사 = gate*y.
틀린 변형: gate(gate 벡터 x 인자, 기본 1.25), act(다른 활성 함수, 기본 silu), outdtype(out=fp32에서 out_dtype을 빼고
    부른다. 출력이 bf16이 되어 dtype 판정이 거른다), eps(LayerNorm eps x 인자, 기본 10. inp=tiny에서만 보인다),
    잔차형 공통(_common.RESIDUAL_WRONGS): gaterow, updtail, res=fp32면 xround, outround.
"""

import sys

import numpy as np

from nkidnn.bench.drivers._common import (RESIDUAL_WRONGS, Call, Wrong, inp_key, kernel_residual, kw_opts, mods,
                                          positive, residual, residual_items, residual_wrongs, s1p, standard_run,
                                          to_fm, weight)
from nkidnn.bench.problem import Key
from nkidnn.bench.refs import ACTS, bf, bf_vals, gated_residual_emul, linear_emul, modulate, modulate_emul, r16

EPS = 1e-6
KEYS = (
    Key("D", int), Key("H", int), Key("L", int, doc="샘플당 토큰"), Key("B", int, 1),
    Key("act", str, "gelu", tuple(ACTS)),
    Key("bias", int, 0, (0, 1)),
    Key("norm", str, "layer", ("layer", "rms")),
    Key("res", str, "bf16", ("bf16", "fp32")),
    Key("out", str, "bf16", ("bf16", "fp32")),
    inp_key(),
)
BOOL_OPTS = ("ln_keep_d", "ln_presum", "ln_first_fp32")
OPTS = (Key("tok_block", int, None), Key("w_ring", int, None), Key("ln_keep_d", bool, None),
        Key("x_dma_split", int, None), Key("ln_presum", bool, None), Key("ln_first_fp32", bool, None))
WRONGS = {"gate": Wrong(1.25, float, "gate 벡터 x 인자"),
          "act": Wrong("silu", str, "다른 활성 함수(커널 act 인자)"),
          "outdtype": Wrong(0, int, "out=fp32인데 out_dtype을 빼고 부른다(커널이 bf16을 낸다. dtype 판정의 음성 대조)"),
          "eps": Wrong(10.0, float, "커널의 LayerNorm eps x 인자(inp=tiny에서만 수치로 보인다)"),
          **RESIDUAL_WRONGS}


def validate(p):
    positive(p, "D", "H", "L", "B")
    if p.res == "fp32" and p.out != "fp32":
        raise ValueError("ffn: res=fp32 needs out=fp32")


def make_inputs(p, rng):
    x = residual(rng, p.B, p.L, p.D, p.inp, p.res)
    scale, shift, gate = mods(rng, p.B, p.D)
    w1, w2 = weight(rng, p.H, p.D), weight(rng, p.D, p.H)
    b1 = b2 = None
    if p.bias:
        b1 = bf_vals(0.5 * rng.standard_normal(p.H))
        b2 = bf_vals(0.5 * rng.standard_normal(p.D))
    return {"x": x, "scale": scale, "shift": shift, "gate": gate, "w1": w1, "w2": w2, "b1": b1, "b2": b2}


def _y(h, x, act):
    a = h @ x["w1"].T
    if x["b1"] is not None:
        a = a + x["b1"]
    y = ACTS[act](a) @ x["w2"].T
    if x["b2"] is not None:
        y = y + x["b2"]
    return y


def ref_fp64(p, x):
    h = modulate(x["x"], 1.0 + x["scale"].astype(np.float64), x["shift"], EPS, p.norm)
    upd = x["gate"][:, None, :] * _y(h, x, p.act)
    return {"out": to_fm(x["x"] + upd), "upd": to_fm(upd)}


def ref_bf16_emul(p, x):
    he = modulate_emul(x["x"], x["scale"], x["shift"], p.res, EPS, p.norm)
    a = linear_emul(he, x["w1"], x["b1"])
    g = r16(ACTS[p.act](a))
    y = linear_emul(g, x["w2"], x["b2"])
    return {"out": to_fm(gated_residual_emul(x["x"], x["gate"], y, p.res)),
            "upd": to_fm(x["gate"][:, None, :] * y)}


def torch_bf16(p, x):
    """FeedForwardHalf를 BF16으로(인스턴스 CPU). 잔차는 res dtype."""
    from nkidnn.bench import torchref as tr
    F = tr.torch().nn.functional
    xt = tr.residual(x["x"], p.res)
    h = tr.normalize(xt, x["scale"], x["shift"], EPS, p.norm)
    b1 = None if x["b1"] is None else tr.t16(x["b1"])
    b2 = None if x["b2"] is None else tr.t16(x["b2"])
    y = F.linear(tr.act(p.act, F.linear(h, tr.t16(x["w1"]), b1)), tr.t16(x["w2"]), b2)
    return {"out": to_fm(tr.np64(tr.gated_residual(xt, x["gate"], y)))}


def gflop(p):
    return 4.0 * p.B * p.L * p.D * p.H / 1e9


def kernel_call(p, x):
    import nki.language as nl
    from nkidnn.kernels.ffn import ffn_half_fm, ffn_tile_weight
    args = {"x_T": kernel_residual(x["x"], p.res), "scale1p": s1p(x["scale"]), "shift": x["shift"],
            "gate": x["gate"], "w1_t": ffn_tile_weight(bf(x["w1"])), "w2_t": ffn_tile_weight(bf(x["w2"]))}
    if p.bias:
        args["b1"] = x["b1"]
        args["b2"] = x["b2"]
    kw = kw_opts(p, BOOL_OPTS)
    kw["act"] = p.act
    if p.norm != "layer":
        kw["norm"] = p.norm                     # 아직 커널에 없는 인자(K1-T3). 묶음에서는 todo로 둔다
    if p.out == "fp32" and p.res == "bf16":
        kw["out_dtype"] = nl.float32
    return Call(ffn_half_fm, args, kw)


def wrongs(p):
    def gate(call, x, f):
        call.args["gate"] = (call.args["gate"].astype(np.float64) * f).astype(np.float32)
        return call

    def act(call, x, name):
        call.kw["act"] = name
        return call

    def outdtype(call, x, _):
        call.kw.pop("out_dtype", None)
        return call

    def eps(call, x, f):
        call.kw["eps"] = EPS * f
        return call
    w = {"gate": gate, "act": act, "eps": eps, **residual_wrongs(p)}
    if p.out == "fp32" and p.res == "bf16":
        w["outdtype"] = outdtype
    return w


def run(p, x, mode, art_dir=None):
    return standard_run(sys.modules[__name__], p, x, mode, art_dir)


def items(p, x, outs, ref, emu):
    return residual_items(p, x, outs, ref, emu)
