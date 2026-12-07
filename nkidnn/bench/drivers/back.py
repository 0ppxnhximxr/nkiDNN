"""back 드라이버: `attn_back_fm`(nkidnn/kernels/attn_proj.py). out = x + gate * (W_o o).

기술자: `back:D=,F=,L=,B=,res=bf16|fp32,out=bf16|fp32,inp=bal|big|tiny`(inp 기본: res=fp32면 big, 아니면 bal)
입력: 잔차, gate [B, D], 어텐션 출력 o [B, F, L] ~ N(0, 1)(sample 배치 [B*F, L]), W_o [D, F]. bf16 값.
기준(fp64): y = W_o o, out = x + gate*y.
모사(output_proj + gated_residual을 BF16으로): y = r16(o W_o^T), out = r16(x + gate*y)(res=fp32면 fp32).
    갱신항 모사 = gate*y.
틀린 변형: gate(gate 벡터 x 인자, 기본 1.25), 잔차형 공통(_common.RESIDUAL_WRONGS): gaterow, updtail, res=fp32면
    xround, outround.
"""

import sys

import numpy as np

from nkidnn.bench.drivers._common import (RESIDUAL_WRONGS, Call, Wrong, inp_key, kernel_residual, kw_opts, mods,
                                          positive, residual, residual_items, residual_wrongs, standard_run, to_fm,
                                          weight)
from nkidnn.bench.problem import Key
from nkidnn.bench.refs import bf, gated_residual_emul, r16

KEYS = (
    Key("D", int), Key("F", int, "=D"), Key("L", int), Key("B", int, 1),
    Key("res", str, "bf16", ("bf16", "fp32")),
    Key("out", str, "bf16", ("bf16", "fp32")),
    inp_key(),
)
OPTS = (Key("tok_block", int, None), Key("first_block", int, None), Key("w_ring", int, None),
        Key("o_dma_split", int, None))
WRONGS = {"gate": Wrong(1.25, float, "gate 벡터 x 인자"), **RESIDUAL_WRONGS}


def validate(p):
    positive(p, "D", "F", "L", "B")
    if p.res == "fp32" and p.out != "fp32":
        raise ValueError("back: res=fp32 needs out=fp32")


def make_inputs(p, rng):
    x = residual(rng, p.B, p.L, p.D, p.inp, p.res)
    _, _, gate = mods(rng, p.B, p.D)
    o = r16(rng.standard_normal((p.B, p.F, p.L)))
    wo = weight(rng, p.D, p.F)
    return {"x": x, "gate": gate, "o": o, "wo": wo}


def _y(x):
    return np.matmul(x["o"].transpose(0, 2, 1), x["wo"].T)        # [B, L, D]


def ref_fp64(p, x):
    upd = x["gate"][:, None, :] * _y(x)
    return {"out": to_fm(x["x"] + upd), "upd": to_fm(upd)}


def ref_bf16_emul(p, x):
    y = r16(_y(x))
    return {"out": to_fm(gated_residual_emul(x["x"], x["gate"], y, p.res)), "upd": to_fm(x["gate"][:, None, :] * y)}


def torch_bf16(p, x):
    """output_proj + gated_residual을 BF16으로(인스턴스 CPU)."""
    from nkidnn.bench import torchref as tr
    F = tr.torch().nn.functional
    xt = tr.residual(x["x"], p.res)
    y = F.linear(tr.t16(x["o"].transpose(0, 2, 1)), tr.t16(x["wo"]))
    return {"out": to_fm(tr.np64(tr.gated_residual(xt, x["gate"], y)))}


def gflop(p):
    return 2.0 * p.B * p.L * p.F * p.D / 1e9


def kernel_call(p, x):
    import nki.language as nl
    from nkidnn.kernels.attn_proj import attn_back_fm, attn_tile_weight
    args = {"x_T": kernel_residual(x["x"], p.res), "o_T": bf(x["o"].reshape(p.B * p.F, p.L)), "gate": x["gate"],
            "wo_t": attn_tile_weight(bf(x["wo"]))}
    kw = kw_opts(p)
    if p.out == "fp32" and p.res == "bf16":
        kw["out_dtype"] = nl.float32
    return Call(attn_back_fm, args, kw)


def wrongs(p):
    def gate(call, x, f):
        call.args["gate"] = (call.args["gate"].astype(np.float64) * f).astype(np.float32)
        return call
    return {"gate": gate, **residual_wrongs(p)}


def run(p, x, mode, art_dir=None):
    return standard_run(sys.modules[__name__], p, x, mode, art_dir)


def items(p, x, outs, ref, emu):
    return residual_items(p, x, outs, ref, emu)
