"""gemm 드라이버: `gemm_fm`(nkidnn/kernels/gemm.py). out_T[O, T] = W x_T (+ bias).

기술자: `gemm:D=<d_in>,O=<d_out>,T=<토큰>,bias=0|1,wlay=plain|tiles,out=bf16|fp32`
- out=fp32: out_dtype=float32(fp32 잔차 구성의 패치 임베딩. PSUM 값을 반올림 없이 쓴다).
입력: x [T, D] ~ N(0, 1), W [O, D] ~ N(0, 1/D), bias [O] ~ N(0, 0.25). 모두 bf16 값.
기준(fp64): x W^T + bias.
모사(F.linear bf16): r16(x W^T + bias) 한 번(fp32 누산). out=fp32여도 분모는 같다(torch BF16 선형층의 출력은 bf16).
틀린 변형: skip_k(인자 K 타일 번호, 기본 0. 커널의 검증용 인자 skip_k로 그 K 타일을 빼먹는다. -1이면 안 뺀다),
    tail(마지막 128토큰 열 타일의 입력 x를 (1 + 인자)배, 기본 0.01. 그 토큰들만 상대 1% 틀린다. T=4173이면 전체 비율은
    1.5 아래에 머물고 타일 판정만 거른다. 국소 실패 판정의 음성 대조).
"""

import sys

import numpy as np

from nkidnn.bench.drivers._common import Call, Wrong, kw_opts, positive, standard_run, weight
from nkidnn.bench.judge import Item, outputs_items
from nkidnn.bench.problem import Key
from nkidnn.bench.refs import bf, bf_vals, r16

KEYS = (
    Key("D", int, doc="d_in"),
    Key("O", int, doc="d_out"),
    Key("T", int, doc="토큰 수"),
    Key("bias", int, 0, (0, 1)),
    Key("wlay", str, "plain", ("plain", "tiles"), doc="가중치 배치(plain: [D, O], tiles: arrange_weight)"),
    Key("out", str, "bf16", ("bf16", "fp32"), doc="출력 dtype(fp32: out_dtype=float32)"),
)
OPTS = (Key("gm", int, None), Key("gn", int, None), Key("gm0", int, None), Key("xkc", int, None),
        Key("w_mode", str, None), Key("evac", str, None), Key("strict", int, None), Key("depth", int, None),
        Key("sb_tiles", int, None))
WRONGS = {"skip_k": Wrong(0, int, "K 타일 하나를 빼먹는다(커널 인자 skip_k)"),
          "tail": Wrong(0.01, float, "마지막 128토큰 열 타일의 입력 x (1 + 인자)배(국소 오류)")}


def validate(p):
    positive(p, "D", "O", "T")


def make_inputs(p, rng):
    x = r16(rng.standard_normal((p.T, p.D)))
    w = weight(rng, p.O, p.D)
    b = bf_vals(0.5 * rng.standard_normal(p.O)) if p.bias else None
    return {"x": x, "w": w, "b": b}


def ref_fp64(p, x):
    y = x["x"] @ x["w"].T
    if x["b"] is not None:
        y = y + x["b"]
    return {"out": y.T}


def ref_bf16_emul(p, x):
    return {"out": r16(ref_fp64(p, x)["out"])}


def torch_bf16(p, x):
    """F.linear(bf16 x, bf16 W, bf16 bias). 인스턴스 CPU."""
    from nkidnn.bench import torchref as tr
    F = tr.torch().nn.functional
    y = F.linear(tr.t16(x["x"]), tr.t16(x["w"]), None if x["b"] is None else tr.t16(x["b"]))
    return {"out": tr.np64(y).T}


def gflop(p):
    return 2.0 * p.T * p.D * p.O / 1e9


def kernel_call(p, x):
    from nkidnn.kernels.gemm import arrange_weight, gemm_fm
    w_T = bf(x["w"].T.copy())
    kw = kw_opts(p)
    if p.wlay == "tiles":
        w_T = arrange_weight(w_T)
        kw["w_layout"] = "tiles"
    args = {"x_T": bf(x["x"].T.copy()), "w": w_T}
    if x["b"] is not None:
        args["bias"] = x["b"]
    if p.out == "fp32":
        import nki.language as nl
        kw["out_dtype"] = nl.float32
    return Call(gemm_fm, args, kw)


def wrongs(p):
    def skip_k(call, x, k):
        call.kw["skip_k"] = k
        return call

    def tail(call, x, d):
        t0 = (p.T - 1) // 128 * 128
        xt = call.args["x_T"].astype(np.float64)
        xt[:, t0:] *= 1.0 + d
        call.args["x_T"] = bf(xt)
        return call
    return {"skip_k": skip_k, "tail": tail}


def run(p, x, mode, art_dir=None):
    return standard_run(sys.modules[__name__], p, x, mode, art_dir)


def items(p, x, outs, ref, emu):
    want = "float32" if p.out == "fp32" else "bfloat16"
    return outputs_items(["out"], outs, lambda n, o: Item(n, o, ref[n], emu[n], axis=1, expect_dtype=want))
