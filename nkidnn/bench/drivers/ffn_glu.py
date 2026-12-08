"""ffn_glu 드라이버: `ffn_glu_fm`(nkidnn/kernels/ffn_glu.py). gate형 FFN(SiTU·SwiGLU).

K3-T2/T3의 scripts/remote/ffn_glu_driver.py(K3 소유, 그대로 둔다)를 옮겼다. 문제 키, 기준, 모사, 틀린 변형, 판정
항목은 원본과 같다(같은 문제에서 같은 비율이 나온다. 묶음 ffn_glu_sim, ffn_glu_text_sim, ffn_glu_chip,
ffn_glu_text_chip이 원본 검사 스크립트 scripts/remote/ffn_glu_check.py의 sim, text_sim, chip, text_chip 묶음이다).
원본과 다른 점:
- torch_bf16(분모 대조 인터페이스)을 ref_torch_bf16의 별칭으로 더했다.
- 판정 항목은 다른 잔차형 드라이버(_common.residual_items)와 같다: 출력 개수, shape, dtype(out 키)을 보고, res=fp32면
  갱신항(out - x)의 비율과 타일도 판정에 넣는다(upd_binding).
- inp 기본값은 다른 잔차형 드라이버와 같이 res=fp32면 big이다(_common.inp_key). 원본과 수치를 대조하던 묶음 줄은
  inp=bal을 적어 원본과 같은 문제로 둔다. shift(big + 토큰별 공통 이동 8192)도 받는다.
- 틀린 변형 outdtype16(fp32 출력을 같은 값의 bf16 dtype으로 돌려줌, out=fp32), extraout(출력을 하나 더 돌려줌).

    out = x + gate * (W_d act2(W_u h + b_u, W_g h + b_g) + b_d),   h = Norm(x) * s1p + shift

기술자: `ffn_glu:D=,H=,L=,B=,act=swiglu|situ,bg=,bu=,norm=rms|layer,mod=1|0,bias=0|1,res=bf16|fp32,out=bf16|fp32,
         inp=bal|big|tiny|shift,ga=,ua=`(inp 기본: res=fp32면 big, 아니면 bal)
꼴(act x mod)마다 정규화 가중치의 뜻과 모사 순서가 다르다(기준 구현을 따른다).
- act=situ, mod=1: MOSS DiT 결합 블록(pipeline_moss_image._Block). 정규화 가중치 w(1 중심, bf16), scale, shift,
  gate가 bf16 값이고 커널에는 호스트가 접은 s1p = w * (1 + scale)(fp32)를 넘긴다.
- act=situ, mod=0: MOSS 텍스트 블록(_TextBlock). 변조·gate 없음. 정규화 가중치 w(1 중심, bf16)를 그대로 s1p = w로
  넘기고 shift, gate는 None이다. bias=1이 실제 꼴이다.
- act=swiglu, mod=0: 텍스트 인코더(Qwen3.5). 정규화 가중치 w(0 중심)이고 s1p = 1 + w(fp32), shift, gate는 None.
- act=swiglu, mod=1: 변조가 있는 SwiGLU 블록(일반 꼴). s1p = w * (1 + scale).
- ga, ua: g, u 가지 가중치의 표준편차 배수(기본 1/sqrt(D) x 1). SiTU의 포화 구간(tanh(g/4), tanh(u/25))을 시험하려면
  키운다(묶음은 ga=6, ua=15). 작으면 beta를 틀려도 출력이 거의 안 바뀐다.
- inp=big: 잔차가 갱신항보다 훨씬 크다(표준편차 200). fp32 잔차가 보존되는지는 이 입력에서만 보인다. SiTU 실사용
  꼴(ga=6, ua=15)은 갱신항이 커서 big으로도 모자라고 shift(공통 이동 8192)에서 x16이 걸린다.
- pad: 샘플마다 끝 토큰 pad개의 잔차를 0으로 둔다(텍스트 버킷 채움. 기준 구현처럼 채운 토큰의 입력이 0이다).

기준(fp64): 위 식 그대로(s1p는 정확한 값).
모사(PyTorch BF16, refs.py 규칙):
- MOSS 결합 블록: y = rms(x) -> (res=bf16이면 r16) * w -> (bf16이면 r16) * r16(1 + scale) -> (r16) + shift -> r16
  (fp32 잔차면 정규화·변조가 fp32이고 .to(bf16)에서 한 번).
- MOSS 텍스트 블록: y = r16(r16(rms(x)) * w)(bf16 잔차), r16(rms(x) * w)(fp32 잔차).
- Qwen과 변조 SwiGLU: y = r16(norm(x) * s1p + shift)(fp32로 계산해 한 번).
- 공통: u = r16(lin), g = r16(lin), SiTU a = r16(r16(r16(bg*r16(tanh(r16(g/bg)))) * r16(sigmoid(g))) *
  r16(bu*r16(tanh(r16(u/bu))))), SwiGLU a = r16(r16(silu(g)) * u), d = r16(lin(a)), upd = r16(d * gate)(gate 없으면 d),
  out = r16(x + upd)(fp32 잔차면 fp32).
틀린 변형: gate(gate x 인자, 기본 1.25), swap(u와 g 가중치를 뒤바꿈), beta(bu를 인자로, 기본 24. situ만),
          s1p16(s1p를 bf16로 반올림해 넘김. 텍스트 인코더의 (1+w)를 bf16로 넘겼을 때의 오차 증가 기록용),
          nobarrier(split=hidden의 코어 장벽을 뺌. 칩에서 다른 코어의 부분합을 쓰기 전에 읽어 틀려야 한다),
          bdroll(b_d를 출력 타일 하나만큼 밀어 넘김. 출력 타일마다 다른 bias 타일을 쓰는 결함과 같은 꼴. bias=1만),
          x16(fp32 잔차를 bf16로 반올림한 값으로 넘김. 잔차를 덧셈 전에 bf16로 반올림하는 결함과 같은 꼴. res=fp32만).
"""

import sys

import numpy as np

from nkidnn.bench.drivers._common import (Call, Wrong, inp_key, kernel_residual, kw_opts, positive, residual,
                                          standard_run,
                                          to_fm, weight)
from nkidnn.bench.judge import Item, outputs_items
from nkidnn.bench.problem import Key
from nkidnn.bench.refs import bf, bf_vals, layer_norm, linear_emul, r16, r32, silu

EPS = 1e-6
KEYS = (
    Key("D", int), Key("H", int), Key("L", int, doc="샘플당 토큰"), Key("B", int, 1),
    Key("act", str, "swiglu", ("swiglu", "situ")),
    Key("bg", float, 4.0), Key("bu", float, 25.0),
    Key("norm", str, "rms", ("rms", "layer")),
    Key("mod", int, 1, (0, 1)),
    Key("bias", int, 0, (0, 1)),
    Key("res", str, "fp32", ("bf16", "fp32")),
    Key("out", str, "fp32", ("bf16", "fp32")),
    inp_key(),
    Key("ga", float, 1.0), Key("ua", float, 1.0),
    Key("pad", int, 0, doc="샘플마다 끝 토큰 pad개를 0으로(버킷 채움)"),
)
BOOL_OPTS = ("ln_keep_d", "ln_presum", "ln_first_fp32", "ln_first_fold")
OPTS = (Key("tok_block", int, None), Key("ln_chunk", int, None), Key("w_ring", int, None),
        Key("ln_keep_d", bool, None), Key("x_dma_split", int, None), Key("ln_presum", bool, None),
        Key("ln_first_fp32", bool, None), Key("split", str, None, ("auto", "tokens", "hidden")),
        Key("ln_first_fold", bool, None), Key("x_dma", str, None, ("sync", "act")),
        Key("io_dma", str, None, ("sync", "act")), Key("w_dma", str, None, ("sync", "act", "alt")),
        Key("x_bufs", int, None, (1, 2)), Key("w_chunk", int, None), Key("phase_stride", int, None),
        Key("seg_blocks", int, None))
WRONGS = {"gate": Wrong(1.25, float, "gate 벡터 x 인자"),
          "swap": Wrong(1, int, "u와 g 가중치를 뒤바꿔 넘김"),
          "beta": Wrong(24.0, float, "커널에 넘기는 beta_up(situ)"),
          "s1p16": Wrong(1, int, "s1p를 bf16로 반올림해 넘김(오차 증가 기록용)"),
          "nobarrier": Wrong(1, int, "split=hidden의 코어 장벽을 뺌(칩에서 틀려야 한다)"),
          "bdroll": Wrong(1, int, "b_d를 출력 타일 하나만큼 밀어 넘김(bias=1)"),
          "x16": Wrong(1, int, "fp32 잔차를 bf16로 반올림한 값으로 넘김(res=fp32)"),
          "outdtype16": Wrong(1, int, "fp32 출력을 같은 값의 bf16 dtype 배열로 돌려줌(out=fp32. dtype 판정의 음성 대조)"),
          "extraout": Wrong(1, int, "출력을 하나 더 돌려줌(출력 개수 판정의 음성 대조)")}


def validate(p):
    positive(p, "D", "H", "L", "B")
    if not 0 <= p.pad < p.L:
        raise ValueError("ffn_glu: need 0 <= pad < L")
    if p.res == "fp32" and p.out != "fp32":
        raise ValueError("ffn_glu: res=fp32 needs out=fp32")


def flavor(p):
    """-> "moss_joint" | "moss_text" | "qwen" | "mod_swiglu" (모듈 문서의 꼴)."""
    if p.act == "situ":
        return "moss_joint" if p.mod else "moss_text"
    return "mod_swiglu" if p.mod else "qwen"


def make_inputs(p, rng):
    x = residual(rng, p.B, p.L, p.D, p.inp, p.res)
    if p.pad:
        x[:, p.L - p.pad:, :] = 0.0
    D, H = p.D, p.H
    if p.mod:
        w = bf_vals(1.0 + 0.1 * rng.standard_normal(D))                 # 1 중심 정규화 가중치
        scale = bf_vals(0.5 * rng.standard_normal((p.B, D)))
        shift = bf_vals(rng.standard_normal((p.B, D)))
        gate = bf_vals(2.0 * rng.standard_normal((p.B, D)))
    else:
        if flavor(p) == "moss_text":
            w = bf_vals(1.0 + 0.1 * rng.standard_normal(D))             # 1 중심 그대로(s1p = w)
        else:
            w = bf_vals(0.1 * rng.standard_normal(D))                   # 0 중심(s1p = 1 + w)
        scale = np.zeros((p.B, D), np.float32)
        shift = np.zeros((p.B, D), np.float32)
        gate = np.ones((p.B, D), np.float32)
    wg = r16(weight(rng, H, D) * p.ga)
    wu = r16(weight(rng, H, D) * p.ua)
    wd = weight(rng, D, H)
    bu = bgv = bd = None
    if p.bias:
        bu = bf_vals(0.5 * rng.standard_normal(H))
        bgv = bf_vals(0.5 * rng.standard_normal(H))
        bd = bf_vals(0.5 * rng.standard_normal(D))
    return {"x": x, "w": w, "scale": scale, "shift": shift, "gate": gate, "wg": wg, "wu": wu, "wd": wd,
            "bu": bu, "bg": bgv, "bd": bd}


def s1p_exact(p, x):
    """[B, D] fp64: 변조 있음 w * (1 + scale), MOSS 텍스트 블록 w, Qwen 1 + w."""
    w = x["w"].astype(np.float64)
    if p.mod:
        return w[None, :] * (1.0 + x["scale"].astype(np.float64))
    if flavor(p) == "moss_text":
        return np.broadcast_to(w[None, :], (p.B, p.D))
    return np.broadcast_to(1.0 + w[None, :], (p.B, p.D))


def s1p_kernel(p, x):
    return s1p_exact(p, x).astype(np.float32)


def _norm(p, x):
    if p.norm == "rms":
        return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + EPS)
    return layer_norm(x, EPS)


def _sig(v):
    return 0.5 * (1.0 + np.tanh(0.5 * v))


def act2(p, u, g):
    if p.act == "swiglu":
        return silu(g) * u
    return p.bg * np.tanh(g / p.bg) * _sig(g) * p.bu * np.tanh(u / p.bu)


def _lin(h, w, b):
    y = h @ w.T
    return y if b is None else y + b


def ref_fp64(p, x):
    h = _norm(p, x["x"]) * s1p_exact(p, x)[:, None, :] + x["shift"][:, None, :]
    g, u = _lin(h, x["wg"], x["bg"]), _lin(h, x["wu"], x["bu"])
    y = _lin(act2(p, u, g), x["wd"], x["bd"])
    upd = x["gate"][:, None, :] * y
    return {"out": to_fm(x["x"] + upd), "upd": to_fm(upd)}


def _act2_emul(p, u16, g16):
    if p.act == "swiglu":
        return r16(r16(silu(g16)) * u16)
    bg, bu = p.bg, p.bu
    a = r16(bg * r16(np.tanh(r16(g16 / bg))))
    a = r16(a * r16(_sig(g16)))
    b = r16(bu * r16(np.tanh(r16(u16 / bu))))
    return r16(a * b)


def ref_bf16_emul(p, x):
    xn = _norm(p, x["x"])
    w = x["w"].astype(np.float64)
    fl = flavor(p)
    if fl == "moss_joint":
        if p.res == "bf16":
            he = r16(r16(r16(r16(xn) * w) * r16(1.0 + x["scale"])[:, None, :]) + x["shift"][:, None, :])
        else:
            he = r16(xn * w * r16(1.0 + x["scale"])[:, None, :] + x["shift"][:, None, :])
    elif fl == "moss_text":
        he = r16(r16(xn) * w) if p.res == "bf16" else r16(xn * w)
    else:
        he = r16(xn * s1p_exact(p, x)[:, None, :] + x["shift"][:, None, :])
    g16, u16 = linear_emul(he, x["wg"], x["bg"]), linear_emul(he, x["wu"], x["bu"])
    d16 = linear_emul(_act2_emul(p, u16, g16), x["wd"], x["bd"])
    upd16 = r16(d16 * x["gate"][:, None, :])
    o = x["x"] + upd16
    o = r16(o) if p.res == "bf16" else r32(o)
    return {"out": to_fm(o), "upd": to_fm(upd16)}


def ref_torch_bf16(p, x):
    """실제 PyTorch BF16(CPU)으로 같은 순서를 돌린다(칩 모드에서 모사 대조용). torch가 없으면 None."""
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        return None
    t16 = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float32)).to(torch.bfloat16)
    rdt = torch.bfloat16 if p.res == "bf16" else torch.float32
    xt = torch.from_numpy(np.asarray(x["x"], dtype=np.float32)).to(rdt)

    def normf(v):
        v = v.float()
        if p.norm == "rms":
            return v * torch.rsqrt(v.square().mean(-1, keepdim=True) + EPS)
        return F.layer_norm(v, (p.D,), eps=EPS)

    fl = flavor(p)
    with torch.no_grad():
        if fl == "moss_joint":
            y = normf(xt).to(rdt) * t16(x["w"])
            y = y * (1 + t16(x["scale"]))[:, None, :] + t16(x["shift"])[:, None, :]
            y = y.to(torch.bfloat16)
        elif fl == "moss_text":
            y = (normf(xt).to(rdt) * t16(x["w"])).to(torch.bfloat16)
        else:
            s1p = torch.from_numpy(s1p_exact(p, x).astype(np.float32))
            y = (normf(xt) * s1p[:, None, :] + torch.from_numpy(x["shift"])[:, None, :]).to(torch.bfloat16)
        bias = lambda b: None if b is None else t16(b)
        g = F.linear(y, t16(x["wg"]), bias(x["bg"]))
        u = F.linear(y, t16(x["wu"]), bias(x["bu"]))
        if p.act == "swiglu":
            a = F.silu(g) * u
        else:
            a = (p.bg * torch.tanh(g / p.bg) * torch.sigmoid(g)) * (p.bu * torch.tanh(u / p.bu))
        d = F.linear(a, t16(x["wd"]), bias(x["bd"]))
        upd = d * t16(x["gate"])[:, None, :]
        o = xt + upd
    return {"out": to_fm(o.float().numpy().astype(np.float64)), "upd": to_fm(upd.float().numpy().astype(np.float64))}


torch_bf16 = ref_torch_bf16          # core.denom_check가 부르는 이름


def kernel_call(p, x):
    import nki.language as nl
    from nkidnn.kernels.ffn_glu import ffn_glu_fm, glu_kernel_args
    # mod=0(텍스트 인코더, MOSS 텍스트 블록)은 shift, gate가 없다: None으로 넘긴다(정규화가 VectorE 한 명령).
    args = {"x_T": kernel_residual(x["x"], p.res), "scale1p": s1p_kernel(p, x),
            "shift": x["shift"].astype(np.float32) if p.mod else None,
            "gate": x["gate"].astype(np.float32) if p.mod else None}
    args.update(glu_kernel_args(x["wu"], x["wg"], x["wd"], x["bu"], x["bg"], x["bd"]))
    kw = kw_opts(p, BOOL_OPTS)
    if kw.get("w_dma") == "alt":
        kw["w_dma"] = (None, "sync")        # 가중치 덩어리를 software DGE와 Sync 엔진 hwdge에 번갈아
    kw["act"] = p.act
    kw["act_params"] = (p.bg, p.bu) if p.act == "situ" else ()
    kw["norm"] = p.norm
    if p.out == "fp32" and p.res == "bf16":
        kw["out_dtype"] = nl.float32
    return Call(ffn_glu_fm, args, kw)


def wrongs(p):
    from nkidnn.kernels.ffn_glu import glu_tile_weight

    def gate(call, x, f):
        g = x["gate"] if call.args["gate"] is None else call.args["gate"]
        call.args["gate"] = (g.astype(np.float64) * f).astype(np.float32)
        return call

    def swap(call, x, _):
        call.args["w_ug_t"] = glu_tile_weight(bf(x["wg"]), bf(x["wu"]))
        return call

    def beta(call, x, v):
        call.kw["act_params"] = (p.bg, v)
        return call

    def s1p16(call, x, _):
        call.args["scale1p"] = r16(call.args["scale1p"]).astype(np.float32)
        return call

    def nobarrier(call, x, _):
        call.kw["xch_barrier"] = False
        return call

    def bdroll(call, x, _):
        call.args["b_d"] = np.roll(call.args["b_d"], 128)
        return call

    def x16(call, x, _):
        call.args["x_T"] = r16(call.args["x_T"]).astype(np.float32)
        return call

    def outdtype16(call, x, _):
        call.post = lambda outs: [bf(o) if np.asarray(o).dtype == np.float32 else o for o in outs]
        return call

    def extraout(call, x, _):
        call.post = lambda outs: list(outs) + [np.array(outs[0], copy=True)]
        return call
    out = {"gate": gate, "swap": swap, "s1p16": s1p16, "nobarrier": nobarrier, "extraout": extraout}
    if p.out == "fp32":
        out["outdtype16"] = outdtype16
    if p.act == "situ":
        out["beta"] = beta
    if p.bias:
        out["bdroll"] = bdroll
    if p.res == "fp32":
        out["x16"] = x16
    return out


def run(p, x, mode, art_dir=None):
    return standard_run(sys.modules[__name__], p, x, mode, art_dir)


def items(p, x, outs, ref, emu):
    """출력 하나 'out'. 개수·shape·dtype을 보고(outputs_items, expect_dtype), fp32 출력이면 갱신항을 기록하며
    res=fp32면 갱신항을 판정에 넣는다(_common.residual_items와 같은 규칙)."""
    want = "float32" if p.out == "fp32" else "bfloat16"

    def make(n, o):
        upd = None
        if o is not None and np.asarray(o).dtype == np.float32:
            upd = (to_fm(x["x"]), ref["upd"], emu["upd"])
        return Item(n, o, ref[n], emu[n], axis=1, upd=upd, upd_binding=(p.res == "fp32"), expect_dtype=want)
    return outputs_items(["out"], outs, make)


def gflop(p):
    """행렬곱 연산량(GFLOP): 첫 선형층 2개 + 둘째 1개."""
    return 2.0 * 3 * p.B * p.L * p.D * p.H / 1e9
