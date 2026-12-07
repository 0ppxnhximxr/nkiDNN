"""드라이버 공통 조각: 커널 호출 묶음, 입력 생성 도우미, 실행(sim / chip / execute).

드라이버 모듈의 인터페이스(플랜 V-T1):
    KEYS, OPTS          기술자 키(problem.Key). OPTS는 주면 커널 인자로 그대로 넘긴다.
    WRONGS              이름 -> Wrong(기본 인자, 인자 형, 설명). 커널 호출만 바꾸고 기준은 그대로 둔다.
    validate(p)         (선택) 기술자 수준의 검사. 커널의 제약은 검사하지 않는다(커널 assert를 시험하려고).
    make_inputs(p, rng) -> dict. 같은 문제(wrong 제외)는 같은 입력.
    ref_fp64(p, x)      -> dict 이름 -> fp64 배열(커널 출력 배치)
    ref_bf16_emul(p, x) -> dict 이름 -> PyTorch BF16 모사(같은 배치)
    kernel_call(p, x)   -> Call(커널, 위치 인자, 키워드 인자)
    wrongs(p)           -> 이 문제에 걸 수 있는 변형 이름 -> 함수(call, x, 인자) -> call
    run(p, x, mode)     -> 커널 출력 목록(wrong이 있으면 그 변형으로)
    items(p, x, outs, ref, emu) -> [judge.Item]
    torch_bf16(p, x)    -> 같은 연산을 실제 PyTorch BF16(CPU)으로(분모 대조, 인스턴스에서만)
    gflop(p)            -> 커널의 행렬곱 연산량(GFLOP, 피크 대비 계산용)
"""

import math
import os
from dataclasses import dataclass, field

import numpy as np

from nkidnn.bench.problem import Key
from nkidnn.bench.refs import BF16, bf, bf_vals, r16, r32


@dataclass
class Call:
    kernel: object
    args: dict                      # 위치 인자, 이름 -> 값(순서대로 넘긴다)
    kw: dict = field(default_factory=dict)
    post: object = None             # 틀린 변형용: 출력 목록 -> 출력 목록(커널 뒤에 출력을 바꾼다. 모든 모드에서 같이 건다)


@dataclass(frozen=True)
class Wrong:
    default: object
    type: type
    doc: str


def wrong_param(p, w):
    a = p.wrong_arg()
    return w.default if a is None else w.type(a)


def apply_wrong(module, p, x, call):
    if p.get("wrong") is None:
        return call
    name = p.wrong_name()
    fns = module.wrongs(p)
    return fns[name](call, x, wrong_param(p, module.WRONGS[name]))


def _to_neuron(a):
    """NumPy 배열 -> neuron 장치의 torch 텐서(bf16은 비트 그대로). 배열이 아니면(정적 인자) 그대로."""
    if not isinstance(a, np.ndarray):
        return a
    import torch
    b = np.ascontiguousarray(a)
    if b.dtype == BF16:
        t = torch.from_numpy(b.view(np.int16)).view(torch.bfloat16)
    else:
        t = torch.from_numpy(b)
    return t.to("neuron")


def _from_torch(t):
    import torch
    t = t.detach().cpu()
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16).numpy().view(BF16)
    return t.numpy()


def run_call(call, mode, art_dir=None, post=True):
    """커널 실행 -> 출력 목록(NumPy).

    sim:     nki.simulate.
    chip:    TorchNeuron eager 호출(neuron 장치 텐서로 @nki.jit 커널을 직접 부른다). 추적 캐시와 NEFF 캐시를 쓰므로
             같은 문제를 다시 부르면 컴파일하지 않는다(nki.execute는 부를 때마다 추적·컴파일한다).
    execute: nki.execute. art_dir를 주면 NKI_ARTIFACTS_DIR로 그 폴더에 NEFF를 남긴다(perf 모드가 쓴다).
    post: call.post(틀린 변형의 출력 바꾸기)를 건다. perf 모드는 NEFF 출력과 대조한 뒤 따로 건다(post=False).
    """
    import nki
    check_signature(call)
    args = list(call.args.values())
    if mode == "sim":
        r = nki.simulate(call.kernel)(*args, **call.kw)
    elif mode == "chip":
        import torch
        import torch_neuronx  # noqa: F401  (neuron 장치와 NKI 디스패치 등록)
        r = call.kernel(*[_to_neuron(a) for a in args], **{k: _to_neuron(v) for k, v in call.kw.items()})
        outs = r if isinstance(r, (tuple, list)) else (r,)
        torch.neuron.synchronize()
        outs = [_from_torch(o) for o in outs]
        return apply_post(call, outs) if post else outs
    elif mode == "execute":
        if art_dir is not None:
            os.makedirs(art_dir, exist_ok=True)
            os.environ["NKI_ARTIFACTS_DIR"] = str(art_dir)
        r = nki.execute(call.kernel, *args, **call.kw)
    else:
        raise ValueError(f"mode {mode!r}")
    outs = r if isinstance(r, (tuple, list)) else (r,)
    outs = [np.asarray(o) for o in outs]
    return apply_post(call, outs) if post else outs


def check_signature(call):
    """커널 함수의 서명에 인자가 맞는지 본다(맞지 않으면 TypeError). TorchNeuron eager 호출은 커널에 없는 키워드 인자를
    오류 없이 버린다(2026-12-08 칩: norm=, key_mask=가 조용히 빠져 결과만 틀렸다). 모든 모드가 같게 거부하게 한다."""
    import inspect
    f = getattr(call.kernel, "func", call.kernel)
    try:
        sig = inspect.signature(f)
    except (TypeError, ValueError):
        return
    try:
        sig.bind(*call.args.values(), **call.kw)
    except TypeError as e:
        raise TypeError(f"{getattr(f, '__name__', f)}(): {e}") from None


def apply_post(call, outs):
    return list(outs) if call.post is None else list(call.post(list(outs)))


def build_call(module, p, x):
    """문제의 커널 호출(wrong이 있으면 그 변형)."""
    return apply_wrong(module, p, x, module.kernel_call(p, x))


def standard_run(module, p, x, mode, art_dir=None):
    return run_call(build_call(module, p, x), mode, art_dir)


def residual_items(p, x, outs, ref, emu):
    """잔차형 커널(ffn, back, cross)의 출력 하나 'out'. 기대 dtype은 out 키(fp32면 float32). fp32 출력이면 갱신항도
    본다. res=fp32면 갱신항이 판정에 들어간다(judge.py 4)."""
    from nkidnn.bench.judge import Item, outputs_items
    want = "float32" if p.out == "fp32" else "bfloat16"

    def make(n, o):
        upd = None
        if o is not None and np.asarray(o).dtype == np.float32:
            upd = (to_fm(x["x"]), ref["upd"], emu["upd"])
        return Item(n, o, ref[n], emu[n], axis=1, upd=upd, upd_binding=(p.res == "fp32"), expect_dtype=want)
    return outputs_items(["out"], outs, make)


def xround_wrong(call, x, _):
    """fp32 잔차 입력을 bf16 값으로 반올림해 넘긴다(dtype은 fp32 그대로. 잔차를 bf16으로 읽는 커널). 잔차를 다시 쓰는
    커널(ffn, back, cross)은 res=fp32, inp=big에서 수치로 걸린다(반올림이 출력 잔차에 그대로 남는다). LayerNorm만
    거치는 front는 반올림이 공통 이동의 크기에 비례하므로 토큰별 공통 이동이 큰 inp=shift에서 걸린다."""
    call.args["x_T"] = bf(call.args["x_T"]).astype(np.float32)
    return call


# 잔차형 커널(ffn, back, cross)이 같이 쓰는 틀린 변형. 커널 호출이나 출력만 바꾸고 기준·모사는 그대로 둔다.
RESIDUAL_WRONGS = {
    "xround": Wrong(0, int, "res=fp32: 잔차 입력 x_T를 bf16 값으로 반올림해 넘긴다(잔차를 bf16으로 읽는 커널)"),
    "outround": Wrong(0, int, "res=fp32: fp32 출력을 bf16 값으로 반올림한다(잔차를 bf16으로 쓰는 커널)"),
    "gaterow": Wrong(0, int, "특징 하나(인자 = 특징 번호)의 gate를 0으로(그 특징 행의 갱신이 빠진다)"),
    "updtail": Wrong(1.02, float, "마지막 128토큰 열 타일의 갱신항(out - x)을 인자배(국소 오류)"),
}


def residual_wrongs(p):
    """잔차형 드라이버의 공통 틀린 변형 -> 이름 -> 함수. xround·outround는 res=fp32에서만 뜻이 있다."""
    def outround(call, x, _):
        call.post = lambda outs: [bf(o).astype(np.float32) if np.asarray(o).dtype == np.float32 else o for o in outs]
        return call

    def gaterow(call, x, k):
        g = call.args["gate"].copy()
        g[:, k] = 0.0
        call.args["gate"] = g
        return call

    def updtail(call, x, f):
        xin = to_fm(x["x"])
        t0 = (xin.shape[1] - 1) // 128 * 128

        def post(outs):
            o = np.asarray(outs[0])
            v = o.astype(np.float64)
            v[:, t0:] = xin[:, t0:] + f * (v[:, t0:] - xin[:, t0:])
            return [v.astype(np.float32).astype(o.dtype)] + list(outs[1:])
        call.post = post
        return call
    w = {"gaterow": gaterow, "updtail": updtail}
    if p.res == "fp32":
        w.update(xround=xround_wrong, outround=outround)
    return w


# ----------------------------------------------------------------------------- 입력 도우미

TINY = 2.0 ** -10       # inp=tiny의 배율(2의 거듭제곱이라 bf16 값이 bf16 값으로 남는다)
SHIFT = 8192.0          # inp=shift의 토큰별 공통 이동(bf16 간격 64)


def _inp_default(vals):
    """inp 기본값: res=fp32면 big, 아니면 bal. fp32 잔차의 반올림 오류(xround, outround)는 잔차가 클 때만 수치로
    보이고, 실제 잔차도 크다(CLAUDE.md: 1만~3만)."""
    return "big" if vals.get("res") == "fp32" else "bal"


def inp_key():
    return Key("inp", str, _inp_default, ("bal", "big", "tiny", "shift"),
               doc="입력 분포(_common.residual). 기본: res=fp32면 big, 아니면 bal")


def residual(rng, B, L, D, kind, res):
    """잔차 [B, L, D](fp64, res dtype으로 나타낼 수 있는 값).

    bal: 표준편차 1 + 토큰마다 공통 이동(0.5). 갱신항과 크기가 비슷해 bf16 출력에서도 갱신항의 오류가 보인다.
    big: 잔차 같은 큰 값(표준편차 200 + 토큰마다 50, 조사 스크립트 sweep.py와 같은 분포). bf16 출력의 오차는
         잔차 반올림이 좌우한다. res=fp32의 기본값이다.
    tiny: bal x 2^-10(토큰별 분산이 약 1e-6 = LayerNorm eps). 정규화 eps의 오류가 보이는 입력. 드라이버는 q, k
         가중치도 2^-10배 해 head별 RMSNorm 입력의 제곱 평균을 norm_eps 근처에 둔다.
    shift: big + 토큰별 공통 이동 SHIFT(8192). LayerNorm은 공통 이동을 fp32에서 정확히 지우지만 잔차를 bf16으로
         반올림하면 이동의 크기만큼(간격 64) 정밀도를 잃는다. 출력이 bf16인 front에서도 잔차 입력의 bf16 반올림
         (xround)이 수치로 보이는 입력이다.
    """
    if kind in ("bal", "tiny"):
        x = rng.standard_normal((B, L, D)) + 0.5 * rng.standard_normal((B, L, 1))
        if kind == "tiny":
            x = x * TINY
    elif kind in ("big", "shift"):
        x = 200.0 * rng.standard_normal((B, L, D)) + 50.0 * rng.standard_normal((B, L, 1))
        if kind == "shift":
            x = x + SHIFT
    else:
        raise ValueError(kind)
    return r16(x) if res == "bf16" else r32(x)


def kernel_residual(x, res):
    """[B, L, D] -> 커널 입력 x_T [D, B*L] (bf16 또는 fp32)."""
    xT = to_fm(x)
    return bf(xT) if res == "bf16" else xT.astype(np.float32)


def mods(rng, B, D):
    """변조 (scale, shift, gate) [B, D], bf16 값(fp32 배열). 커널에는 scale 대신 1 + scale(fp32)을 넘긴다."""
    scale = bf_vals(0.5 * rng.standard_normal((B, D)))
    shift = bf_vals(rng.standard_normal((B, D)))
    gate = bf_vals(2.0 * rng.standard_normal((B, D)))
    return scale, shift, gate


def s1p(scale):
    return (1.0 + scale.astype(np.float64)).astype(np.float32)


def weight(rng, o, i):
    """nn.Linear.weight [o, i], bf16 값(fp64 배열), 표준편차 1/sqrt(i)."""
    return r16(rng.standard_normal((o, i)) / math.sqrt(i))


def to_fm(x):
    """[B, L, D] -> [D, B*L]."""
    B, L, D = x.shape
    return np.ascontiguousarray(x.reshape(B * L, D).T)


def unit_rows(rng, shape, gain):
    """마지막 축 RMS가 gain인 행들(fp64, bf16 반올림 전)."""
    t = rng.standard_normal(shape)
    return t / np.sqrt((t ** 2).mean(-1, keepdims=True)) * gain


def kw_opts(p, bool_keys=()):
    kw = {}
    for k, v in p.opts().items():
        kw[k] = bool(v) if k in bool_keys else v
    return kw


def positive(p, *names):
    for n in names:
        v = p.get(n)
        if v is None or v <= 0:
            raise ValueError(f"{p.driver}: {n} must be positive")
