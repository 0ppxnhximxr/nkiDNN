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

from nkidnn.bench.refs import BF16, bf, bf_vals, r16, r32


@dataclass
class Call:
    kernel: object
    args: dict                      # 위치 인자, 이름 -> 값(순서대로 넘긴다)
    kw: dict = field(default_factory=dict)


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


def run_call(call, mode, art_dir=None):
    """커널 실행 -> 출력 목록(NumPy).

    sim:     nki.simulate.
    chip:    TorchNeuron eager 호출(neuron 장치 텐서로 @nki.jit 커널을 직접 부른다). 추적 캐시와 NEFF 캐시를 쓰므로
             같은 문제를 다시 부르면 컴파일하지 않는다(nki.execute는 부를 때마다 추적·컴파일한다).
    execute: nki.execute. art_dir를 주면 NKI_ARTIFACTS_DIR로 그 폴더에 NEFF를 남긴다(perf 모드가 쓴다).
    """
    import nki
    args = list(call.args.values())
    if mode == "sim":
        r = nki.simulate(call.kernel)(*args, **call.kw)
    elif mode == "chip":
        import torch
        import torch_neuronx  # noqa: F401  (neuron 장치와 NKI 디스패치 등록)
        r = call.kernel(*[_to_neuron(a) for a in args], **{k: _to_neuron(v) for k, v in call.kw.items()})
        outs = r if isinstance(r, (tuple, list)) else (r,)
        torch.neuron.synchronize()
        return [_from_torch(o) for o in outs]
    elif mode == "execute":
        if art_dir is not None:
            os.makedirs(art_dir, exist_ok=True)
            os.environ["NKI_ARTIFACTS_DIR"] = str(art_dir)
        r = nki.execute(call.kernel, *args, **call.kw)
    else:
        raise ValueError(f"mode {mode!r}")
    outs = r if isinstance(r, (tuple, list)) else (r,)
    return [np.asarray(o) for o in outs]


def build_call(module, p, x):
    """문제의 커널 호출(wrong이 있으면 그 변형)."""
    return apply_wrong(module, p, x, module.kernel_call(p, x))


def standard_run(module, p, x, mode, art_dir=None):
    return run_call(build_call(module, p, x), mode, art_dir)


def residual_items(p, x, outs, ref, emu):
    """잔차형 커널(ffn, back, cross)의 출력 하나 'out'. 기대 dtype은 out 키(fp32면 float32). fp32 출력이면 갱신항도 본다."""
    from nkidnn.bench.judge import Item, outputs_items
    want = "float32" if p.out == "fp32" else "bfloat16"

    def make(n, o):
        upd = None
        if o is not None and np.asarray(o).dtype == np.float32:
            upd = (to_fm(x["x"]), ref["upd"], emu["upd"])
        return Item(n, o, ref[n], emu[n], axis=1, upd=upd, expect_dtype=want)
    return outputs_items(["out"], outs, make)


# ----------------------------------------------------------------------------- 입력 도우미

def residual(rng, B, L, D, kind, res):
    """잔차 [B, L, D](fp64, res dtype으로 나타낼 수 있는 값).

    bal: 표준편차 1 + 토큰마다 공통 이동(0.5). 갱신항과 크기가 비슷해 bf16 출력에서도 갱신항의 오류가 보인다.
    big: 잔차 같은 큰 값(표준편차 200 + 토큰마다 50, 조사 스크립트 sweep.py와 같은 분포). bf16 출력의 오차는
         잔차 반올림이 좌우한다.
    """
    if kind == "bal":
        x = rng.standard_normal((B, L, D)) + 0.5 * rng.standard_normal((B, L, 1))
    elif kind == "big":
        x = 200.0 * rng.standard_normal((B, L, D)) + 50.0 * rng.standard_normal((B, L, 1))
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
