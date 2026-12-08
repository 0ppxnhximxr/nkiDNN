"""블록 명세: 융합 블록 커널에 정적 인자로 넘기는 블록 구성.

명세는 커널 코드 경로를 바꾸는 사실만 담는다(폭, 잔차 dtype, 절반의 순서와 종류, 정규화 종류와 eps,
RoPE 방식, bias 유무, 키 마스크 유무, FFN 종류와 활성 함수). 변조 유무나 정규화 가중치처럼 커널
경로를 바꾸지 않는 것은 넣지 않는다. 그런 것은 연결 층이 1·0 벡터나 변조에 접힌 벡터로 넣는다.

정적 인자로 넘기는 이유(nki 0.8.0 소스 `nki/framework/compiled.py`와 torch-neuronx `nki_hop.py`로 확인):

- nki의 메모리 캐시 키와 디스크 추적 캐시 키는 인자 값의 `repr`에서 나온다(`_hashable_arg`가 해시
  가능한 객체를 그대로 두고 `repr(tuple(...))`의 sha256을 쓴다). 디스크 키에는 커널 qualname과 정의
  파일 경로가 더 들어간다. 해시할 수 없는 인자(list, dict)가 하나라도 있으면 캐시를 조용히 건너뛴다.
- TorchNeuron eager 호출은 텐서가 아닌 인자를 `str(tuple(sorted(...)))`를 키로 상수로 등록한다.
- 클로저에 잡힌 설정이나 `exec`로 만든 본문은 키에 들어가지 않는다.

그래서 명세 객체는 다음을 지킨다.

- frozen dataclass이고, 필드 값은 원시 값(bool, int, float, str, None), 튜플, 이 모듈의 명세 객체뿐이다.
  리스트·dict·그 밖의 객체는 만들 때 TypeError다.
- 같은 값이면 repr이 같고, 다른 값이면 repr이 다르다. 이를 위해 숫자 필드의 타입을 정규화한다:
  float 필드는 float로(정수 1은 1.0, -0.0은 0.0, nan·inf는 ValueError), int 필드는 int로(bool은
  TypeError), bool 필드는 bool만 받는다. 모든 필드가 repr에 들어간다(`repr=False` 필드 없음).
- `hash()`는 repr의 sha256에서 나온다. 파이썬의 기본 str 해시는 프로세스마다 다르므로(PYTHONHASHSEED),
  dataclass가 만드는 해시 대신 이것을 쓴다. 같은 명세는 어느 프로세스에서나 같은 해시를 갖는다.
- `shape`, `dtype`이라는 필드를 두지 않는다. nki의 `_hashable_arg`는 두 속성이 다 있는 객체를 텐서로
  보고 (shape, dtype)만 키에 넣는다.

`as_tuple()`은 명세를 원시 값과 튜플만으로 된 꼴로 펼친다(클래스 이름과 필드 이름을 함께 담는다).
`from_tuple()`이 되돌린다. 정적 인자로 dataclass를 받지 못하는 경로가 있을 때 쓴다.

허용 값과 제약(지금 커널 기준):

- `dim`, FFN `hidden`은 128의 배수.
- `kv_heads == heads`(K·V head 공유는 텍스트 인코더 판정 전까지 없다).
- `head_dim`은 2~128의 2의 거듭제곱이고 `heads * head_dim`이 256의 배수다. `attn_front_fm`이 q·k 행을
  head 짝으로 타일에 배치하는 조건(`attn_proj.py`의 "head_dim/2 must divide 128 and F/128 must be even")
  이다. head_dim 128이면 head 수가 짝수라는 뜻이다.
- 활성 함수 이름은 `nkidnn.kernels.ffn.ACTIVATIONS`의 키와 "situ"다. "situ"는 gate형(`kind="glu"`)에만
  있고 상수 둘(`act_params`)을 받는다. 다른 활성 함수는 상수가 없다.
- `fused`(크로스 절반을 융합 커널로)는 `kind="cross"`에만 켤 수 있다.
"""

import dataclasses
import hashlib
import math
import numbers
import operator

RESIDUAL_DTYPES = ("bf16", "fp32")
ATTN_KINDS = ("self", "cross")
NORMS = ("layer", "rms")
QK_NORMS = ("none", "rms")
ROPES = ("none", "split_half")
FFN_KINDS = ("plain", "glu")
# nkidnn.kernels.ffn.ACTIVATIONS의 키(이 모듈은 nki 없이 import되어야 해서 이름만 적는다) + gate형 전용 "situ"
ACTS = ("gelu", "gelu_tanh", "gelu_sigmoid", "silu", "relu", "identity", "situ")
ACT_ARITY = {"situ": 2}        # 활성 함수가 받는 상수 수. 없으면 0
GLU_ONLY_ACTS = ("situ",)

P = 128                        # partition 수. 폭과 은닉 크기의 단위
_FORBIDDEN_FIELDS = ("shape", "dtype")

_REGISTRY = {}                 # 클래스 이름 -> 명세 클래스(from_tuple용)


# ---------------------------------------------------------------- 값 검사와 정규화

def _where(obj, name):
    return f"{type(obj).__name__}.{name}"


def _set(obj, name, value):
    object.__setattr__(obj, name, value)


def _norm_str(obj, name, allowed):
    v = getattr(obj, name)
    if type(v) is not str:
        raise TypeError(f"{_where(obj, name)} must be str, got {type(v).__name__}")
    if v not in allowed:
        raise ValueError(f"{_where(obj, name)}={v!r} not in {allowed}")


def _norm_bool(obj, name):
    v = getattr(obj, name)
    if type(v) is not bool:
        raise TypeError(f"{_where(obj, name)} must be bool, got {type(v).__name__}")


def _norm_int(obj, name, lo=None):
    v = getattr(obj, name)
    if isinstance(v, bool) or isinstance(v, float) or isinstance(v, str):
        raise TypeError(f"{_where(obj, name)} must be int, got {type(v).__name__}")
    try:
        iv = operator.index(v)        # numpy 정수도 받는다
    except TypeError:
        raise TypeError(f"{_where(obj, name)} must be int, got {type(v).__name__}") from None
    if lo is not None and iv < lo:
        raise ValueError(f"{_where(obj, name)}={iv} must be >= {lo}")
    _set(obj, name, int(iv))
    return int(iv)


def _canon_float(v, where):
    if isinstance(v, bool) or not isinstance(v, numbers.Real):
        raise TypeError(f"{where} must be a real number, got {type(v).__name__}")
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError(f"{where}={fv!r} must be finite")
    return fv + 0.0                   # -0.0 -> 0.0 (repr를 값과 맞춘다)


def _norm_float(obj, name, positive=False, optional=False):
    v = getattr(obj, name)
    if v is None and optional:
        return None
    fv = _canon_float(v, _where(obj, name))
    if positive and not fv > 0.0:
        raise ValueError(f"{_where(obj, name)}={fv!r} must be > 0")
    _set(obj, name, fv)
    return fv


def _norm_float_tuple(obj, name):
    v = getattr(obj, name)
    if type(v) is not tuple:
        raise TypeError(f"{_where(obj, name)} must be a tuple of numbers, got {type(v).__name__}")
    t = tuple(_canon_float(e, f"{_where(obj, name)}[{i}]") for i, e in enumerate(v))
    _set(obj, name, t)
    return t


def _check_static(value, where):
    """정적 인자로 쓸 수 있는 값인지 본다: 원시 값, 튜플, 명세 객체만."""
    t = type(value)
    if value is None or t in (bool, int, str):
        return
    if t is float:
        if not math.isfinite(value):
            raise ValueError(f"{where}={value!r} must be finite")
        return
    if t is tuple:
        for i, e in enumerate(value):
            _check_static(e, f"{where}[{i}]")
        return
    if _REGISTRY.get(t.__name__) is t:
        return
    raise TypeError(f"{where}: {t.__qualname__} is not allowed in a static spec "
                    "(only None, bool, int, float, str, tuple and spec objects)")


# ---------------------------------------------------------------- 공통 바탕

def _stable_hash(self):
    d = hashlib.sha256(repr(self).encode()).digest()
    return int.from_bytes(d[:8], "big", signed=True)


_REPR_SLOT = "_nkidnn_repr"


def _cached_repr(gen_repr):
    """dataclass가 만든 repr을 객체마다 한 번만 만든다(같은 문자열이다: 캐시 키 계약은 그대로). 명세는 frozen이라 값이
    바뀌지 않는다. TorchNeuron eager 호출은 정적 인자를 부를 때마다 str()로 키를 만들어서, 이것이 블록 커널 호출 하나에
    약 15 µs였다(spec_runner_check dispatchcost)."""
    def __repr__(self):
        r = self.__dict__.get(_REPR_SLOT)
        if r is None:
            r = gen_repr(self)
            object.__setattr__(self, _REPR_SLOT, r)
        return r
    __repr__.__wrapped__ = gen_repr
    return __repr__


class _Spec:
    """명세 클래스의 공통 메서드. 하위 클래스는 _static_spec로 장식한다."""

    _NESTED = {}               # 필드 이름 -> 원소로 허용하는 명세 클래스들(튜플 필드)

    def __post_init__(self):
        self._validate()
        for f in dataclasses.fields(self):
            _check_static(getattr(self, f.name), _where(self, f.name))

    def _validate(self):
        raise NotImplementedError

    def key(self):
        """repr의 sha256(16진수). 프로세스와 무관하게 같은 명세면 같다. 기록·목록용."""
        return hashlib.sha256(repr(self).encode()).hexdigest()

    def as_tuple(self):
        """원시 값과 튜플만으로 된 꼴: (클래스 이름, (필드, 값), ...). 중첩 명세도 같은 꼴로."""
        return (type(self).__name__,) + tuple(
            (f.name, _flatten(getattr(self, f.name))) for f in dataclasses.fields(self))


def _flatten(v):
    if isinstance(v, _Spec):
        return v.as_tuple()
    if type(v) is tuple:
        return tuple(_flatten(e) for e in v)
    return v


def _static_spec(cls):
    """frozen dataclass로 만들고 해시를 repr 기반으로 바꾼다. 필드 규칙을 클래스 정의 때 검사한다."""
    for m in ("__repr__", "__eq__", "__hash__"):
        # repr·eq는 dataclass가 만든 것(모든 필드)이어야 한다. 클래스 본문에 두면 dataclass가 덮지 않는다.
        assert m not in cls.__dict__ and all(m not in b.__dict__ for b in cls.__mro__[1:-1]), (
            f"{cls.__name__}: do not define {m}; the dataclass-generated one is the cache-key contract")
    cls = dataclasses.dataclass(frozen=True)(cls)
    for f in dataclasses.fields(cls):
        assert f.repr and f.compare, f"{cls.__name__}.{f.name}: every field must be in repr and eq"
        assert f.name not in _FORBIDDEN_FIELDS, f"{cls.__name__}.{f.name}: nki treats shape+dtype as a tensor"
    cls.__repr__ = _cached_repr(cls.__repr__)
    cls.__hash__ = _stable_hash
    assert cls.__name__ not in _REGISTRY, f"duplicate spec class name {cls.__name__}"
    _REGISTRY[cls.__name__] = cls
    return cls


# ---------------------------------------------------------------- 블록 명세

@_static_spec
class AttnHalf(_Spec):
    """어텐션 계열 절반: 정규화 → 변조 → q·k·v → q·k 정규화·RoPE → 어텐션 → 출력 선형층 → gate → 잔차.

    kind:          "self" / "cross"(q만 블록 안에서, K·V는 프롬프트당 한 번)
    heads, kv_heads, head_dim
    norm, norm_eps:       절반 입구의 정규화. "layer"(평균 빼기) / "rms"
    qk_norm, qk_norm_eps: head별 q·k 정규화. "none" / "rms"(가중치는 실행 중 입력)
    rope:          "none" / "split_half"(interleaved는 호스트 순열로 split-half가 된다)
    qkv_bias, out_bias:   projection bias 유무
    key_mask:      키 마스크 유무(마스크 값은 실행 중 입력, 꼬리 길이는 블록 계획의 정적 값)
    softmax_scale: None이면 커널 기본값 1/sqrt(head_dim)
    fused:         크로스 절반을 융합 커널 하나로 할지
    """

    kind: str
    heads: int
    kv_heads: int
    head_dim: int
    norm: str
    norm_eps: float
    qk_norm: str
    qk_norm_eps: float
    rope: str
    qkv_bias: bool
    out_bias: bool
    key_mask: bool
    softmax_scale: float | None
    fused: bool

    def _validate(self):
        _norm_str(self, "kind", ATTN_KINDS)
        heads = _norm_int(self, "heads", lo=1)
        kv = _norm_int(self, "kv_heads", lo=1)
        dh = _norm_int(self, "head_dim", lo=2)
        _norm_str(self, "norm", NORMS)
        _norm_float(self, "norm_eps", positive=True)
        _norm_str(self, "qk_norm", QK_NORMS)
        _norm_float(self, "qk_norm_eps", positive=True)
        _norm_str(self, "rope", ROPES)
        for b in ("qkv_bias", "out_bias", "key_mask", "fused"):
            _norm_bool(self, b)
        _norm_float(self, "softmax_scale", positive=True, optional=True)
        if kv != heads:
            raise ValueError(f"AttnHalf.kv_heads={kv} must equal heads={heads} (no K/V head sharing yet)")
        if dh > P or dh & (dh - 1):
            raise ValueError(f"AttnHalf.head_dim={dh} must be a power of two in [2, {P}]")
        if (heads * dh) % (2 * P):
            raise ValueError(f"AttnHalf: heads*head_dim={heads * dh} must be a multiple of {2 * P} "
                             f"(F/128 even; with head_dim 128 the head count must be even)")
        if self.fused and self.kind != "cross":
            raise ValueError("AttnHalf.fused is only for kind='cross'")


@_static_spec
class FfnHalf(_Spec):
    """FFN 계열 절반: 정규화 → 변조 → 선형층 → 활성(또는 gate형 활성·곱) → 선형층 → gate → 잔차.

    norm, norm_eps
    hidden:     은닉 크기(128의 배수)
    kind:       "plain"(가지 하나) / "glu"(가지 둘의 곱)
    act:        활성 함수 이름. ACTS 참고
    act_params: 활성 함수 상수의 튜플(SiTU는 (4.0, 25.0) 같은 두 값)
    bias:       선형층 bias 유무
    """

    norm: str
    norm_eps: float
    hidden: int
    kind: str
    act: str
    act_params: tuple
    bias: bool

    def _validate(self):
        _norm_str(self, "norm", NORMS)
        _norm_float(self, "norm_eps", positive=True)
        hidden = _norm_int(self, "hidden", lo=P)
        _norm_str(self, "kind", FFN_KINDS)
        _norm_str(self, "act", ACTS)
        params = _norm_float_tuple(self, "act_params")
        _norm_bool(self, "bias")
        if hidden % P:
            raise ValueError(f"FfnHalf.hidden={hidden} must be a multiple of {P}")
        if self.act in GLU_ONLY_ACTS and self.kind != "glu":
            raise ValueError(f"FfnHalf.act={self.act!r} needs kind='glu'")
        need = ACT_ARITY.get(self.act, 0)
        if len(params) != need:
            raise ValueError(f"FfnHalf.act={self.act!r} takes {need} constants, got {len(params)}")


@_static_spec
class BlockSpec(_Spec):
    """블록 하나. halves의 순서가 곧 실행 순서다.

    dim:      폭 D(128의 배수)
    residual: 잔차 스트림 dtype "bf16" / "fp32". 생성기가 입력 텐서 dtype과 맞는지 본다
    halves:   AttnHalf, FfnHalf의 튜플
    """

    dim: int
    residual: str
    halves: tuple

    _NESTED = {"halves": ("AttnHalf", "FfnHalf")}

    def _validate(self):
        dim = _norm_int(self, "dim", lo=P)
        if dim % P:
            raise ValueError(f"BlockSpec.dim={dim} must be a multiple of {P}")
        _norm_str(self, "residual", RESIDUAL_DTYPES)
        halves = self.halves
        if type(halves) is not tuple:
            raise TypeError(f"BlockSpec.halves must be a tuple, got {type(halves).__name__}")
        if not halves:
            raise ValueError("BlockSpec.halves must not be empty")
        for i, h in enumerate(halves):
            if type(h) not in (AttnHalf, FfnHalf):
                raise TypeError(f"BlockSpec.halves[{i}] must be AttnHalf or FfnHalf, got {type(h).__name__}")


# ---------------------------------------------------------------- 블록 계획(L-T3 계획기가 채운다)

@_static_spec
class StagePlan(_Spec):
    """블록 안 단계 하나(자리만 둔다. 필드는 계획기 태스크에서 바뀔 수 있다).

    half:   이 단계가 속한 BlockSpec.halves의 번호
    kernel: 하위 커널 이름(예: "attn_front_fm", "attention2_fm")
    params: 일정 인자 ((이름, 값), ...). 이름순으로 정렬해 저장한다(같은 인자면 같은 repr)
    """

    half: int
    kernel: str
    params: tuple

    def _validate(self):
        _norm_int(self, "half", lo=0)
        if type(self.kernel) is not str or not self.kernel:
            raise TypeError("StagePlan.kernel must be a non-empty str")
        ps = self.params
        if type(ps) is not tuple:
            raise TypeError(f"StagePlan.params must be a tuple of (name, value), got {type(ps).__name__}")
        for i, kv in enumerate(ps):
            if type(kv) is not tuple or len(kv) != 2 or type(kv[0]) is not str:
                raise TypeError(f"StagePlan.params[{i}] must be a (str, value) pair")
        names = [kv[0] for kv in ps]
        if len(set(names)) != len(names):
            raise ValueError(f"StagePlan.params has duplicate names: {names}")
        _set(self, "params", tuple(sorted(ps, key=lambda kv: kv[0])))


@_static_spec
class BlockPlan(_Spec):
    """블록 계획(자리만 둔다. 계획기 태스크에서 채운다). 블록 명세와 함께 커널에 정적 인자로 넘긴다.

    stages:    StagePlan의 튜플(실행 순서). 셀프 어텐션의 빠른/일반 경로는 그 단계의 params에 둔다
    barriers:  코어 장벽을 둘 단계 경계(그 번호의 단계 뒤). 오름차순
    mask_tail: 키 마스크가 걸릴 수 있는 꼬리 key 수(0이면 없음)
    """

    stages: tuple
    barriers: tuple
    mask_tail: int

    _NESTED = {"stages": ("StagePlan",)}

    def _validate(self):
        if type(self.stages) is not tuple:
            raise TypeError("BlockPlan.stages must be a tuple")
        for i, s in enumerate(self.stages):
            if type(s) is not StagePlan:
                raise TypeError(f"BlockPlan.stages[{i}] must be StagePlan, got {type(s).__name__}")
        if type(self.barriers) is not tuple:
            raise TypeError("BlockPlan.barriers must be a tuple")
        bs = []
        for i, b in enumerate(self.barriers):
            if isinstance(b, bool):
                raise TypeError(f"BlockPlan.barriers[{i}] must be int")
            bs.append(operator.index(b))
        if bs != sorted(set(bs)) or any(b < 0 or b >= max(len(self.stages) - 1, 0) for b in bs):
            raise ValueError(f"BlockPlan.barriers={tuple(bs)} must be ascending, unique, between stages")
        _set(self, "barriers", tuple(int(b) for b in bs))
        _norm_int(self, "mask_tail", lo=0)


# ---------------------------------------------------------------- 튜플 꼴에서 되돌리기

def from_tuple(t):
    """as_tuple()의 역. 꼴이 맞지 않으면 ValueError/TypeError."""
    if type(t) is not tuple or not t or type(t[0]) is not str:
        raise ValueError(f"not a spec tuple: {t!r}")
    cls = _REGISTRY.get(t[0])
    if cls is None:
        raise ValueError(f"unknown spec class {t[0]!r}")
    names = [f.name for f in dataclasses.fields(cls)]
    items = t[1:]
    if len(items) != len(names) or any(type(kv) is not tuple or len(kv) != 2 for kv in items):
        raise ValueError(f"{t[0]}: expected {len(names)} (field, value) pairs")
    got = [kv[0] for kv in items]
    if got != names:
        raise ValueError(f"{t[0]}: fields {got} != {names}")
    kwargs = {}
    for name, v in items:
        allowed = cls._NESTED.get(name)
        if allowed is not None:
            if type(v) is not tuple:
                raise ValueError(f"{t[0]}.{name}: expected a tuple of spec tuples")
            elems = []
            for e in v:
                if type(e) is not tuple or not e or e[0] not in allowed:
                    raise ValueError(f"{t[0]}.{name}: element must be one of {allowed}")
                elems.append(from_tuple(e))
            v = tuple(elems)
        kwargs[name] = v
    return cls(**kwargs)


def spec_classes():
    """등록된 명세 클래스(이름 -> 클래스)."""
    return dict(_REGISTRY)
