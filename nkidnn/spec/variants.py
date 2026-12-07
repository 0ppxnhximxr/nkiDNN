"""검증용 도구: 명세에서 필드 하나만 바꾼 변형을 만든다.

캐시 키가 필드마다 갈리는지(다른 명세가 같은 커널을 받지 않는지) 보는 시험에 쓴다
(`scripts/spec_selftest.py`, `scripts/remote/spec_static_arg_probe.py`). 커널 코드는 이 모듈을 쓰지 않는다.
"""

import dataclasses

from nkidnn.spec.blockspec import (
    ACTS,
    ATTN_KINDS,
    FFN_KINDS,
    NORMS,
    QK_NORMS,
    RESIDUAL_DTYPES,
    ROPES,
    BlockSpec,
)

_CHOICES = {
    "residual": RESIDUAL_DTYPES, "norm": NORMS, "qk_norm": QK_NORMS, "rope": ROPES, "act": ACTS,
}


def _candidates(obj, name, v):
    """필드 하나의 다른 값 후보(앞에서부터 시도한다)."""
    cls = type(obj).__name__
    if name == "kind":
        return [a for a in (ATTN_KINDS if cls == "AttnHalf" else FFN_KINDS) if a != v]
    if name in _CHOICES:
        return [a for a in _CHOICES[name] if a != v]
    if type(v) is bool:
        return [not v]
    if name in ("dim", "hidden"):
        return [v + 128, v * 2]
    if name in ("heads", "kv_heads"):
        return [v + 2, v + 1, v * 2]
    if name == "head_dim":
        return [v // 2 if v > 2 else 4, 64, 128]
    if name in ("norm_eps", "qk_norm_eps"):
        return [v * 10.0]
    if name == "softmax_scale":
        return [0.125] if v is None else [None, v * 2.0]
    if name == "act_params":
        return [tuple(p + 1.0 for p in v), v + (1.0,), v[:-1]] if v else [(1.0,)]
    if name in ("half", "mask_tail"):
        return [v + 1]
    if name == "kernel":
        return [v + "_x"]
    if name == "params":
        return [v + (("_extra", 1),)] if v else [(("_extra", 1),)]
    if name == "barriers":
        return [v[:-1]] if v else []
    if name == "stages":
        return [v[:-1]] if v else []
    if name == "halves":
        out = []
        if len(v) > 1:
            out.append(v[:-1])
            if v[::-1] != v:
                out.append(v[::-1])
        out.append(v + (v[-1],))
        return out
    raise KeyError(f"no variant rule for {cls}.{name}")


# 혼자서는 바꿀 수 없는 필드(검사 규칙으로 묶임): 혼자 바꾼 후보가 모두 걸리면 짝과 같은 값으로 같이 바꾼다.
# kv_heads == heads(판정 9 전까지)
_COUPLED = {"heads": ("kv_heads",), "kv_heads": ("heads",)}


def _replace_first_valid(obj, name):
    """필드 name만 바꾼 유효한 변형 하나 -> (변형, 같이 바꾼 필드 튜플, 예외).

    모든 후보가 검사에서 걸리면 짝 필드(_COUPLED)를 같은 값으로 같이 바꿔 본다. 그래도 안 되면
    (None, (), 마지막 예외).
    """
    v = getattr(obj, name)
    err = None
    names = {f.name for f in dataclasses.fields(obj)}
    tries = [((), {})]
    coupled = tuple(n for n in _COUPLED.get(name, ()) if n in names)
    if coupled:
        tries.append((coupled, None))
    for extra, _ in tries:
        for cand in _candidates(obj, name, v):
            kw = {name: cand}
            kw.update({n: cand for n in extra})
            try:
                new = dataclasses.replace(obj, **kw)
            except (TypeError, ValueError) as e:
                err = e
                continue
            if new != obj:
                return new, extra, None
    return None, (), err or ValueError("no candidate")


def _label(name, extra):
    return name + "".join(f"+{n}" for n in extra)


def one_field_variants(spec):
    """[(경로, 변형 또는 None, 예외 또는 None)]. 경로는 "halves[1].norm_eps" 꼴.

    BlockSpec이면 맨 위 필드와 각 절반의 필드를 하나씩 바꾼다(절반을 바꾼 변형은 그 절반만 다르다).
    검사 규칙으로 묶인 필드는 짝과 같이 바꾸고 경로에 "+짝"을 붙인다(예: "halves[0].heads+kv_heads").
    """
    out = []
    for f in dataclasses.fields(spec):
        new, extra, err = _replace_first_valid(spec, f.name)
        out.append((_label(f.name, extra), new, err))
    if isinstance(spec, BlockSpec):
        for i, h in enumerate(spec.halves):
            for f in dataclasses.fields(h):
                nh, extra, err = _replace_first_valid(h, f.name)
                new = None
                if nh is not None:
                    halves = spec.halves[:i] + (nh,) + spec.halves[i + 1:]
                    try:
                        new = dataclasses.replace(spec, halves=halves)
                    except (TypeError, ValueError) as e:
                        new, err = None, e
                out.append((f"halves[{i}].{_label(f.name, extra)}", new, err))
    return out
