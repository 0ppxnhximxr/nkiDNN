"""명세 기반 블록 생성기: 블록 명세(BlockSpec)와 블록 계획(BlockPlan)을 정적 인자로 받아 절반 커널을 차례로 부른다.

    block_gen_fm(x_T, spec, plan, rope_T=..., h0_s1p=..., ..., h2_w2=...) -> x_T와 같은 dtype의 [D, B*L]

`dit_block_fused_fm`(block.py)과 같은 방식이다: 이 커널 안에서 부른 @nki.jit 커널은 인라인되어 NEFF 하나가
되고, 중간값(q, k, v, 어텐션 출력, 절반 사이 잔차)은 HBM에 둔다. 다른 점은 블록 구성(절반의 순서와 종류,
정규화 종류와 eps, RoPE, 활성 함수)과 단계 일정(커널 인자, 장벽 위치, 어텐션 상수)을 코드가 아니라 인자로
받는다는 것이다. 설정은 spec·plan 인자에서만 읽는다(전역이나 클로저에서 읽으면 캐시 키에 들어가지 않아 다른
명세의 커널을 받는다. L-T1 칩 탐침에서 실증). 명세·계획은 frozen dataclass라 repr이 nki의 캐시 키가 된다.

단계(stage)는 절반마다 정해진 커널의 열이다(expected_stages):

    AttnHalf self              attn_front_fm(q, k, v) -> attention2_fm -> attn_back_fm
    AttnHalf cross, fused      cross_half_fm
    AttnHalf cross, 비융합     attn_front_fm(q만) -> attention2_fm(프롬프트 K/V) -> attn_back_fm
    FfnHalf plain              ffn_half_fm
    FfnHalf glu                ffn_glu_fm(gate형 FFN 커널. 아직 없다: NotImplementedError)

계획의 StagePlan.params는 그 커널에 키워드 인자로 그대로 넘긴다(tok_block 같은 일정 인자, attention2_fm의
score_max). 생성기가 명세에서 정하는 인자(head_dim, eps, norm_eps, x_norm, act, softmax_scale, heads)는
params에 둘 수 없다.

장벽: LNC 2에서는 두 물리 코어가 프로그램을 나눠 실행하는데, 커널마다 나누는 축이 다르다. 앞단·뒷단·크로스
절반·FFN은 토큰 구간(코어 c가 [c*per_core, (c+1)*per_core), per_core = ceil(ceil(T/2)/64)*64로 모두 같은 식),
어텐션은 head다(SPLIT). 나누는 축이 바뀌는 단계 경계에서는 한 코어가 다른 코어가 쓴 HBM을 읽으므로
nki.lnc.core_barrier가 있어야 한다(없으면 출력이 틀어진다: CLAUDE.md의 17% 사례). plan.barriers는 장벽을 둘
단계 경계(그 번호의 단계 뒤)이고, 축이 바뀌는 경계를 모두 포함해야 한다(아니면 ValueError). 축이 같은 경계의
장벽은 더 둘 수 있다(block.py는 모든 경계에 둔다). 장벽은 경계 단계의 출력 텐서마다 하나씩 낸다. LNC 1이면
장벽을 내지 않는다(LNC 1에서 core_barrier는 오류다).

장벽이 빠지면 생기는 것은 경쟁이라 일정에 따라 드러나기도 숨기도 한다(칩, Anima 블록, 배치 1, LNC 2, nki.execute):
장벽을 모두 빼면 출력 원소의 46%가 달랐다(L=4096, bf16 잔차). 앞단 뒤 장벽 하나만 빼면 토큰이 두 코어에 고르게 나뉘는
L=4096에서는 같은 바이트가 나왔고, 코어 0이 64토큰을 더 맡는 L=4160(fp32 잔차)에서는 원소의 99.8%가 달랐다. 그래서
출력 대조에 기대지 않고 check_plan이 축이 바뀌는 경계의 장벽을 강제한다. 축이 같은 경계(뒷단 -> 크로스 -> FFN)의
장벽을 빼도 같은 바이트가 나오는 것은 토큰 구간 식이 같아서다(코어마다 자기가 쓴 토큰만 읽는다).

텐서 자리(절반 번호 i = 0, 1, 2. 그 절반 종류가 쓰는 것만 준다. 나머지는 None. 빠졌거나 남는 자리는 ValueError:
check_slots):

    h{i}_s1p, h{i}_shift, h{i}_gate  변조 (1+scale), shift, gate [B, D] fp32. B(샘플 수)는 s1p의 행 수다
    셀프·크로스(비융합) 어텐션:
        h{i}_wq, h{i}_wk   attn_tile_qk_weight(q_proj/k_proj.weight, head_dim) (크로스는 wq만)
        h{i}_wv            attn_tile_v_weight_tm(v_proj.weight) (셀프만)
        h{i}_qn, h{i}_kn   q/k head별 RMSNorm 가중치 [head_dim] fp32 (qk_norm="rms"일 때)
        h{i}_wo            attn_tile_weight(output_proj.weight)
        rope_T             attn_rope_table_fm 표 [2, head_dim/2, L] fp32 (rope="split_half"인 셀프 절반이 같이 쓴다)
    크로스(융합): h{i}_wq, h{i}_wo = cross_tile_weight(...), h{i}_qn, h{i}_kT [B*F, N], h{i}_v [N, B*F],
        h{i}_cb = cross_score_bias(C) [1] fp32
    크로스(비융합): h{i}_kT, h{i}_v (위와 같은 배치), attention2_fm 상수는 params의 score_max
    FFN(plain): h{i}_w1, h{i}_w2 = ffn_tile_weight(layer1/layer2.weight)

아직 커널이 없는 명세 값(qkv_bias, out_bias, key_mask, FFN bias, glu)은 NotImplementedError다.
"""

import nki
import nki.language as nl
import nki.lnc as lnc

from nkidnn.kernels.attention2 import attention2_fm
from nkidnn.kernels.attn_proj import attn_back_fm, attn_front_fm
from nkidnn.kernels.cross_half import cross_half_fm
from nkidnn.kernels.ffn import ffn_half_fm
from nkidnn.spec.blockspec import AttnHalf, BlockPlan, BlockSpec, FfnHalf, StagePlan

MAX_HALVES = 3
SLOT_NAMES = ("s1p", "shift", "gate", "wq", "wk", "wv", "qn", "kn", "wo", "kT", "v", "cb", "w1", "w2")

# 단계 커널이 LNC 코어 사이에 일을 나누는 축
SPLIT = {
    "attn_front_fm": "token",
    "attention2_fm": "head",
    "attn_back_fm": "token",
    "cross_half_fm": "token",
    "ffn_half_fm": "token",
    "ffn_glu_fm": "token",
}

# 생성기가 명세에서 정하는 인자: 계획의 params에 둘 수 없다
RESERVED_PARAMS = ("head_dim", "eps", "norm_eps", "x_norm", "act", "softmax_scale", "heads")

_ATTN_STAGES = ("attn_front_fm", "attention2_fm", "attn_back_fm")


# ---------------------------------------------------------------- 호스트에서도 쓰는 도우미(nki 추적과 무관)

def half_stages(h):
    """절반 하나의 단계 커널 이름들."""
    if type(h) is AttnHalf:
        if h.kind == "cross" and h.fused:
            return ("cross_half_fm",)
        return _ATTN_STAGES
    if type(h) is FfnHalf:
        return ("ffn_glu_fm",) if h.kind == "glu" else ("ffn_half_fm",)
    raise TypeError(f"unknown half {type(h).__name__}")


def expected_stages(spec):
    """명세가 정하는 단계 열: [(절반 번호, 커널 이름)]."""
    return [(i, k) for i, h in enumerate(spec.halves) for k in half_stages(h)]


def split_changes(kernels):
    """나누는 축이 바뀌는 단계 경계(그 번호의 단계 뒤): 장벽이 꼭 있어야 하는 곳."""
    return tuple(i for i in range(len(kernels) - 1) if SPLIT[kernels[i]] != SPLIT[kernels[i + 1]])


def check_plan(spec, plan):
    """계획이 명세와 맞는지 본다. 어기면 ValueError/TypeError. 장벽은 LNC 2 기준(축이 바뀌는 경계를 모두 포함)."""
    if type(spec) is not BlockSpec:
        raise TypeError(f"spec must be BlockSpec, got {type(spec).__name__}")
    if type(plan) is not BlockPlan:
        raise TypeError(f"plan must be BlockPlan, got {type(plan).__name__}")
    if len(spec.halves) > MAX_HALVES:
        raise ValueError(f"block_gen_fm has tensor slots for {MAX_HALVES} halves, spec has {len(spec.halves)}")
    want = expected_stages(spec)
    got = [(s.half, s.kernel) for s in plan.stages]
    if got != want:
        raise ValueError(f"plan stages {got} do not match the spec's stages {want}")
    for i, s in enumerate(plan.stages):
        bad = [k for k, _ in s.params if k in RESERVED_PARAMS]
        if bad:
            raise ValueError(f"stage {i} ({s.kernel}): params {bad} are set from the spec")
    need = split_changes([s.kernel for s in plan.stages])
    missing = [b for b in need if b not in plan.barriers]
    if missing:
        raise ValueError(f"plan.barriers {plan.barriers} misses split-axis changes after stages {missing}")


def simple_plan(spec, score_max=None, barriers="split", params=None, mask_tail=0):
    """일정 인자를 커널 기본값으로 둔 계획. 계획기(nkidnn/spec/planner.py)가 생기기 전의 기본형.

    score_max: attention2_fm 상수. float 하나(모든 어텐션 단계), {절반 번호: float 또는 None}, 또는 None(일반 경로).
    barriers:  "split"(축이 바뀌는 경계만) 또는 "all"(모든 경계, block.py와 같다).
    params:    {(절반 번호, 커널 이름): {이름: 값}} 추가 일정 인자.
    """
    stages = []
    for half, kernel in expected_stages(spec):
        kw = dict((params or {}).get((half, kernel), {}))
        if kernel == "attention2_fm":
            c = score_max.get(half) if isinstance(score_max, dict) else score_max
            if c is not None:
                kw["score_max"] = float(c)
        stages.append(StagePlan(half=half, kernel=kernel, params=tuple(kw.items())))
    kernels = [s.kernel for s in stages]
    if barriers == "split":
        bar = split_changes(kernels)
    elif barriers == "all":
        bar = tuple(range(len(stages) - 1))
    else:
        raise ValueError(f"barriers must be 'split' or 'all', got {barriers!r}")
    return BlockPlan(stages=tuple(stages), barriers=bar, mask_tail=mask_tail)


def half_slots(h):
    """절반 하나가 쓰는 텐서 자리(SLOT_NAMES의 부분집합)."""
    mod = ("s1p", "shift", "gate")
    if type(h) is AttnHalf:
        qk = ("qn",) if h.qk_norm == "rms" else ()
        if h.kind == "self":
            return mod + ("wq", "wk", "wv", "wo") + qk + (("kn",) if h.qk_norm == "rms" else ())
        if h.fused:
            return mod + ("wq", "wo", "kT", "v", "cb") + qk
        return mod + ("wq", "wo", "kT", "v") + qk
    if type(h) is FfnHalf:
        return mod + ("w1", "w2")
    raise TypeError(f"unknown half {type(h).__name__}")


def check_slots(spec, given, rope_given):
    """준 텐서 자리가 명세와 맞는지: 절반이 쓰는 자리는 모두 있고, 쓰지 않는 자리는 비어 있어야 한다(배선 실수를 잡는다).

    given: {(절반 번호, 자리 이름)} 텐서를 준 자리. rope_given: rope_T를 줬는지.
    """
    want = {(i, n) for i, h in enumerate(spec.halves) for n in half_slots(h)}
    missing = sorted(want - given)
    extra = sorted(given - want)
    if missing:
        raise ValueError(f"block_gen_fm: missing tensors for the spec: {[f'h{i}_{n}' for i, n in missing]}")
    if extra:
        raise ValueError(f"block_gen_fm: tensors the spec does not use: {[f'h{i}_{n}' for i, n in extra]}")
    need_rope = any(type(h) is AttnHalf and h.kind == "self" and h.rope == "split_half" for h in spec.halves)
    if need_rope != rope_given:
        raise ValueError(f"block_gen_fm: rope_T {'missing' if need_rope else 'given but unused'}")


def _one(t):
    return t[0] if isinstance(t, (tuple, list)) else t


def _unsupported(h):
    """아직 커널이 없는 명세 값."""
    if type(h) is AttnHalf:
        if h.qkv_bias or h.out_bias:
            return "attention projection bias (attn_front_fm/attn_back_fm have no bias input yet)"
        if h.key_mask:
            return "key mask (attention2_fm mask, K2-T2)"
    if type(h) is FfnHalf:
        if h.kind == "glu":
            return "gate-type FFN kernel ffn_glu_fm (K3-T2)"
        if h.bias:
            return "FFN bias in the block generator"
    return None


# ---------------------------------------------------------------- 생성기

@nki.jit
def block_gen_fm(x_T, spec, plan, rope_T=None,
                 h0_s1p=None, h0_shift=None, h0_gate=None, h0_wq=None, h0_wk=None, h0_wv=None, h0_qn=None,
                 h0_kn=None, h0_wo=None, h0_kT=None, h0_v=None, h0_cb=None, h0_w1=None, h0_w2=None,
                 h1_s1p=None, h1_shift=None, h1_gate=None, h1_wq=None, h1_wk=None, h1_wv=None, h1_qn=None,
                 h1_kn=None, h1_wo=None, h1_kT=None, h1_v=None, h1_cb=None, h1_w1=None, h1_w2=None,
                 h2_s1p=None, h2_shift=None, h2_gate=None, h2_wq=None, h2_wk=None, h2_wv=None, h2_qn=None,
                 h2_kn=None, h2_wo=None, h2_kT=None, h2_v=None, h2_cb=None, h2_w1=None, h2_w2=None):
    """블록 하나. x_T [D, B*L](bf16 또는 fp32, spec.residual과 같아야 한다) -> 같은 모양·dtype. 모듈 설명 참고."""
    args = dict(locals())
    check_plan(spec, plan)
    for h in spec.halves:
        why = _unsupported(h)
        if why is not None:
            raise NotImplementedError(f"block_gen_fm: {why} is not supported yet")
    D, T = x_T.shape
    assert D == spec.dim, f"x_T has {D} features, spec.dim = {spec.dim}"
    want = nl.float32 if spec.residual == "fp32" else nl.bfloat16
    assert x_T.dtype == want, f"x_T dtype {x_T.dtype} does not match spec.residual={spec.residual!r}"
    slots = [{n: args[f"h{i}_{n}"] for n in SLOT_NAMES} for i in range(MAX_HALVES)]
    check_slots(spec, {(i, n) for i in range(MAX_HALVES) for n in SLOT_NAMES if slots[i][n] is not None},
                rope_T is not None)

    barriers = plan.barriers if nl.num_programs() > 1 else ()
    x = x_T
    q = k = v = o = None
    for si, st in enumerate(plan.stages):
        h = spec.halves[st.half]
        s = slots[st.half]
        kw = dict(st.params)
        if st.kernel == "attn_front_fm":
            qn = s["qn"] if h.qk_norm == "rms" else None
            kn = s["kn"] if h.qk_norm == "rms" else None
            if h.kind == "self":
                rope = rope_T if h.rope == "split_half" else None
                q, k, v = attn_front_fm(x, s["s1p"], s["shift"], s["wq"], s["wk"], s["wv"], qn, kn, rope,
                                        head_dim=h.head_dim, eps=h.norm_eps, norm_eps=h.qk_norm_eps,
                                        x_norm=h.norm, **kw)
                outs = (q, k, v)
            else:
                assert h.rope == "none", "cross attention with RoPE is not supported"
                q = _one(attn_front_fm(x, s["s1p"], s["shift"], wq_t=s["wq"], q_norm_w=qn, head_dim=h.head_dim,
                                       eps=h.norm_eps, norm_eps=h.qk_norm_eps, x_norm=h.norm, **kw))
                k, v = s["kT"], s["v"]
                outs = (q,)
        elif st.kernel == "attention2_fm":
            if h.softmax_scale is not None:
                kw["softmax_scale"] = h.softmax_scale
            B = s["s1p"].shape[0]
            o = attention2_fm(q, k, v, B * h.heads, **kw)
            outs = (o,)
        elif st.kernel == "attn_back_fm":
            x = attn_back_fm(x, o, s["gate"], s["wo"], **kw)
            outs = (x,)
        elif st.kernel == "cross_half_fm":
            qn = s["qn"] if h.qk_norm == "rms" else None
            assert qn is not None, "cross_half_fm needs the q RMSNorm weight (qk_norm='rms')"
            if h.softmax_scale is not None:
                kw["softmax_scale"] = h.softmax_scale
            x = cross_half_fm(x, s["s1p"], s["shift"], s["gate"], s["wq"], qn, s["wo"], s["kT"], s["v"], s["cb"],
                              head_dim=h.head_dim, eps=h.norm_eps, norm_eps=h.qk_norm_eps, x_norm=h.norm, **kw)
            outs = (x,)
        elif st.kernel == "ffn_half_fm":
            x = ffn_half_fm(x, s["s1p"], s["shift"], s["gate"], s["w1"], s["w2"], act=h.act, eps=h.norm_eps,
                            x_norm=h.norm, **kw)
            outs = (x,)
        else:
            raise NotImplementedError(f"block_gen_fm: stage kernel {st.kernel}")
        if si in barriers:
            for t in outs:
                lnc.core_barrier(t, (0, 1))
    return x
