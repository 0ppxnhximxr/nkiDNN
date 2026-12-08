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
score_max). 커널마다 허용 목록(ALLOWED_PARAMS)의 일정 인자만 둘 수 있다: 단계 사이의 배치나 dtype을 바꾸는 인자
(layout, o_layout, out_dtype 등)와 생성기가 명세에서 정하는 인자(head_dim, eps, norm_eps, x_norm, act, softmax_scale,
heads)는 거부한다. 텐서 모양은 명세와 대조한다(check_shapes). 블록 출력의 dtype은 spec.residual과 같다(assert).

장벽: LNC 2에서는 두 물리 코어가 프로그램을 나눠 실행하는데, 단계마다 나누는 방법이 다르다(stage_split: 앞단·뒷단·
크로스 절반·FFN은 split.core_token_range가 정하는 토큰 구간, 어텐션은 (head, query 블록) 단위 구간). 이웃한 두 단계의
분할이 다르거나 하나라도 모르면 한 코어가 다른 코어가 쓴 HBM을 읽을 수 있으므로 nki.lnc.core_barrier가 있어야 한다.
plan.barriers는 장벽을 둘 단계 경계(그 번호의 단계 뒤)이고, 그런 경계를 모두 포함해야 한다(check_plan, 그리고 추적 때 실제
T와 코어 수로 한 번 더. 아니면 ValueError). 분할이 같다고 확인된 경계의 장벽은 생략할 수 있다(block.py는 모든 경계에
둔다). 장벽은 경계 단계의 출력 텐서마다 하나씩 낸다. LNC 1이면 장벽을 내지 않는다(LNC 1에서 core_barrier는 오류다).

장벽이 빠지면 생기는 것은 경쟁이라 칩 출력으로는 드러나기도 숨기도 한다(앞 호출이 HBM에 남긴 값이 가린다. 칩에서 장벽을
모두 뺀 변형이 L=4096 bf16에서는 원소의 46%가 달랐지만 리뷰의 L=320 fp32에서는 세 번 모두 같은 바이트였다). 그래서 출력
대조에 기대지 않는다: check_plan이 분할 규칙으로 장벽을 강제하고, 컴파일 시점 코어 장벽 검사기(barrier_check,
kernel.enable_core_barrier_checker)가 최종 안전망이다. 명세 기반 실행기는 처음 만드는 블록 커널마다 검사기를 한 번 통과시킨다
(ensure_barrier_checked: 커널 구성마다 한 번, 통과 기록은 디스크에 남는다). 장벽을 뺀 변이가 검사기에서 NCC_IXLB034로 걸리는
것을 scripts/remote/spec_block_check.py barrier-check가 확인한다.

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
    FFN(glu, ffn_glu_fm): h{i}_w1 = glu_tile_weight(w_up, w_gate) [2H/128, 128, D/128, 128], h{i}_w2 =
        ffn_tile_weight(w_down) (ffn_glu.glu_kernel_args의 w_ug_t, w_d_t). bias=True면 h{i}_bu, h{i}_bg [H],
        h{i}_bd [D] fp32(b_u, b_g, b_d). 변조가 없는 블록(텍스트 블록 등)은 h{i}_shift, h{i}_gate를 None으로 둔다(이
        절반 종류에서만 선택 자리). 활성: 명세 act "situ"(act_params 둘) -> situ, "silu" -> swiglu. 정규화 "rms"/"layer".

키 마스크(셀프 어텐션 절반의 key_mask=True): key_mask [B, L] fp32(1 유효, 0 채움, 실행 중 값)를 블록 인자로 받고, 같은
값과 계획의 mask_tail(샘플당 꼬리 key 수, 0이면 L)을 그 절반의 attn_front_fm(채운 토큰의 k·v를 0으로)과
attention2_fm(분모 열에서 뺀다)에 넘긴다. 마스크 계약(값 0/1, 꼬리 밖 모두 1, 샘플마다 유효 키 1개 이상, 꼬리 128타일
이하)은 마스크를 만드는 쪽이 지키고 check_key_mask로 호스트에서 확인한다. key_mask=None이면 두 커널에 아무것도 더 넘기지
않는다(마스크 이전과 같은 IR).

아직 커널이 없는 명세 값(qkv_bias, out_bias, 크로스 어텐션의 key_mask, plain FFN의 bias, silu·situ 밖의 gate형 활성)은
NotImplementedError다.
"""

import nki
import nki.language as nl
import nki.lnc as lnc

from nkidnn.kernels.attention2 import attention2_fm
from nkidnn.kernels.attn_proj import attn_back_fm, attn_front_fm
from nkidnn.kernels.cross_half import cross_half_fm
from nkidnn.kernels.ffn import ffn_half_fm
from nkidnn.kernels.ffn_glu import ffn_glu_fm, glu_split
from nkidnn.kernels.split import core_token_ranges
from nkidnn.spec.blockspec import AttnHalf, BlockPlan, BlockSpec, FfnHalf, StagePlan

MAX_HALVES = 3
SLOT_NAMES = ("s1p", "shift", "gate", "wq", "wk", "wv", "qn", "kn", "wo", "kT", "v", "cb", "w1", "w2", "bu", "bg",
              "bd")

# 단계 커널이 LNC 코어 사이에 일을 나누는 방법(stage_split). 이웃한 두 단계의 값이 같으면(그리고 None이 아니면) 뒤
# 단계의 각 코어는 앞 단계가 같은 코어에서 쓴 HBM만 읽으므로 장벽이 필요 없다. 다르거나 모르면 장벽을 둔다.
# 토큰 커널 넷은 코어 경계를 모두 split.core_token_range(T, nl.num_programs(), nl.program_id(0))로 정한다(K1-T5).
# 그래서 분할은 그 함수가 주는 구간(core_token_ranges)이고, T를 모를 때도 같은 함수라는 표시로 서로 같다. 일정 인자
# (tok_block, first_block 등)는 이 분할을 바꾸지 않는다(블록은 코어 구간 안에서 나뉜다). attention2_fm은 (샘플·head,
# query 블록) unit의 연속 구간을 코어마다 준다(토큰 구간과 다른 축).
# 토큰이 아닌 축을 나누는 커널은 이 함수 밖이다: ffn_glu_fm(gate형 FFN)은 ffn_glu.glu_split이 정한다. 토큰이 512를
# 넘으면 "tokens"(core_token_ranges, 토큰 커널과 같은 경계), 512 이하면 "hidden": 코어마다 모든 토큰을 읽어 정규화하고
# 은닉 타일 절반의 부분합을 HBM으로 바꾼 뒤 자기 몫 출력 특징 타일만 쓴다(입력도 출력도 토큰 구간과 다르다).
# 그래서 ffn_glu_fm의 분할은 토큰 수(와 D, H, 코어 수)를 알아야 정해진다. 모르면 None(앞뒤 장벽).
TOKEN_KERNELS = ("attn_front_fm", "attn_back_fm", "cross_half_fm", "ffn_half_fm")
TOKEN_SPLIT = ("token", "split.core_token_ranges")
HEAD_UNIT_SPLIT = ("head_qblock", "contiguous range of (sample*head, query block) units per core")
GLU_HIDDEN_SPLIT = ("glu_hidden", "every core reads all tokens; core c writes output feature tiles [c*D/n, (c+1)*D/n)")

# 생성기가 명세에서 정하는 인자: 계획의 params에 둘 수 없다
RESERVED_PARAMS = ("head_dim", "eps", "norm_eps", "x_norm", "act", "softmax_scale", "heads", "act_params", "norm",
                   "key_mask", "mask_tail")

# 계획(StagePlan.params)이 커널에 넘길 수 있는 일정 인자. 단계 사이의 배치나 dtype을 바꾸는 인자(layout, v_layout,
# o_layout, out_dtype, pin_plan, check 등)와 명세에서 정하는 인자는 없다. 여기 없는 이름은 check_plan이 거부한다.
ALLOWED_PARAMS = {
    "attn_front_fm": ("tok_block", "first_block", "w_ring", "x_dma_split", "ln_presum", "ln_keep_d", "rsqrt_engine",
                      "store_dma", "w_dma", "store_merge", "qk_stat", "ln_sum_on_pe", "ln_presum_engine", "ln_spread",
                      "psum_ring", "v_last", "qk_defer", "qk_store", "x_dma"),
    "attention2_fm": ("score_max", "q_block", "seg_tiles", "kblock", "gp_cols", "egroup", "exp_lag", "gp_lag",
                      "mm2_cap", "n_kv", "chunk_q", "kv_chunk", "n_pg", "copy_lag", "gp_batch", "kv_first",
                      "seg_barrier", "v_dma0", "tail_te", "k_first", "direct_norm", "oaug_pack", "te_tr", "tr_defer",
                      "n_oaug", "norm_gp"),
    "attn_back_fm": ("tok_block", "first_block", "w_ring", "o_dma_split", "x_dma", "out_dma"),
    "cross_half_fm": ("tok_block", "first_block", "w_ring", "keep_d", "n_hn", "x_dma_split", "no_reorder",
                      "epi_engine", "io_dma", "w_dma", "x_dma", "x0_dma", "kv_dma", "out_dma", "x32_load",
                      "x32_load_frac", "x32_a_shift", "v_dma", "vec_dma", "ln0_affine", "v_stage", "rms_rstd",
                      "ln_rstd", "ln_sum_pe", "ln1_pe", "defer_last_o", "rms_lag", "apply_lag", "epi_lag",
                      "evac_lag", "xr_ahead", "ln_a_frac", "ln_b_frac", "io_slots", "xr_early", "xr_first"),
    "ffn_half_fm": ("tok_block", "w_ring", "w_dma", "mod_dma", "ln_keep_d", "x_dma_split", "ln_presum",
                    "ln_first_fp32", "x_dma", "io_dma"),
    # split(코어 분할), plan(계획 통째), out_dtype, xch_barrier(검증 전용)는 둘 수 없다
    "ffn_glu_fm": ("tok_block", "ln_chunk", "w_ring", "ln_keep_d", "x_bufs", "w_dma", "mod_dma", "x_dma_split",
                   "ln_presum", "ln_first_fp32", "ln_first_fold", "x_dma", "io_dma", "w_chunk", "phase_stride"),
}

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


def stage_split(kernel, params=(), n_tokens=None, n_cores=None, dims=None):
    """단계가 실제로 쓰는 분할. 토큰 커널: n_tokens·n_cores를 주면 ("token", split.core_token_ranges(n_tokens,
    n_cores)), 아니면 TOKEN_SPLIT(같은 함수라는 표시). attention2_fm: HEAD_UNIT_SPLIT. ffn_glu_fm: n_tokens·n_cores와
    dims=(D, H)를 알면 glu_split이 고른 것(tokens면 토큰 커널과 같은 구간, hidden이면 GLU_HIDDEN_SPLIT), 모르면 None.
    params는 지금 분할을 바꾸지 않는다(ffn_glu_fm의 split 인자는 계획에 둘 수 없다)."""
    if kernel in TOKEN_KERNELS:
        if n_tokens is None:
            return TOKEN_SPLIT
        return ("token", tuple(core_token_ranges(n_tokens, n_cores)))
    if kernel == "attention2_fm":
        return HEAD_UNIT_SPLIT
    if kernel == "ffn_glu_fm" and n_tokens is not None and dims is not None:
        if glu_split(int(n_tokens), int(dims[0]), int(dims[1]), int(n_cores)) == "tokens":
            return ("token", tuple(core_token_ranges(n_tokens, n_cores)))
        return GLU_HIDDEN_SPLIT
    return None


def split_changes(stages, n_tokens=None, n_cores=None, spec=None):
    """장벽이 꼭 있어야 하는 단계 경계(그 번호의 단계 뒤): 이웃한 두 단계의 분할이 다르거나 하나라도 모를 때.

    stages: StagePlan들 또는 커널 이름들. n_tokens(모든 샘플의 토큰 수 T), n_cores: 주면 실제 구간으로 비교한다.
    spec: StagePlan의 절반에서 ffn_glu_fm의 (D, H)를 읽는다."""
    def one(s):
        if not isinstance(s, StagePlan):
            return stage_split(s, (), n_tokens, n_cores)
        dims = None
        if spec is not None and s.kernel == "ffn_glu_fm":
            dims = (spec.dim, spec.halves[s.half].hidden)
        return stage_split(s.kernel, s.params, n_tokens, n_cores, dims)
    splits = [one(s) for s in stages]
    return tuple(i for i in range(len(splits) - 1)
                 if splits[i] is None or splits[i + 1] is None or splits[i] != splits[i + 1])


def check_plan(spec, plan, n_tokens=None, n_cores=None, barriers=True):
    """계획이 명세와 맞는지 본다. 어기면 ValueError/TypeError. 장벽은 분할이 바뀌거나 모르는 경계를 모두 포함해야
    한다(n_tokens, n_cores를 주면 그 형상의 실제 분할로, 아니면 형상과 무관하게 정해지는 것과 모르는 것으로)."""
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
        allowed = ALLOWED_PARAMS.get(s.kernel, ())
        bad = [k for k, _ in s.params if k not in allowed]
        if bad:
            raise ValueError(f"stage {i} ({s.kernel}): params {bad} are not schedule parameters the plan may set "
                             f"(allowed: {allowed})")
    need = split_changes(plan.stages, n_tokens, n_cores, spec) if barriers else ()
    missing = [b for b in need if b not in plan.barriers]
    if missing:
        raise ValueError(f"plan.barriers {plan.barriers} misses split-axis changes after stages {missing}"
                         + (f" (T={n_tokens}, {n_cores} cores)" if n_tokens is not None else ""))


# 실수(float)여야 하는 일정 인자. 정수로 줘도 float로 바꿔 같은 값이 같은 repr(같은 캐시 키)이 되게 한다.
FLOAT_PARAMS = ("score_max", "ln_spread", "x32_load_frac", "ln_a_frac", "ln_b_frac")


def canon_param(name, v):
    """계획 인자 값의 정규화: numpy 스칼라 -> 파이썬 값, FLOAT_PARAMS는 float(-0.0은 0.0), 튜플은 원소마다."""
    if isinstance(v, tuple):
        return tuple(canon_param(name, e) for e in v)
    if hasattr(v, "item") and not isinstance(v, (bool, int, float, str)):
        v = v.item()                     # numpy 스칼라
    if name in FLOAT_PARAMS and isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v) + 0.0
    return v


def simple_plan(spec, score_max=None, barriers="split", params=None, mask_tail=0, n_tokens=None, n_cores=None):
    """일정 인자를 커널 기본값으로 둔 계획. 계획기(nkidnn/spec/planner.py)가 생기기 전의 기본형.

    score_max: attention2_fm 상수. float 하나(모든 어텐션 단계), {절반 번호: float 또는 None}, 또는 None(일반 경로).
    barriers:  "split"(분할이 바뀌는 경계만) 또는 "all"(모든 경계, block.py와 같다).
    params:    {(절반 번호, 커널 이름): {이름: 값}} 추가 일정 인자.
    n_tokens, n_cores: 주면 그 형상의 실제 분할로 장벽을 정한다(ffn_glu_fm이 토큰을 나눌 때 앞뒤 장벽을 뺀다).
    """
    stages = []
    for half, kernel in expected_stages(spec):
        kw = {k: canon_param(k, v) for k, v in dict((params or {}).get((half, kernel), {})).items()}
        if kernel == "attention2_fm":
            c = score_max.get(half) if isinstance(score_max, dict) else score_max
            if c is not None:
                kw["score_max"] = canon_param("score_max", c)
        stages.append(StagePlan(half=half, kernel=kernel, params=tuple(kw.items())))
    if barriers == "split":
        bar = split_changes(stages, n_tokens, n_cores, spec)
    elif barriers == "all":
        bar = tuple(range(len(stages) - 1))
    else:
        raise ValueError(f"barriers must be 'split' or 'all', got {barriers!r}")
    return BlockPlan(stages=tuple(stages), barriers=bar, mask_tail=mask_tail)


def half_slots(h):
    """절반 하나가 꼭 받는 텐서 자리(SLOT_NAMES의 부분집합). 선택 자리는 half_optional_slots."""
    mod = ("s1p", "shift", "gate")
    if type(h) is FfnHalf and h.kind == "glu":
        return ("s1p", "w1", "w2") + (("bu", "bg", "bd") if h.bias else ())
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


def half_optional_slots(h):
    """주지 않아도 되는 자리: gate형 FFN의 shift, gate(변조가 없는 블록)."""
    if type(h) is FfnHalf and h.kind == "glu":
        return ("shift", "gate")
    return ()


def check_slots(spec, given, rope_given):
    """준 텐서 자리가 명세와 맞는지: 절반이 쓰는 자리는 모두 있고, 쓰지 않는 자리는 비어 있어야 한다(배선 실수를 잡는다).

    given: {(절반 번호, 자리 이름)} 텐서를 준 자리. rope_given: rope_T를 줬는지.
    """
    want = {(i, n) for i, h in enumerate(spec.halves) for n in half_slots(h)}
    optional = {(i, n) for i, h in enumerate(spec.halves) for n in half_optional_slots(h)}
    missing = sorted(want - given)
    extra = sorted(given - want - optional)
    if missing:
        raise ValueError(f"block_gen_fm: missing tensors for the spec: {[f'h{i}_{n}' for i, n in missing]}")
    if extra:
        raise ValueError(f"block_gen_fm: tensors the spec does not use: {[f'h{i}_{n}' for i, n in extra]}")
    need_rope = any(type(h) is AttnHalf and h.kind == "self" and h.rope == "split_half" for h in spec.halves)
    if need_rope != rope_given:
        raise ValueError(f"block_gen_fm: rope_T {'missing' if need_rope else 'given but unused'}")


def check_shapes(spec, x_shape, slots, rope_shape):
    """텐서 모양이 명세와 맞는지(싼 검사): 잔차 폭, 절반들 사이의 샘플 수, 가중치 폭(heads*head_dim, hidden),
    정규화 가중치, 프롬프트 K/V, RoPE 표. slots: 절반 번호 -> {자리: 모양}. 어기면 ValueError."""
    from nkidnn.kernels.attn_proj import attn_v_group
    P = 128
    D, T = x_shape
    if D != spec.dim:
        raise ValueError(f"block_gen_fm: x_T has {D} features, spec.dim = {spec.dim}")
    batches = {tuple(slots[i][n])[0] for i in range(len(spec.halves)) for n in ("s1p", "shift", "gate")
               if slots[i].get(n) is not None}
    if len(batches) != 1:
        raise ValueError(f"block_gen_fm: the halves' modulation vectors disagree on the sample count: {sorted(batches)}")
    B = batches.pop()
    if T % B:
        raise ValueError(f"block_gen_fm: {T} tokens are not a multiple of {B} samples")
    L = T // B

    def want(i, name, shape):
        got = tuple(slots[i][name])
        if got != tuple(shape):
            raise ValueError(f"block_gen_fm: h{i}_{name} has shape {got}, the spec needs {tuple(shape)}")

    for i, h in enumerate(spec.halves):
        for n in ("s1p", "shift", "gate"):
            if slots[i].get(n) is not None:
                want(i, n, (B, D))
        if type(h) is AttnHalf:
            F = h.heads * h.head_dim
            want(i, "wq", (F // P, P, D // P, P))
            want(i, "wo", (D // P, P, F // P, P))
            if h.qk_norm == "rms":
                want(i, "qn", (h.head_dim,))
            if h.kind == "self":
                want(i, "wk", (F // P, P, D // P, P))
                g = attn_v_group(F)
                want(i, "wv", (F // g, P, D // P, g))
                if h.qk_norm == "rms":
                    want(i, "kn", (h.head_dim,))
                if h.rope == "split_half" and tuple(rope_shape) != (2, h.head_dim // 2, L):
                    raise ValueError(f"block_gen_fm: rope_T has shape {tuple(rope_shape)}, the spec needs "
                                     f"{(2, h.head_dim // 2, L)}")
            else:
                kt = tuple(slots[i]["kT"])
                if len(kt) != 2 or kt[0] != B * F:
                    raise ValueError(f"block_gen_fm: h{i}_kT has shape {kt}, the spec needs ({B * F}, context)")
                want(i, "v", (kt[1], B * F))
                if h.fused:
                    want(i, "cb", (1,))
        elif h.kind == "glu":
            want(i, "w1", (2 * h.hidden // P, P, D // P, P))
            want(i, "w2", (D // P, P, h.hidden // P, P))
            if h.bias:
                want(i, "bu", (h.hidden,))
                want(i, "bg", (h.hidden,))
                want(i, "bd", (D,))
        else:
            want(i, "w1", (h.hidden // P, P, D // P, P))
            want(i, "w2", (D // P, P, h.hidden // P, P))


def _one(t):
    return t[0] if isinstance(t, (tuple, list)) else t


def _unsupported(h):
    """아직 커널이 없는 명세 값."""
    if type(h) is AttnHalf:
        if h.qkv_bias or h.out_bias:
            return "attention projection bias (attn_front_fm/attn_back_fm have no bias input yet)"
        if h.key_mask and h.kind != "self":
            return "key mask on cross attention (only the self-attention path has it: attn_front_fm, attention2_fm)"
    if type(h) is FfnHalf:
        if h.kind == "glu":
            if h.act not in ("situ", "silu"):
                return f"gate-type FFN with act {h.act!r} (ffn_glu_fm has situ and swiglu)"
            if h.norm not in ("rms", "layer"):
                return f"gate-type FFN with norm {h.norm!r}"
            return None
        if h.bias:
            return "FFN bias in ffn_half_fm"
    return None


def glu_act(h):
    """명세의 gate형 활성 -> ffn_glu_fm의 (act, act_params)."""
    return ("situ", tuple(h.act_params)) if h.act == "situ" else ("swiglu", ())


# ---------------------------------------------------------------- 키 마스크(호스트에서도 쓴다)

def spec_needs_mask(spec):
    return any(type(h) is AttnHalf and h.key_mask for h in spec.halves)


def mask_args(spec, plan, x_shape, slots, mask_shape):
    """키 마스크 인자: 명세에 key_mask가 켜진 절반이 있으면 key_mask [B, L]이 있어야 하고 없으면 없어야 한다.
    mask_tail은 계획의 정적 값(plan.mask_tail, 0이면 샘플 전체). -> {"mask_tail": ...} 또는 {}(마스크 없음)."""
    need = spec_needs_mask(spec)
    if need != (mask_shape is not None):
        raise ValueError(f"block_gen_fm: key_mask {'missing' if need else 'given'} but the spec "
                         f"{'has a' if need else 'has no'} masked attention half")
    if not need:
        return {}
    D, T = x_shape
    B = next(int(tuple(slots[i]["s1p"].shape)[0]) for i in range(len(spec.halves)) if slots[i].get("s1p") is not None)
    L = T // B
    if tuple(mask_shape) != (B, L):
        raise ValueError(f"block_gen_fm: key_mask has shape {tuple(mask_shape)}, needs ({B}, {L}) [samples, tokens]")
    tail = int(plan.mask_tail) or L
    if not 0 < tail <= L:
        raise ValueError(f"block_gen_fm: plan.mask_tail {plan.mask_tail} is not in (0, {L}]")
    if -(-tail // 128) > 128:
        raise ValueError(f"block_gen_fm: mask_tail {tail} spans more than 128 key tiles")
    return {"mask_tail": None if tail == L else tail}


def check_key_mask(mask, mask_tail):
    """마스크를 만드는 쪽(실행기, 배선)이 지킬 계약을 호스트에서 본다. mask: CPU [B, L](numpy 또는 torch), mask_tail:
    샘플당 꼬리 key 수(0이면 L). 어기면 ValueError. 어기면 조용히 틀린다(채운 v가 0이 아니면 75~212배, 꼬리 밖 0은
    무시되어 5.7~7.6배 틀렸다: K1·K2 리뷰 측정).
      - 값은 0과 1만, dtype fp32
      - 꼬리 밖(mask[:, :L - mask_tail])은 모두 1
      - 샘플마다 유효 키 1개 이상
      - 꼬리는 128 key 타일 이하"""
    import numpy as np
    dt = str(getattr(mask, "dtype", ""))
    if not dt.endswith("float32"):
        raise ValueError(f"key_mask must be float32, got {dt}")
    m = mask.numpy() if hasattr(mask, "numpy") and not isinstance(mask, np.ndarray) else np.asarray(mask)
    if m.ndim != 2:
        raise ValueError(f"key_mask must be [B, L], got shape {m.shape}")
    B, L = m.shape
    tail = int(mask_tail) or L
    if not 0 < tail <= L:
        raise ValueError(f"mask_tail {mask_tail} is not in (0, {L}]")
    if -(-tail // 128) > 128:
        raise ValueError(f"mask_tail {tail} spans more than 128 key tiles")
    if not np.isin(m, (0.0, 1.0)).all():
        raise ValueError("key_mask values must be 0 or 1")
    if not (m[:, :L - tail] == 1.0).all():
        raise ValueError(f"key_mask must be 1 outside the tail (first {L - tail} keys of each sample)")
    bad = [b for b in range(B) if not (m[b] == 1.0).any()]
    if bad:
        raise ValueError(f"key_mask needs at least one valid key per sample (samples {bad} have none)")


# ---------------------------------------------------------------- 커널 호출 인자 검사

_SIG_OK = {}


def check_kernel_args(kernel, args, kwargs):
    """커널 서명에 인자가 맞는지 본다(맞지 않으면 TypeError). TorchNeuron eager 호출은 커널에 없는 키워드 인자를 오류
    없이 버린다(V 리뷰어 칩 재현). 같은 (커널, 위치 인자 수, 키워드 이름들)은 한 번만 본다."""
    key = (id(kernel), len(args), tuple(sorted(kwargs)))
    if key in _SIG_OK:
        return
    import inspect
    f = getattr(kernel, "func", kernel)
    try:
        sig = inspect.signature(f)
    except (TypeError, ValueError):
        _SIG_OK[key] = True
        return
    try:
        sig.bind(*args, **kwargs)
    except TypeError as e:
        raise TypeError(f"{getattr(f, '__name__', f)}(): {e}") from None
    _SIG_OK[key] = True


def kcall(kernel, *args, **kwargs):
    """check_kernel_args 뒤에 커널을 부른다(실행기·배선이 eager로 부를 때)."""
    check_kernel_args(kernel, args, kwargs)
    return kernel(*args, **kwargs)


def checked_kernel(kernel):
    """kernel을 부르기 전에 check_kernel_args를 하는 함수(모듈의 커널 이름을 이것으로 바꿔 두면 그 모듈의 모든 호출이
    검사를 받는다: KernelDiT). torch.compile이 추적하는 동안에는 검사하지 않는다(그래프에 파이썬 검사가 들어가지
    않게). 출력은 그대로다."""
    try:
        import torch
        is_compiling = torch.compiler.is_compiling
    except Exception:  # noqa: BLE001 (torch 없는 환경)
        def is_compiling():
            return False

    def call(*args, **kwargs):
        if not is_compiling():
            check_kernel_args(kernel, args, kwargs)
        return kernel(*args, **kwargs)
    call.kernel = kernel
    call.__name__ = getattr(kernel, "__name__", "kernel")
    call.__doc__ = getattr(kernel, "__doc__", None)
    return call


# ---------------------------------------------------------------- 생성기

@nki.jit
def block_gen_fm(x_T, spec, plan, rope_T=None, key_mask=None,
                 h0_s1p=None, h0_shift=None, h0_gate=None, h0_wq=None, h0_wk=None, h0_wv=None, h0_qn=None,
                 h0_kn=None, h0_wo=None, h0_kT=None, h0_v=None, h0_cb=None, h0_w1=None, h0_w2=None,
                 h0_bu=None, h0_bg=None, h0_bd=None,
                 h1_s1p=None, h1_shift=None, h1_gate=None, h1_wq=None, h1_wk=None, h1_wv=None, h1_qn=None,
                 h1_kn=None, h1_wo=None, h1_kT=None, h1_v=None, h1_cb=None, h1_w1=None, h1_w2=None,
                 h1_bu=None, h1_bg=None, h1_bd=None,
                 h2_s1p=None, h2_shift=None, h2_gate=None, h2_wq=None, h2_wk=None, h2_wv=None, h2_qn=None,
                 h2_kn=None, h2_wo=None, h2_kT=None, h2_v=None, h2_cb=None, h2_w1=None, h2_w2=None,
                 h2_bu=None, h2_bg=None, h2_bd=None):
    """블록 하나. x_T [D, B*L](bf16 또는 fp32, spec.residual과 같아야 한다) -> 같은 모양·dtype. 모듈 설명 참고."""
    args = dict(locals())
    D, T = x_T.shape
    n_cores = nl.num_programs()
    # 분할 전제 검사를 겸한다: 이 T와 코어 수에서 실제 분할(split.core_token_ranges, ffn_glu.glu_split)이 바뀌는
    # 경계에 장벽이 있는가
    check_plan(spec, plan, T, n_cores)
    for h in spec.halves:
        why = _unsupported(h)
        if why is not None:
            raise NotImplementedError(f"block_gen_fm: {why} is not supported yet")
    assert D == spec.dim, f"x_T has {D} features, spec.dim = {spec.dim}"
    want = nl.float32 if spec.residual == "fp32" else nl.bfloat16
    assert x_T.dtype == want, f"x_T dtype {x_T.dtype} does not match spec.residual={spec.residual!r}"
    slots = [{n: args[f"h{i}_{n}"] for n in SLOT_NAMES} for i in range(MAX_HALVES)]
    check_slots(spec, {(i, n) for i in range(MAX_HALVES) for n in SLOT_NAMES if slots[i][n] is not None},
                rope_T is not None)
    check_shapes(spec, tuple(x_T.shape),
                 {i: {n: tuple(slots[i][n].shape) for n in half_slots(h) + half_optional_slots(h)
                      if slots[i][n] is not None} for i, h in enumerate(spec.halves)},
                 tuple(rope_T.shape) if rope_T is not None else None)
    mask = mask_args(spec, plan, tuple(x_T.shape), slots, None if key_mask is None else tuple(key_mask.shape))
    if key_mask is not None:
        assert key_mask.dtype == nl.float32, "key_mask must be fp32 [B, L] (1 valid, 0 padded)"
        mask["key_mask"] = key_mask

    barriers = plan.barriers if n_cores > 1 else ()
    st_ = {"x": x_T, "q": None, "k": None, "v": None, "o": None}
    for si, st in enumerate(plan.stages):
        outs = _stage(st, spec.halves[st.half], slots[st.half], rope_T, st_, None, mask)
        if si in barriers:
            for t in outs:
                lnc.core_barrier(t, (0, 1))
    x = st_["x"]
    assert x.dtype == want, f"block output dtype {x.dtype} does not match spec.residual={spec.residual!r}"
    return x


def _stage(st, h, s, rope_T, cur, call, mask=None, diag=None):
    """단계 하나를 부른다(생성기 안에서는 인라인, run_stages에서는 커널 호출 하나). cur: 단계 사이 값 x, q, k, v, o
    (고쳐 쓴다). call: None이면 커널을 바로 부르고, 아니면 call(커널, *인자, **키워드)(시뮬레이터 등).
    mask: mask_args의 결과({"key_mask", "mask_tail"} 또는 빈 dict). key_mask가 켜진 셀프 어텐션 절반의 앞단과
    attention2_fm에 같은 값을 넘긴다(두 커널의 계약과 단위가 같다).
    diag: 진단 모드(run_stages에서만)의 기록 목록. 주면 attention2_fm을 check=True로 불러 분모와 q·k를 담는다.
    -> 출력 텐서들."""
    def k_(kern, *a, **kw):
        check_kernel_args(kern, a, kw)
        return kern(*a, **kw) if call is None else call(kern, *a, **kw)

    kw = dict(st.params)
    masked = bool(mask) and type(h) is AttnHalf and h.kind == "self" and h.key_mask
    if masked and st.kernel in ("attn_front_fm", "attention2_fm"):
        kw.update(key_mask=mask["key_mask"], mask_tail=mask["mask_tail"])
    x = cur["x"]
    if st.kernel == "attn_front_fm":
        qn = s["qn"] if h.qk_norm == "rms" else None
        kn = s["kn"] if h.qk_norm == "rms" else None
        if h.kind == "self":
            rope = rope_T if h.rope == "split_half" else None
            q, k, v = k_(attn_front_fm, x, s["s1p"], s["shift"], s["wq"], s["wk"], s["wv"], qn, kn, rope,
                         head_dim=h.head_dim, eps=h.norm_eps, norm_eps=h.qk_norm_eps, x_norm=h.norm, **kw)
            cur.update(q=q, k=k, v=v)
            return (q, k, v)
        assert h.rope == "none", "cross attention with RoPE is not supported"
        q = _one(k_(attn_front_fm, x, s["s1p"], s["shift"], wq_t=s["wq"], q_norm_w=qn, head_dim=h.head_dim,
                    eps=h.norm_eps, norm_eps=h.qk_norm_eps, x_norm=h.norm, **kw))
        cur.update(q=q, k=s["kT"], v=s["v"])
        return (q,)
    if st.kernel == "attention2_fm":
        if h.softmax_scale is not None:
            kw["softmax_scale"] = h.softmax_scale
        B = s["s1p"].shape[0]
        if diag is not None:
            kw["check"] = True
            o, den = k_(attention2_fm, cur["q"], cur["k"], cur["v"], B * h.heads, **kw)
            diag.append({"half": st.half, "kind": h.kind, "heads": h.heads, "head_dim": h.head_dim,
                         "score_max": kw.get("score_max"), "den": den, "q": cur["q"], "k": cur["k"],
                         "scale": h.softmax_scale if h.softmax_scale is not None else h.head_dim ** -0.5})
        else:
            o = k_(attention2_fm, cur["q"], cur["k"], cur["v"], B * h.heads, **kw)
        cur["o"] = o
        return (o,)
    if st.kernel == "attn_back_fm":
        x = k_(attn_back_fm, x, cur["o"], s["gate"], s["wo"], **kw)
    elif st.kernel == "cross_half_fm":
        qn = s["qn"] if h.qk_norm == "rms" else None
        assert qn is not None, "cross_half_fm needs the q RMSNorm weight (qk_norm='rms')"
        if h.softmax_scale is not None:
            kw["softmax_scale"] = h.softmax_scale
        x = k_(cross_half_fm, x, s["s1p"], s["shift"], s["gate"], s["wq"], qn, s["wo"], s["kT"], s["v"], s["cb"],
               head_dim=h.head_dim, eps=h.norm_eps, norm_eps=h.qk_norm_eps, x_norm=h.norm, **kw)
    elif st.kernel == "ffn_half_fm":
        x = k_(ffn_half_fm, x, s["s1p"], s["shift"], s["gate"], s["w1"], s["w2"], act=h.act, eps=h.norm_eps,
               x_norm=h.norm, **kw)
    elif st.kernel == "ffn_glu_fm":
        act, act_params = glu_act(h)
        x = k_(ffn_glu_fm, x, s["s1p"], s["shift"], s["gate"], s["w1"], s["w2"], b_u=s["bu"], b_g=s["bg"],
               b_d=s["bd"], act=act, act_params=act_params, norm=h.norm, eps=h.norm_eps, **kw)
    else:
        raise NotImplementedError(f"block_gen_fm: stage kernel {st.kernel}")
    cur["x"] = x
    return (x,)


def run_stages(x_T, spec, plan, rope_T=None, call=None, key_mask=None, diag=None, **slots_kw):
    """계획 사다리의 마지막 칸: 블록의 단계 커널을 하나씩 따로 부른다(커널마다 NEFF 하나, 장벽 없음: 호출 사이에서
    실행이 끝난다). 인자는 block_gen_fm과 같다(h<i>_<자리>). 호스트에서 부르는 보통 파이썬 함수다(torch 텐서면
    TorchNeuron 경로, call=lambda k, *a, **kw: nki.simulate(k)(*a, **kw)면 시뮬레이터)."""
    check_plan(spec, plan, barriers=False)          # 커널을 따로 부르므로 장벽은 쓰지 않는다
    for h in spec.halves:
        why = _unsupported(h)
        if why is not None:
            raise NotImplementedError(f"run_stages: {why} is not supported yet")
    if int(x_T.shape[0]) != spec.dim:
        raise ValueError(f"x_T has {x_T.shape[0]} features, spec.dim = {spec.dim}")
    want = "float32" if spec.residual == "fp32" else "bfloat16"
    if not str(x_T.dtype).endswith(want):
        raise ValueError(f"x_T dtype {x_T.dtype} does not match spec.residual={spec.residual!r}")
    bad = [k for k in slots_kw if not (k[:1] == "h" and k[1:2].isdigit() and k[2:3] == "_" and k[3:] in SLOT_NAMES)]
    if bad:
        raise TypeError(f"run_stages: unknown arguments {bad}")
    slots = [{n: slots_kw.get(f"h{i}_{n}") for n in SLOT_NAMES} for i in range(MAX_HALVES)]
    check_slots(spec, {(i, n) for i in range(MAX_HALVES) for n in SLOT_NAMES if slots[i][n] is not None},
                rope_T is not None)
    check_shapes(spec, tuple(int(n) for n in x_T.shape),
                 {i: {n: tuple(int(m) for m in slots[i][n].shape) for n in half_slots(h) + half_optional_slots(h)
                      if slots[i][n] is not None} for i, h in enumerate(spec.halves)},
                 tuple(int(n) for n in rope_T.shape) if rope_T is not None else None)
    mask = mask_args(spec, plan, tuple(int(n) for n in x_T.shape), slots,
                     None if key_mask is None else tuple(int(n) for n in key_mask.shape))
    if key_mask is not None:
        if not str(key_mask.dtype).endswith("float32"):
            raise ValueError("key_mask must be fp32 [B, L] (1 valid, 0 padded)")
        mask["key_mask"] = key_mask
    cur = {"x": x_T, "q": None, "k": None, "v": None, "o": None}
    for st in plan.stages:
        _stage(st, spec.halves[st.half], slots[st.half], rope_T, cur, call, mask, diag)
    x = cur["x"]
    if not str(x.dtype).endswith(want):
        raise RuntimeError(f"block output dtype {x.dtype} does not match spec.residual={spec.residual!r}")
    return x


# ---------------------------------------------------------------- 컴파일 시점 코어 장벽 검사(neuronx-cc가 있는 곳)

class KernelCompileError(RuntimeError):
    """커널 컴파일 실패. code: 컴파일러 오류 코드(NCC_...) 또는 None."""

    def __init__(self, msg, code=None):
        super().__init__(msg)
        self.code = code


BARRIER_RACE_CODE = "NCC_IXLB034"                  # 코어 장벽 검사기가 찾은 경쟁
SBUF_FAILURE_CODES = ("NCC_EGCA111", "NCC_IBIR229")   # SBUF 할당 실패(계획 사다리가 다음 칸으로 내려가는 실패)


def compile_code(msg):
    """컴파일러 메시지에서 오류 코드(NCC_xxxx000)를 찾는다. 없으면 None."""
    import re
    m = re.search(r"NCC_[A-Z]{4}\d{3}", str(msg))
    return m.group(0) if m else None


def barrier_check(kernel, kwargs, artifacts_dir=None, checker=True):
    """kernel(**kwargs)를 LNC 코어 장벽 검사기(kernel.enable_core_barrier_checker())를 켜고 컴파일만 한다. 코어를
    쓰지 않는다(neuronx-cc가 있어야 한다: 인스턴스). 검사기는 두 물리 코어의 메모리 접근 쌍을 모두 비교해, 한 코어가
    쓴 곳을 다른 코어가 장벽 없이 읽거나 쓰면 NCC_IXLB034로 컴파일을 멈춘다. 컴파일이 실패하면(검사기든 SBUF 할당
    NCC_EGCA111 등이든) KernelCompileError(code, 컴파일러 메시지 포함). 이 컴파일은 실제 컴파일과 같은 단계를 거치므로
    SBUF가 넘치는 구성도 여기서 드러난다(계획 사다리가 코어 없이 다음 칸을 고르는 데 쓴다).

    kwargs의 텐서(torch 또는 numpy)는 모양과 dtype만 쓴다(0으로 채운 numpy 배열로 바꾼다). 출력 대조와 달리 경쟁이
    실제로 일어났는지와 무관하게 잡는다(칩 출력으로는 앞 호출이 HBM에 남긴 값이 경쟁을 가렸다).
    checker=False면 검사기 없이 컴파일만 한다(artifacts_dir에 kernel.neff를 남겨 시간을 잴 때).
    nki 0.8.0의 내부 함수를 쓴다(공개 API에 "검사기를 켜고 컴파일만"이 없다). 버전을 올리면 다시 확인한다.
    """
    import dataclasses
    import os
    import shutil
    import sys
    import tempfile

    import numpy as np
    from nki._standalone.execute import _resolve_framework_and_get_kernel_frontend
    from nki.compiler.driver import _compile_bir_to_neff, _tensor_inputs
    from nki.framework.compiled import compile_kernel_to_nir

    def zeros(t):
        if not hasattr(t, "shape") or not hasattr(t, "dtype"):
            return t
        dt = str(t.dtype).replace("torch.", "")
        if dt == "bfloat16":
            import ml_dtypes
            return np.zeros(tuple(t.shape), ml_dtypes.bfloat16)
        return np.zeros(tuple(t.shape), np.dtype(dt))

    allkw = {k: zeros(v) for k, v in kwargs.items()}
    kern, frontend = _resolve_framework_and_get_kernel_frontend(kernel, sys._getframe(0), **allkw)
    if checker:
        kern = kern.enable_core_barrier_checker()
    inputs = kern._bind_args((), allkw)
    if artifacts_dir:
        os.makedirs(artifacts_dir, exist_ok=True)
    tmp = artifacts_dir or tempfile.mkdtemp(prefix="nkidnn_barrier_check_")
    try:
        opts = kern._compile_opts()
        opts = dataclasses.replace(opts, artifacts_dir=tmp, output_path=f"{tmp}/kernel.neff")
        try:
            nir = compile_kernel_to_nir(kern, inputs=inputs, compile_opts=opts, frontend=frontend, enable_cache=False)
            _compile_bir_to_neff(nir, opts, _tensor_inputs(inputs))
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            code = compile_code(msg)
            i = msg.find(code) if code else -1
            what = "core barrier check failed" if code == BARRIER_RACE_CODE else "kernel compile failed"
            raise KernelCompileError(f"{what} ({code}): " + (msg[max(0, i - 20):i + 600] if i >= 0 else msg[-800:]),
                                     code) from e
    finally:
        if artifacts_dir is None:
            shutil.rmtree(tmp, ignore_errors=True)


def _dtype_name(t):
    return str(t.dtype).replace("torch.", "")


_SOURCES_HASH = []


def kernel_sources_hash():
    """nkidnn/kernels/*.py 내용의 sha256(생성기가 인라인하는 커널이 모두 여기 있다). 프로세스에서 한 번 읽는다."""
    if _SOURCES_HASH:
        return _SOURCES_HASH[0]
    import hashlib
    import os
    d = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha256()
    for name in sorted(os.listdir(d)):
        if name.endswith(".py"):
            h.update(name.encode())
            with open(os.path.join(d, name), "rb") as f:
                h.update(f.read())
    _SOURCES_HASH.append(h.hexdigest())
    return _SOURCES_HASH[0]


def _defining_file_hash(kernel):
    """커널 함수를 정의한 파일의 sha256(nkidnn/kernels 밖에서 정의한 같은 이름의 함수가 기록에 적중하지 않게)."""
    import hashlib
    import inspect
    f = getattr(kernel, "func", kernel)
    try:
        path = inspect.getsourcefile(f)
        with open(path, "rb") as fh:
            return path, hashlib.sha256(fh.read()).hexdigest()
    except (TypeError, OSError):
        return None, None


def barrier_check_key(kernel, kwargs, lnc):
    """검사 기록의 키: 커널의 모듈·이름과 정의한 파일의 해시, 명세·계획(repr), 텐서 모양·dtype, LNC, 커널 소스 해시,
    nki 버전."""
    import hashlib
    sig = []
    for k in sorted(kwargs):
        v = kwargs[k]
        if hasattr(v, "shape") and hasattr(v, "dtype"):
            sig.append((k, tuple(int(n) for n in v.shape), _dtype_name(v)))
        else:
            sig.append((k, repr(v)))
    f = getattr(kernel, "func", kernel)
    name = (getattr(f, "__module__", None), getattr(f, "__qualname__", None) or getattr(kernel, "__name__", None))
    path, fhash = _defining_file_hash(kernel)
    text = repr((name, fhash, tuple(sig), int(lnc), kernel_sources_hash(), getattr(nki, "__version__", "?")))
    return hashlib.sha256(text.encode()).hexdigest()


_CHECK_LOCK = None
_CHECKED = set()


def ensure_barrier_checked(kernel, kwargs, lnc=None, record_dir=None):
    """barrier_check를 커널 구성(barrier_check_key)마다 한 번만 한다. 통과 기록은 record_dir(기본
    $NKIDNN_BARRIER_CHECK_DIR 또는 ~/.cache/nkidnn/barrier_check)에 남아 다음 프로세스도 건너뛴다. 실패는 기록하지
    않고 RuntimeError를 그대로 낸다(그 커널을 돌리지 않는다). LNC 1이면 장벽이 없으므로 하지 않는다.
    -> {"key", "cached", "seconds"}"""
    import json
    import os
    import threading
    import time
    global _CHECK_LOCK
    lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1")) if lnc is None else int(lnc)
    if lnc <= 1:
        return {"key": None, "cached": True, "seconds": 0.0, "skipped": "lnc 1"}
    if _CHECK_LOCK is None:
        _CHECK_LOCK = threading.Lock()
    key = barrier_check_key(kernel, kwargs, lnc)
    if key in _CHECKED:
        return {"key": key, "cached": True, "seconds": 0.0}
    rd = os.path.expanduser(record_dir or os.environ.get("NKIDNN_BARRIER_CHECK_DIR", "~/.cache/nkidnn/barrier_check"))
    path = os.path.join(rd, key + ".json")
    with _CHECK_LOCK:
        if key in _CHECKED:
            return {"key": key, "cached": True, "seconds": 0.0}
        if os.path.exists(path):
            _CHECKED.add(key)
            return {"key": key, "cached": True, "seconds": 0.0}
        t0 = time.time()
        barrier_check(kernel, kwargs)
        sec = round(time.time() - t0, 1)
        os.makedirs(rd, exist_ok=True)
        spec, plan = kwargs.get("spec"), kwargs.get("plan")
        rec = {"ok": True, "seconds": sec, "lnc": lnc, "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "spec_key": spec.key() if hasattr(spec, "key") else None, "plan": repr(plan),
               "tensors": {k: [list(v.shape), _dtype_name(v)] for k, v in kwargs.items()
                           if hasattr(v, "shape") and hasattr(v, "dtype")}}
        tmp = path + f".tmp{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, path)
        _CHECKED.add(key)
        return {"key": key, "cached": False, "seconds": sec}
