"""계획기: 블록 명세 + shape + 측정 자료 -> 블록 일정(BlockSchedule). 스펙 6.3.

일정은 구간(Segment)의 열이다. 구간 하나는 생성기 호출 하나(kind="kernel", 부분 명세와 BlockPlan)이거나 컴파일러
경로로 도는 절반 하나(kind="compiler", 이유)다. 대부분의 블록은 구간 하나(블록 하나 = 커널 하나)다.

규칙(위에서부터 적용한다):

1. 절반마다 명세가 허용하는 커널을 고른다.
   - 셀프 어텐션: attention2_fm. 상수(score_max)가 창(WINDOW) 안이면 빠른 경로, 넘거나 None이면 일반 경로.
   - 크로스 어텐션: 명세가 fused면 융합 커널(cross_half_fm). 프롬프트 K/V가 SBUF에 들어가지 않으면(cross_half_fits)
     세 커널(앞단 q만 -> attention2_fm -> 뒷단)로 바꾼다. 이것은 커널 경로라 폴백이 아니다(기록만 한다).
   - FFN: plain이면 ffn_half_fm. gate형(act silu -> swiglu, situ)은 ffn_glu_fm. SBUF는 커널이 추적 때 쓰는 것과
     같은 조건(glu_split: 토큰 512 이하면 은닉 나누기, 코어 몫, 한 블록 여부)으로 glu_plan을 본다.
2. 단계마다 일정 인자를 SBUF 계획 함수로 걸러 고른다. 커널의 기본값·자동 계획이 들어가면 인자를 주지 않는다(Anima는
   지금 KernelDiT와 같은 선택이어야 한다). 들어가지 않으면 계획 함수가 고르는 값을 인자로 준다(attn_back_fm의
   tok_block). 측정 자료(measured.STAGE_PARAMS)에 값이 있으면 그것을 쓴다. attention2_fm은 호스트 미리 보기가 없어
   길이별로 추적해 둔 표(measured.ATTENTION2_SBUF: 경로와 key 길이 -> 들어가는 인자)로 고른다.
3. 들어가는 후보가 없거나 커널이 없는 명세 값이면 그 절반은 컴파일러 경로(기준 구현의 절반을 torch.compile)로
   돌리고 이유를 기록한다(폴백). CPU로 넘기지 않는다. 그 블록은 구간 여럿으로 나뉜다.
4. 사다리(RUNGS): 절반들을 한 프로그램에 넣으면 이웃 절반의 버퍼가 겹쳐 SBUF 할당이 실패할 수 있다(절반 계획은
   SBUF를 혼자 쓴다고 보고 세운다). 그래서 칸을 차례로 내려간다:
     default  기본 계획(블록 하나 = 생성기 호출 하나)
     relaxed  단계 커널마다 등록한 SBUF를 덜 쓰는 인자(measured.RELAX_PARAMS, 예: cross_half_fm n_hn 1)를 붙인다.
              블록에 등록된 커널이 없으면 split과 같다(그 칸을 건너뛴다)
     split    블록을 생성기 호출 둘로(첫 절반, 나머지)
     stages   단계 커널을 하나씩 따로 부른다(block_gen.run_stages)
   칸은 rung 인자로 고르고, 없으면 rung_of(명세, PlanInput, 셀프 상수, 크로스 상수: 실행기가 내려간 칸, kernel_key
   단위) 또는 이미 아는 구성의 표(measured.known_rungs: 모델 명세 모듈이 등록한다. 명세 키와
   형상으로 찾는다)를 본다. 표에 없으면 default. 컴파일이 SBUF 할당 실패로 멈추면 실행기가 next_rung으로 내려가고
   기록한다(nkidnn/models/spec_runner.py). default가 아닌 칸은 폴백으로 기록한다(종류 = 칸 이름, 이유).
5. 장벽: 기본은 분할이 바뀌거나 모르는 경계에만("split", block_gen.split_changes, 이 형상의 T와 LNC로 정한다:
   ffn_glu_fm은 토큰을 나누면 토큰 커널과 같은 경계라 앞뒤 장벽이 없고, 은닉을 나누면 앞뒤에 둔다). "all"이면 모든 단계 경계(block.py와
   같다). 컴파일 시점 코어 장벽 검사기(block_gen.barrier_check)가 최종 안전망이다(실행기가 처음 만드는 커널마다).
6. 컴파일 크기: 고른 칸의 생성기 프로그램마다 컴파일 최대 RSS를 추정하고(program_gb, measured.COMPILE_SIZE), 하나라도
   한도(measured.COMPILE_LIMIT_GB)를 넘으면 컴파일을 시도하지 않고 stages 칸으로 간다(이유 "size_estimate: ..."). 큰
   길이에서는 실패하는 컴파일 시도 자체가 호스트 메모리를 다 쓰기 때문이다. stages 칸에서는 셀프 어텐션을 head 묶음
   G개로 나눠 부른다(Segment.head_groups, 실행기가 run_stages의 call로 넘기는 stage_calls.head_group_call): G는 H의
   약수이고 LNC 2면 묶음당 head가 짝수인 것 가운데, 그 블록 경로(빠른·일반)의 attention2_fm 한 호출 추정이
   measured.HEAD_GROUP_TARGET_GB(17 GB, 칩에서 확인된 head 4 @ N 20480의 크기) 이하인 가장 작은 값이다(묶음 1이면 지금과
   호출열이 같다). 묶음을 잘게 해도 실행 비용은 작고 컴파일 시간·메모리는 묶음 크기에 비례하기 때문이다. 목표와 한도
   사이는 허용하고 기록한다(size["attention_over_target"]). 가장 잘게 나눠도 단계 하나(어텐션 묶음이든 토큰 단계든)의 추정이
   한도를 넘으면 맞는 칸이 없으므로 CompileSizeError를 낸다(무엇이 몇 GB로 추정됐고 한도가 얼마인지 적는다). rung 인자로
   칸을 정해 부르면 크기로 바꾸지 않고, head_groups를 정해 주면 한도를 넘어도 기록만 한다(시험용).

Anima·MOSS 1024²에서 폴백(규칙 3, 4)이 생기면 실패다(판정 12). 호출 쪽이 schedule.fallbacks를 보고 판정한다.
"""

import dataclasses

from nkidnn.kernels.attn_proj import (BACK_TOK_BLOCKS, X32_BACK_W_RING, X32_FRONT, attn_back_plan,
                                      attn_back_sbuf_bytes, attn_front_plan)
from nkidnn.kernels.block_gen import (MAX_HALVES, _unsupported, check_plan, glu_act, half_stages, simple_plan,
                                      split_changes)
from nkidnn.kernels.budget import SBUF_BYTES_TRN2
from nkidnn.kernels.cross_half import cross_half_fits
from nkidnn.kernels.ffn import X32_W_RING, ffn_plan
from nkidnn.kernels.ffn_glu import act_kind, glu_plan, glu_split
from nkidnn.kernels.split import core_token_ranges
from nkidnn.spec import measured as _measured
from nkidnn.spec.blockspec import AttnHalf, BlockSpec, FfnHalf

WINDOW = 59.0                    # attention 빠른 경로 창(attention.choose_score_max와 같다)
SELF_KERNEL = "attention2_fm"    # 생성기의 셀프 어텐션 커널
BACK_DEFAULT_TOK_BLOCK = 1024    # attn_back_fm 기본값
BACK_FIRST_BLOCK = 512
RUNGS = ("default", "relaxed", "split", "stages")


def next_rung(rung):
    """사다리의 다음 칸. 마지막 칸이면 None."""
    i = RUNGS.index(rung)
    return RUNGS[i + 1] if i + 1 < len(RUNGS) else None


def shape_key(spec, inp):
    """이미 아는 구성 표(measured.known_rungs)의 키: (명세 키, 샘플당 토큰, 배치, lnc, context 길이). 셀프 상수와 무관하게
    그 형상 전체에 적용한다(표에 올리는 구성은 상수와 무관하게 실패를 확인한 것)."""
    return (spec.key(), int(inp.tokens), int(inp.batch), int(inp.lnc), int(inp.n_ctx))


def _canon_c(c):
    return None if c is None else round(float(c), 9)


def kernel_key(spec, inp, self_c=None, cross_c=None):
    """실행 중에 내려간 칸의 키: 커널 캐시 키와 같은 단위(명세, 형상, 마스크 꼬리, 셀프·크로스 상수와 경로).
    블록 하나가 SBUF 실패로 내려가도 상수나 경로가 다른 블록은 따라 내려가지 않는다(리뷰 권고)."""
    return shape_key(spec, inp) + (int(inp.mask_tail), _canon_c(self_c), _canon_c(cross_c))


@dataclasses.dataclass(frozen=True)
class PlanInput:
    """블록 호출 하나의 shape. tokens: 샘플당 토큰 수(버킷 포함), batch: 샘플 수, lnc: 논리 코어의 물리 코어 수,
    n_ctx: 크로스 어텐션 context 길이(크로스 절반이 없으면 0), mask_tail: 키 마스크 꼬리 길이."""

    tokens: int
    batch: int
    lnc: int = 2
    n_ctx: int = 0
    mask_tail: int = 0


@dataclasses.dataclass(frozen=True)
class Segment:
    kind: str                    # "kernel"(생성기 호출 하나) | "stages"(단계 커널을 하나씩) | "compiler"
    halves: tuple                # 원래 명세의 절반 번호
    spec: object = None          # kernel/stages: 부분 명세(BlockSpec). halves 순서대로
    plan: object = None          # kernel/stages: BlockPlan
    reason: str = ""             # compiler: 이유
    head_groups: int = 1         # stages: 셀프 어텐션을 나눠 부를 head 묶음 수(1이면 한 번에)


@dataclasses.dataclass(frozen=True)
class BlockSchedule:
    segments: tuple
    fallbacks: tuple             # ((종류, 절반 번호들, 이유), ...). 종류: "compiler" | 칸 이름("relaxed", "split", "stages")
    notes: tuple                 # 폴백이 아닌 기록(크로스 세 커널 등)
    rung: str = "default"        # 고른 칸(RUNGS)
    key: tuple = ()              # kernel_key(실제로 쓴 명세, 형상, 상수): 실행 중 칸 표의 키
    size: tuple = ()             # 컴파일 크기 추정 ((이름, 값), ...): program_gb, limit_gb, by_size, head_groups, ...

    @property
    def single_kernel(self):
        return len(self.segments) == 1 and self.segments[0].kind == "kernel"

    @property
    def size_info(self):
        return dict(self.size)

    def describe(self):
        segs = []
        for s in self.segments:
            if s.kind in ("kernel", "stages"):
                st = [(st.kernel, dict(st.params)) for st in s.plan.stages]
                d = {s.kind: list(s.halves), "stages": st, "barriers": list(s.plan.barriers)}
                if s.kind == "stages":
                    d["head_groups"] = s.head_groups
                segs.append(d)
            else:
                segs.append({"compiler": list(s.halves), "reason": s.reason})
        return {"rung": self.rung, "segments": segs, "fallbacks": [list(f) for f in self.fallbacks],
                "notes": list(self.notes), "size": dict(self.size)}


# ---------------------------------------------------------------- 컴파일 크기 추정(measured.COMPILE_SIZE)

class CompileSizeError(ValueError):
    """규칙 6: stages 칸에서 가장 잘게 나눠도 단계 하나의 컴파일 크기 추정이 한도(measured.COMPILE_LIMIT_GB)를 넘는다.
    맞는 칸이 없으므로 계획 단계에서 멈춘다(컴파일을 시도하지 않는다)."""


def _cdiv(a, b):
    return -(-int(a) // int(b))


ATTN_PATHS = ("fast", "general")


def attn_units(B, H, lq, lnc, size=None):
    """attention2_fm 한 호출의 코어당 (head, query 블록) 단위: ceil(B·H·ceil(Lq/q_block) / LNC)."""
    c = size or _measured.COMPILE_SIZE
    return _cdiv(int(B) * int(H) * _cdiv(lq, c["q_block"]), max(1, int(lnc)))


def attn_slots(B, H, lq, lk, lnc, size=None):
    """attention2_fm 한 호출의 코어당 슬롯: 코어당 단위 × ceil(Lk/k_tile)."""
    c = size or _measured.COMPILE_SIZE
    return attn_units(B, H, lq, lnc, c) * _cdiv(lk, c["k_tile"])


def attn_coef(path, mask_tail=0, size=None):
    """한 호출 추정의 계수: 빠른 경로이고 키 마스크 꼬리가 k_tile 이하면 attn_call_fast, 아니면 attn_call_general(빠른
    경로의 긴 마스크 꼬리는 재지 않았다: 일반 경로 계수로 높게 잡는다)."""
    c = size or _measured.COMPILE_SIZE
    if path not in ATTN_PATHS:
        raise ValueError(f"attention path must be one of {ATTN_PATHS}, got {path!r}")
    if path == "fast" and int(mask_tail) <= c["k_tile"]:
        return c["attn_call_fast"]
    return c["attn_call_general"]


def attn_call_gb(B, H, lq, lk, lnc, size=None, path="general", mask_tail=0):
    """attention2_fm 한 호출(단독 컴파일: stages 칸의 단계, head 묶음 하나)의 컴파일 최대 RSS 추정(GB):
    a_path × 코어당 단위 × ceil(Lk/k_tile)³ (measured.COMPILE_SIZE)."""
    c = size or _measured.COMPILE_SIZE
    kt = _cdiv(lk, c["k_tile"])
    return attn_coef(path, mask_tail, c) * attn_units(B, H, lq, lnc, c) * kt ** 3


def attn_program_gb(B, H, lq, lk, lnc, size=None, path="general", mask_tail=0):
    """생성기 프로그램 안 attention2_fm의 몫(배율 전): max(슬롯 비례 몫, 한 호출 추정)."""
    c = size or _measured.COMPILE_SIZE
    return max(c["gb_per_attn_slot"] * attn_slots(B, H, lq, lk, lnc, c),
               attn_call_gb(B, H, lq, lk, lnc, c, path, mask_tail))


def token_call_gb(T, lnc, size=None):
    c = size or _measured.COMPILE_SIZE
    return c["gb_per_token"] * _cdiv(T, max(1, int(lnc)))


def _attn_lk_mask(h, inp):
    """attention2_fm 단계의 key 길이와 마스크 꼬리(셀프: 토큰과 inp.mask_tail, 크로스: context, 마스크 없음)."""
    return (inp.tokens, int(inp.mask_tail)) if h.kind == "self" else (inp.n_ctx, 0)


def stage_gb(kernel, h, inp, heads=None, size=None, path="general"):
    """단계 커널 한 호출의 컴파일 최대 RSS 추정(GB). heads: attention2_fm을 head 묶음으로 부를 때 묶음당 head 수.
    path: attention2_fm의 경로("fast" | "general". 모르면 높게 잡는 "general")."""
    if kernel == "attention2_fm":
        lk, mt = _attn_lk_mask(h, inp)
        return attn_call_gb(inp.batch, h.heads if heads is None else heads, inp.tokens, lk, inp.lnc, size, path, mt)
    return token_call_gb(inp.tokens * inp.batch, inp.lnc, size)


def program_gb(halves, inp, size=None, self_path="general", cross_path="general"):
    """생성기 프로그램 하나(절반들의 단계를 모두 담은 block_gen_fm 호출)의 컴파일 최대 RSS 추정(GB):
    fused_factor × (어텐션 몫 + 토큰 단계들). self_path / cross_path: 셀프 / 비융합 크로스 attention2_fm의 경로."""
    c = size or _measured.COMPILE_SIZE
    tot = 0.0
    for h in halves:
        for k in half_stages(h):
            if k == "attention2_fm":
                lk, mt = _attn_lk_mask(h, inp)
                tot += attn_program_gb(inp.batch, h.heads, inp.tokens, lk, inp.lnc, c,
                                       self_path if h.kind == "self" else cross_path, mt)
            else:
                tot += token_call_gb(inp.tokens * inp.batch, inp.lnc, c)
    return c["fused_factor"] * tot


def point_gb(shape, size=None):
    """measured.COMPILE_POINTS의 꼴 하나의 추정(GB). rules 게이트가 실측과 대조한다(추정 >= 실측)."""
    c = size or _measured.COMPILE_SIZE
    path, mt = shape.get("path", "general"), shape.get("mask_tail", 0)
    if shape["kind"] == "attention":
        return attn_call_gb(shape["B"], shape["H"], shape["Lq"], shape["Lk"], shape["lnc"], c, path, mt)
    if shape["kind"] == "token":
        return token_call_gb(shape["T"], shape["lnc"], c)
    if shape["kind"] == "block":
        B, H, L, lnc = shape["B"], shape["H"], shape["L"], shape["lnc"]
        att = attn_program_gb(B, H, L, L, lnc, c, path, mt)
        if shape.get("cross_ctx"):
            att += attn_program_gb(B, H, L, shape["cross_ctx"], lnc, c, path, 0)
        return c["fused_factor"] * (att + shape["n_token_stages"] * token_call_gb(B * L, lnc, c))
    raise ValueError(f"unknown compile point kind {shape['kind']!r}")


def head_group_choices(n_heads, lnc):
    """가능한 head 묶음 수(오름차순): n_heads의 약수이고, LNC 2면 묶음당 head가 짝수(attention2_fm이 head를 두 물리
    코어에 나눈다. split.head_group_bounds와 같은 조건)."""
    out = []
    for g in range(1, int(n_heads) + 1):
        if n_heads % g == 0 and (int(lnc) != 2 or (n_heads // g) % 2 == 0):
            out.append(g)
    return out


def choose_head_groups(h, inp, target_gb, size=None, path="general"):
    """셀프 어텐션 절반 h를 stages로 부를 때의 head 묶음 수: 그 경로(path)의 한 호출 추정이 target_gb
    (measured.HEAD_GROUP_TARGET_GB) 이하인 가장 작은 G. 없으면 가장 큰 G(가장 잘게. 그래도 넘는다).
    -> (G, 묶음당 한 호출의 추정 GB)."""
    choices = head_group_choices(h.heads, inp.lnc)
    for g in choices:
        gb = stage_gb("attention2_fm", h, inp, heads=h.heads // g, size=size, path=path)
        if gb <= target_gb:
            return g, gb
    g = choices[-1]
    return g, stage_gb("attention2_fm", h, inp, heads=h.heads // g, size=size, path=path)


# ---------------------------------------------------------------- 단계별 SBUF 미리 보기

def _x_bytes(spec):
    return 4 if spec.residual == "fp32" else 2


def _front_fits(spec, h, budget):
    """attn_front_fm의 자동 계획(커널이 tok_block="auto"로 부르는 것과 같은 인자)이 들어가는가."""
    xb = _x_bytes(spec)
    F = h.heads * h.head_dim
    self_qkv = h.kind == "self"
    rope = self_qkv and h.rope == "split_half"
    pref = X32_FRONT["tok_block"] if xb == 4 else 512
    w_ring = X32_FRONT["w_ring"] if xb == 4 else 4
    tb, _, keep, need = attn_front_plan(spec.dim, F, rope, self_qkv, xb, None, None, w_ring, True, budget, pref,
                                        h.norm)
    return need <= budget, f"attn_front_fm tok_block {tb} keep_d {keep}: {need} B"


def _back_params(spec, h, inp, budget):
    """attn_back_fm: 기본 tok_block(1024)이 들어가면 인자 없음, 아니면 계획 함수가 고른 tok_block. 안 되면 None."""
    xb = _x_bytes(spec)
    F = h.heads * h.head_dim
    w_ring = X32_BACK_W_RING if xb == 4 else 4
    need = attn_back_sbuf_bytes(spec.dim, F, inp.batch, max(BACK_DEFAULT_TOK_BLOCK, BACK_FIRST_BLOCK), w_ring, xb, xb)
    if need <= budget:
        return {}, f"attn_back_fm default tok_block {BACK_DEFAULT_TOK_BLOCK}: {need} B"
    tb, need = attn_back_plan(spec.dim, F, inp.batch, None, BACK_FIRST_BLOCK, w_ring, xb, xb, budget)
    if need <= budget:
        return {"tok_block": tb}, f"attn_back_fm tok_block {tb}: {need} B"
    return None, f"attn_back_fm: smallest tok_block {BACK_TOK_BLOCKS[-1]} needs {need} B > {budget} B"


def _attention2_params(path, key_len, table):
    """attention2_fm의 SBUF 인자(측정 표 measured.ATTENTION2_SBUF). -> (인자 dict, 기록할 말 또는 None)."""
    rows = [(kw, n) for p, kw, n in table.ATTENTION2_SBUF if p == path]
    for kw, n in rows:
        if key_len <= n:
            return dict(kw), (f"attention2_fm {path} path, key length {key_len}: {kw} (SBUF table)" if kw else None)
    kw = dict(rows[-1][0]) if rows else {}
    return kw, (f"attention2_fm {path} path, key length {key_len} is longer than the SBUF table "
                f"({rows[-1][1] if rows else 0}); using {kw}, unverified")


def _glu_fits(spec, h, inp, budget, params=None):
    """ffn_glu_fm: 커널이 추적 때 고르는 것과 같은 조건(glu_split, 코어 몫, 한 블록 여부)으로 glu_plan이 들어가는가.
    params: 계획이 줄 일정 인자(tok_block, ln_chunk, w_ring, ln_keep_d, x_bufs)."""
    xb = _x_bytes(spec)
    p = dict(params or {})
    T = inp.tokens * inp.batch
    split = glu_split(T, spec.dim, h.hidden, inp.lnc)
    hparts = inp.lnc if split == "hidden" else 1
    per_core = T if split == "hidden" else core_token_ranges(T, inp.lnc)[0][1]
    tb = p.get("tok_block")
    if split == "hidden" and tb is None:
        tb = -(-T // 64) * 64
    kind, _ = act_kind(*glu_act(h))
    got = glu_plan(spec.dim, h.hidden, inp.batch, kind, h.norm, tb, p.get("ln_chunk"), p.get("w_ring"),
                   p.get("ln_keep_d"), budget, xb, True, xb, h.bias, hparts, p.get("x_bufs"),
                   single_block=per_core <= 512)
    tb, lc, wr, keep, xbufs, need = got
    return need <= budget, (f"ffn_glu_fm split {split}, tok_block {tb} ln_chunk {lc} w_ring {wr} x_bufs {xbufs}: "
                            f"{need} B")


def _ffn_fits(spec, h, inp, budget):
    if h.kind == "glu":
        return _glu_fits(spec, h, inp, budget)
    xb = _x_bytes(spec)
    w_ring = X32_W_RING if xb == 4 else 4
    tb, _, keep, need = ffn_plan(spec.dim, h.hidden, inp.batch, None, None, w_ring, budget, xb, True, xb)
    return need <= budget, f"ffn_half_fm tok_block {tb} keep_d {keep}: {need} B"


# ---------------------------------------------------------------- 계획

def plan_block(spec, inp, self_score_max=None, cross_score_max=None, barriers="split", budget=SBUF_BYTES_TRN2,
               table=_measured, rung=None, rung_of=None, compiler_halves=(), size_limit_gb=None, head_groups=None):
    """블록 하나의 일정. self_score_max / cross_score_max: 이 블록의 셀프 / 비융합 크로스 어텐션 상수(None이면 일반
    경로). 같은 블록 안에 셀프 절반이 여럿이면 같은 상수를 쓴다. rung: 사다리 칸(None이면 rung_of(명세, inp) ->
    (칸, 이유) 또는 None(rung_of(명세, inp, 셀프 상수, 크로스 상수)), 그다음 table.known_rungs()의 표(shape_key),
    없으면 default). compiler_halves: 일부러 컴파일러 경로로
    보낼 절반 번호들(시험용, 폴백으로 기록한다). size_limit_gb: 컴파일 크기 한도(None이면 table.COMPILE_LIMIT_GB,
    float("inf")면 크기로 칸을 바꾸지 않는다). head_groups: stages 칸의 셀프 어텐션 head 묶음 수(None이면 크기로 고른다.
    시험용으로 정해 줄 때는 rung="stages"와 같이)."""
    if rung is not None and rung not in RUNGS:
        raise ValueError(f"rung must be one of {RUNGS}, got {rung!r}")
    requested = rung is not None
    limit = float(table.COMPILE_LIMIT_GB if size_limit_gb is None else size_limit_gb)
    if type(spec) is not BlockSpec:
        raise TypeError("spec must be BlockSpec")
    if len(spec.halves) > MAX_HALVES:
        raise ValueError(f"the generator has slots for {MAX_HALVES} halves")
    notes, fallbacks = [], []
    halves = list(spec.halves)
    compiler = {}                # 절반 번호 -> 이유
    params = {}                  # 절반 번호 -> {커널: {인자: 값}}

    def const(c, what):
        if c is not None and float(c) > WINDOW:
            notes.append(f"{what}: score_max {float(c):.3f} > window {WINDOW} -> general path")
            return None
        return c

    s_max = const(self_score_max, "self attention")
    c_max = const(cross_score_max, "cross attention")

    forced = {int(i) for i in compiler_halves}
    for i, h in enumerate(halves):
        if i in forced:
            compiler[i] = "forced to the compiler path (compiler_halves)"
            continue
        why = _unsupported(h)
        if why is not None:
            compiler[i] = f"no kernel yet: {why}"
            continue
        if type(h) is AttnHalf:
            if h.kind == "cross" and h.fused:
                F = h.heads * h.head_dim
                if not cross_half_fits(spec.dim, F, h.head_dim, inp.n_ctx, inp.batch, cores=inp.lnc,
                                       x_bytes=_x_bytes(spec)):
                    h = dataclasses.replace(h, fused=False)
                    halves[i] = h
                    notes.append(f"half {i}: cross_half_fm does not fit (context {inp.n_ctx}, batch {inp.batch}) "
                                 "-> attn_front_fm(q) + attention2_fm + attn_back_fm")
            if h.kind == "cross" and h.fused:
                continue                 # 융합 커널은 자기 계획 함수로 자동(cross_half_fits가 본 것과 같다)
            ok, msg = _front_fits(spec, h, budget)
            if not ok:
                compiler[i] = f"SBUF: {msg} > {budget} B"
                continue
            bp, msg = _back_params(spec, h, inp, budget)
            if bp is None:
                compiler[i] = f"SBUF: {msg}"
                continue
            if bp:
                params.setdefault(i, {})["attn_back_fm"] = bp
                notes.append(f"half {i}: {msg}")
        elif type(h) is FfnHalf:
            ok, msg = _ffn_fits(spec, h, inp, budget)
            if not ok:
                compiler[i] = f"SBUF: {msg} > {budget} B"
    # 측정으로 고른 일정 인자(table.STAGE_PARAMS)는 지금 비어 있다. 생기면 여기서 조건을 보고 params에 넣는다.

    # 커널로 도는 절반의 묶음: 컴파일러 절반에서 끊는다
    groups, cur = [], []
    for i in range(len(halves)):
        if i in compiler:
            if cur:
                groups.append(tuple(cur))
                cur = []
            groups.append(("compiler", i))
        else:
            cur.append(i)
    if cur:
        groups.append(tuple(cur))
    base_groups = list(groups)
    eff = dataclasses.replace(spec, halves=tuple(halves))
    key = kernel_key(eff, inp, s_max, c_max)
    for i, why in sorted(compiler.items()):
        fallbacks.append(("compiler", (i,), why))

    # 사다리 칸
    why = None
    if rung is None:
        found = rung_of(eff, inp, s_max, c_max) if rung_of is not None else None
        if found is None:
            found = table.known_rungs().get(shape_key(eff, inp))
        rung, why = found if found is not None else ("default", None)
    else:
        why = "requested"
    kernel_halves = tuple(i for g in groups if not (g and g[0] == "compiler") for i in g)
    relax = {}
    if rung == "relaxed":
        relax = {k: dict(v) for k, v in table.RELAX_PARAMS.items()
                 if any(k in half_stages(halves[i]) for i in kernel_halves)}
        if not relax:
            notes.append("relaxed: no relaxation registered for this block's stage kernels -> split")
            rung = "split"
    if rung == "split":
        split_groups = []
        for g in groups:
            if g and g[0] != "compiler" and len(g) >= 2:
                split_groups += [g[:1], g[1:]]
            else:
                split_groups.append(g)
        groups = split_groups

    # 컴파일 크기(규칙 6): 생성기 프로그램 하나라도 한도를 넘으면 컴파일하지 않고 stages로
    size = {"limit_gb": limit}
    spath = "fast" if s_max is not None else "general"
    cpath = "fast" if c_max is not None else "general"
    progs = [g for g in groups if not (g and g[0] == "compiler")]
    if rung != "stages" and progs:
        est = max(program_gb([halves[i] for i in g], inp, table.COMPILE_SIZE, spath, cpath) for g in progs)
        size["program_gb"] = round(est, 2)
        if est > limit and not requested:
            why = (f"size_estimate: {rung} program {est:.1f} GB > limit {limit:g} GB "
                   f"(measured.COMPILE_SIZE); compiling is not attempted")
            notes.append(why)
            size["by_size"] = True
            size["rung_before_size"] = rung
            rung = "stages"
            relax = {}
            groups = list(base_groups)           # split으로 나눈 것을 되돌린다(stages는 묶음마다 단계를 따로 부른다)
        elif est > limit:
            notes.append(f"size_estimate: {rung} program {est:.1f} GB > limit {limit:g} GB, kept (rung requested)")
    n_groups = 1
    if rung == "stages":
        selfs = [h for i in kernel_halves for h in (halves[i],) if type(h) is AttnHalf and h.kind == "self"]
        if head_groups is not None:
            n_groups = int(head_groups)
            if selfs and n_groups not in head_group_choices(selfs[0].heads, inp.lnc):
                raise ValueError(f"head_groups {n_groups} is not one of {head_group_choices(selfs[0].heads, inp.lnc)} "
                                 f"(heads {selfs[0].heads}, lnc {inp.lnc})")
            size["head_groups_requested"] = n_groups
        elif selfs:
            target = float(table.HEAD_GROUP_TARGET_GB)
            n_groups, gb = choose_head_groups(selfs[0], inp, target, table.COMPILE_SIZE, spath)
            size["attention_call_gb"] = round(gb, 2)
            size["attention_path"] = spath
            size["head_group_target_gb"] = target
            if gb > target:
                # 목표와 한도 사이는 허용하고 기록한다(한도를 넘는 것은 아래에서 오류)
                size["attention_over_target"] = True
                notes.append(f"size_estimate: attention2_fm with {selfs[0].heads // n_groups} heads per group is still "
                             f"{gb:.1f} GB > target {target:g} GB")
        ests = []                # (추정 GB, 절반 번호, 커널, 한 호출의 head 수, 경로)
        for i in kernel_halves:
            h = halves[i]
            for k in half_stages(h):
                path = (spath if h.kind == "self" else cpath) if k == "attention2_fm" else None
                hh = (h.heads // n_groups if h.kind == "self" else h.heads) if k == "attention2_fm" else None
                ests.append((stage_gb(k, h, inp, heads=hh, size=table.COMPILE_SIZE, path=path or "general"),
                             i, k, hh, path))
        worst = max(ests, default=None, key=lambda e: e[0])
        stage_max = worst[0] if worst else 0.0
        size["stage_gb"] = round(stage_max, 2)
        size["head_groups"] = n_groups
        if stage_max > limit:
            gb, i, k, hh, path = worst
            if k != "attention2_fm":
                what = f"half {i} {k} (head groups do not split it)"
            elif halves[i].kind == "self":
                finest = head_group_choices(halves[i].heads, inp.lnc)[-1]
                what = (f"half {i} {k} ({path} path, {hh} heads per call, {n_groups} head group(s); the finest "
                        f"grouping of {halves[i].heads} heads at lnc {inp.lnc} is {finest} group(s))")
            else:
                what = f"half {i} {k} ({path} path, cross attention is not split into head groups)"
            msg = (f"compile size: on the stages rung {what} is estimated at {gb:.1f} GB > limit {limit:g} GB "
                   f"(measured.COMPILE_SIZE; tokens {inp.tokens}, batch {inp.batch}, lnc {inp.lnc}, mask tail "
                   f"{inp.mask_tail})")
            if head_groups is None:
                raise CompileSizeError(msg + ". No rung fits under the limit; compiling is not attempted")
            notes.append(msg + ", kept (head_groups requested)")
        if n_groups > 1 and selfs:
            notes.append(f"stages: self attention in {n_groups} head groups of {selfs[0].heads // n_groups}")
    elif head_groups is not None and int(head_groups) != 1:
        raise ValueError("head_groups applies to the stages rung only")
    if rung != "default":
        fallbacks.append((rung, kernel_halves, why or ""))

    segments = []
    for g in groups:
        if g and g[0] == "compiler":
            segments.append(Segment(kind="compiler", halves=(g[1],), reason=compiler[g[1]]))
            continue
        sub = dataclasses.replace(eff, halves=tuple(halves[i] for i in g))
        sm = {}
        pr = {}
        for j, i in enumerate(g):
            h = halves[i]
            if type(h) is AttnHalf and "attention2_fm" in half_stages(h):
                c = s_max if h.kind == "self" else c_max
                if c is not None:
                    sm[j] = c
                tk = inp.tokens if h.kind == "self" else inp.n_ctx
                kw, note = _attention2_params("fast" if c is not None else "general", tk, table)
                if kw:
                    pr[(j, "attention2_fm")] = kw
                if note:
                    notes.append(f"half {i}: {note}")
            for kname, kw in params.get(i, {}).items():
                pr[(j, kname)] = kw
            for kname in half_stages(h):
                if kname in relax:
                    pr[(j, kname)] = {**pr.get((j, kname), {}), **relax[kname]}
        T = inp.tokens * inp.batch
        plan = simple_plan(sub, score_max=sm, barriers=barriers, params=pr, mask_tail=inp.mask_tail, n_tokens=T,
                           n_cores=inp.lnc)
        check_plan(sub, plan, T, inp.lnc)
        has_self = any(type(halves[i]) is AttnHalf and halves[i].kind == "self" for i in g)
        segments.append(Segment(kind="stages" if rung == "stages" else "kernel", halves=tuple(g), spec=sub, plan=plan,
                                head_groups=n_groups if (rung == "stages" and has_self) else 1))
    return BlockSchedule(segments=tuple(segments), fallbacks=tuple(fallbacks), notes=tuple(notes), rung=rung, key=key,
                         size=tuple(sorted(size.items())))


def required_barriers(plan, spec=None, n_tokens=None, n_cores=None):
    """계획에서 꼭 있어야 하는 장벽(분할이 바뀌거나 모르는 경계. 형상을 주면 그 형상의 실제 분할로)."""
    return split_changes(plan.stages, n_tokens, n_cores, spec)
