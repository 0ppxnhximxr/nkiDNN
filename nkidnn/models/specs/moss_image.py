"""MOSS-Image 블록 명세와 블록별 어텐션 상수. torch와 nki를 import하지 않는다.

블록 구성(`nkidnn/models/moss_image.py`, 공식 `MOSSImageTransformer`와 같다):

- 결합 블록 42개: 셀프 어텐션 절반(RMSNorm(가중치) -> 변조 -> q·k·v(bias 없음) -> head별 RMSNorm(가중치) ->
  4축 split-half RoPE -> 어텐션 -> 출력 projection -> gate·잔차)과 gate형 FFN 절반(RMSNorm(가중치) -> 변조 ->
  W_ug -> SiTU(β_g 4, β_u 25) -> W_down -> gate·잔차). 시퀀스는 [이미지 H·W | 텍스트 L] 하나다.
- 텍스트 블록 2개(프롬프트당 한 번): 변조·gate 없음, 모든 선형층에 bias. 정규화 가중치는 배선이 scale1p로 넘긴다.
- eps는 모두 1e-6, softmax scale은 1/sqrt(128)(커널 기본값이라 None).
- 잔차 dtype은 "fp32"가 기본이다(판정 2). 정규화 가중치와 변조는 커널 경로를 바꾸지 않으므로 명세에 없다.

키 마스크(`key_mask`)는 텍스트를 버킷 길이로 채울 때만 켠다(`text_bucket`, `joint_key_mask_values`). 시퀀스는
[이미지 H·W | 텍스트 유효 L | 채움]이고 채운 토큰은 시퀀스 끝 꼬리(`mask_tail`)에만 있다. 정확한 길이(채움 없음)면
`key_mask=False`다.

셀프 어텐션 상수의 기본값은 상수 하나다(`moss_shared_constants`, 주 세션 판정 2026-12-08, K2-T4 완료 뒤): 블록
40·41만 일반 경로, 나머지 40블록은 C′ = 42·ln2. 창을 양쪽으로 쓴다(아래 SHARED_C_PRIME의 설명). 그러면 블록 커널이
(해상도, 길이)마다 둘이다.

예전 규칙(`moss_self_constants`, M-T1의 구성, 지금은 `constants="per_block"`으로만 쓴다): K2-T4가 잰 1024²의 실측
점수 범위(블록: 관측 최대 점수, 최소 log-sum-exp)에서 "C′ ≥ 관측 최대"로 고른다. C′는 16·ln2 간격으로 올린 값이고,
log 분모 최소(= lse 최소 − C′)가 −50 이상이어야 빠른 경로다. 못 맞추거나 C′가 창(59)을 넘는 블록은 일반 경로(None).
"""

import dataclasses
import math

from nkidnn.spec import AttnHalf, BlockSpec, FfnHalf

MOSS_NUM_BLOCKS = 42
MOSS_TEXT_BLOCKS = 2
MOSS_UNCOND_SKIP = (22,)          # 비조건 통과가 건너뛰는 블록(공식 파이프라인 기본값)
MOSS_SITU = (4.0, 25.0)           # SiTU(u, g) = 4 tanh(g/4) σ(g) · 25 tanh(u/25)의 상수(가중치가 아니다)
MOSS_EPS = 1e-6


def moss_joint_block(residual="fp32", key_mask=False, dim=3072, heads=24, head_dim=128, hidden=8192):
    """결합 블록 명세."""
    return BlockSpec(dim=dim, residual=residual, halves=(
        AttnHalf(kind="self", heads=heads, kv_heads=heads, head_dim=head_dim, norm="rms", norm_eps=MOSS_EPS,
                 qk_norm="rms", qk_norm_eps=MOSS_EPS, rope="split_half", qkv_bias=False, out_bias=False,
                 key_mask=key_mask, softmax_scale=None, fused=False),
        FfnHalf(norm="rms", norm_eps=MOSS_EPS, hidden=hidden, kind="glu", act="situ", act_params=MOSS_SITU,
                bias=False),
    ))


def moss_text_block(residual="fp32", key_mask=False, dim=3072, heads=24, head_dim=128, hidden=8192):
    """텍스트 블록 명세(변조·gate는 배선이 1·0 벡터나 None으로 넘긴다)."""
    return BlockSpec(dim=dim, residual=residual, halves=(
        AttnHalf(kind="self", heads=heads, kv_heads=heads, head_dim=head_dim, norm="rms", norm_eps=MOSS_EPS,
                 qk_norm="rms", qk_norm_eps=MOSS_EPS, rope="split_half", qkv_bias=True, out_bias=True,
                 key_mask=key_mask, softmax_scale=None, fused=False),
        FfnHalf(norm="rms", norm_eps=MOSS_EPS, hidden=hidden, kind="glu", act="situ", act_params=MOSS_SITU,
                bias=True),
    ))


MOSS_JOINT_BLOCK = moss_joint_block()
MOSS_TEXT_BLOCK = moss_text_block()


def block_spec_from_config(cfg, residual="fp32", key_mask=False):
    """기준 구현의 설정(`MossImageConfig`)에서 (결합 블록, 텍스트 블록) 명세."""
    kw = dict(residual=residual, key_mask=key_mask, dim=cfg.dim, heads=cfg.num_heads, head_dim=cfg.head_dim,
              hidden=cfg.ffn_dim)
    if (float(cfg.situ_gate_beta), float(cfg.situ_hidden_beta)) != MOSS_SITU or float(cfg.norm_eps) != MOSS_EPS:
        raise NotImplementedError("MOSS constants differ from the spec (SiTU betas or eps)")
    return moss_joint_block(**kw), moss_text_block(**kw)


# ---------------------------------------------------------------- 블록별 어텐션 상수

# K2-T4(2026-12-08, 1024²): 블록 -> (관측 최대 점수, 최소 log-sum-exp). 이미지 8장(텍스트 12~4096토큰) × 스텝
# 0·10·25·40·49 × 조건·비조건, GPU 인스턴스의 CPU FP32. 주 세션이 M-T1 지시에 옮겨 준 표다. "t0", "t1"은 텍스트 블록.
SCORE_RANGE_1024 = {
    0: (11.8, 4.96), 1: (22.8, 3.41), 2: (20.2, 3.08), 3: (19.4, 2.85), 4: (33.2, 2.19), 5: (24.0, 4.31),
    6: (27.9, 3.30), 7: (24.0, 5.10), 8: (31.3, 1.84), 9: (36.2, 4.69), 10: (37.0, 3.14), 11: (22.4, 1.19),
    12: (36.5, 3.62), 13: (37.3, 1.94), 14: (25.1, 1.84), 15: (35.3, 0.39), 16: (34.5, 2.52), 17: (32.9, 0.33),
    18: (24.0, 2.44), 19: (23.9, 2.27), 20: (32.3, 1.21), 21: (25.2, 3.49), 22: (23.2, 5.79), 23: (30.7, 4.70),
    24: (30.1, 4.13), 25: (37.5, 2.22), 26: (35.1, 3.52), 27: (33.5, 2.71), 28: (34.2, 4.13), 29: (34.7, 4.84),
    30: (33.9, 5.25), 31: (54.5, 8.20), 32: (33.9, 9.19), 33: (41.5, 6.94), 34: (53.5, 6.40), 35: (44.9, 7.52),
    36: (57.4, 2.05), 37: (48.4, 4.08), 38: (73.9, -1.39), 39: (45.9, 5.03), 40: (365.4, -86.0), 41: (598.3, -17.7),
    "t0": (13.7, 2.50), "t1": (12.9, 3.32),
}

LN2 = math.log(2.0)
WINDOW = 59.0          # 빠른 경로 창(planner.WINDOW와 같다)
STEP = 16 * LN2        # 상수 간격(주 세션 지시)
LSE_FLOOR = -50.0      # log 분모 최소의 하한(한계 −60에 여유 10)


def self_constant(max_score, lse_min, step=STEP, window=WINDOW, floor=LSE_FLOOR):
    """한 블록의 (C, C′, 이유). C는 커널에 넘길 값, C′는 커널이 쓰는 값(attention2_fm은 C를 ln2 배수로 올린다).

    C′ = max_score를 step 배수로 올린 값. 빠른 경로가 안 되면 C, C′ = None(일반 경로).
    C는 C′보다 ln2/2 작게 둔다: 커널의 올림(ceil(C/ln2)·ln2)이 부동소수점 오차로 한 칸 더 올라가지 않게.
    """
    k = max(1, math.ceil(max_score / step))
    c_prime = k * step
    if c_prime > window:
        return None, None, f"C' {c_prime:.2f} > window {window}"
    if lse_min - c_prime < floor:
        return None, None, f"log denominator min {lse_min - c_prime:.2f} < {floor}"
    c = (16 * k - 0.5) * LN2
    assert math.ceil(c / LN2) * LN2 == c_prime or abs(math.ceil(c / LN2) * LN2 - c_prime) < 1e-9
    return c, c_prime, f"C' {c_prime:.2f}, log denominator min {lse_min - c_prime:.2f}"


def moss_self_constants(table=None, step=STEP, window=WINDOW, floor=LSE_FLOOR, num_blocks=MOSS_NUM_BLOCKS):
    """결합 블록별 (C 또는 None) 목록과 기록. -> (consts [num_blocks], notes {블록: 이유})."""
    table = SCORE_RANGE_1024 if table is None else table
    consts, notes = [], {}
    for i in range(num_blocks):
        if i not in table:
            consts.append(None)
            notes[i] = "no measured score range -> general path"
            continue
        c, _, why = self_constant(*table[i], step=step, window=window, floor=floor)
        consts.append(c)
        notes[i] = why
    return consts, notes


# 상수 하나(주 세션 판정, 2026-12-08, K2-T4 완료 뒤): 블록 40·41을 뺀 결합 40블록을 C′ = 42·ln2(29.11)로 덮고 40·41만
# 일반 경로. "C′ ≥ 관측 최대" 규칙을 버리고 창을 양쪽으로 쓴다(softmax는 이동에 불변이라 넘침·밑넘침만 없으면 같다).
# 1024² 실측으로 아래 여유 약 29.5(최소 log 분모 약 −30.5), 위로 관측 최대가 C′를 최대 44.8 넘는다(P ≤ e^44.8, bf16·fp32
# 범위 안). 1456²·2048²도 같은 값이다(K2-T4). 그러면 블록 커널 종류가 (해상도, 길이)마다 둘(빠른, 일반)이다.
SHARED_C_PRIME = 42 * LN2
SHARED_GENERAL = (40, 41)


def moss_shared_constants(num_blocks=MOSS_NUM_BLOCKS, c_prime_ln2=42, general=SHARED_GENERAL):
    """결합 블록별 C(커널에 넘길 값) 목록: general의 블록은 None(일반 경로), 나머지는 C′ = c_prime_ln2·ln2가 되게
    (c_prime_ln2 − 0.5)·ln2(커널의 ln2 배수 올림이 부동소수점으로 한 칸 더 올라가지 않게)."""
    c = (c_prime_ln2 - 0.5) * LN2
    assert math.ceil(c / LN2) == c_prime_ln2
    return [None if i in general else c for i in range(num_blocks)]


def text_self_constants(table=None, step=STEP, window=WINDOW, floor=LSE_FLOOR, num_blocks=MOSS_TEXT_BLOCKS):
    table = SCORE_RANGE_1024 if table is None else table
    return [self_constant(*table[f"t{j}"], step=step, window=window, floor=floor)[0] if f"t{j}" in table else None
            for j in range(num_blocks)]


# ---------------------------------------------------------------- 버킷과 키 마스크

@dataclasses.dataclass(frozen=True)
class TextBucket:
    """텍스트 길이 버킷. valid: 실제 길이 L, length: 버킷 길이(채운 뒤), tail: 마스크가 0일 수 있는 꼬리 key 수(계획의
    정적 값. 버킷마다 하나라 실제 길이가 달라도 커널이 같다). 정확한 길이면 length = valid, tail = 0."""
    valid: int
    length: int
    tail: int

    @property
    def padded(self):
        return self.length - self.valid


def text_bucket(valid, buckets=None):
    """실제 텍스트 길이 -> TextBucket.

    buckets: None이면 정확한 길이(채움 없음, 마스크 없음). 정수 g면 g의 배수로 올리고 꼬리는 g(채운 토큰은 g개 미만).
    길이 목록이면 valid 이상인 가장 작은 값이고 꼬리는 그 값과 바로 아래 값의 차(그 버킷의 valid는 아래 값보다 크다)."""
    valid = int(valid)
    if valid < 1:
        raise ValueError("text length must be >= 1")
    if not buckets:
        return TextBucket(valid=valid, length=valid, tail=0)
    if isinstance(buckets, int):
        g = int(buckets)
        if g < 1:
            raise ValueError("bucket granularity must be >= 1")
        length = -(-valid // g) * g
        return TextBucket(valid=valid, length=length, tail=min(g, length))
    prev = 0
    for b in sorted({int(b) for b in buckets}):
        if valid <= b:
            return TextBucket(valid=valid, length=b, tail=b - prev)
        prev = b
    raise ValueError(f"text length {valid} is longer than the largest bucket {max(buckets)}")


def joint_key_mask_values(image_tokens, bucket):
    """결합 블록의 키 마스크 값 [image_tokens + bucket.length] (1 유효, 0 채움)와 mask_tail(샘플당 꼬리 key 수).
    계약(값 0/1, 꼬리 밖 모두 1, 유효 키 1개 이상, 꼬리 128타일 이하)은 실행기가 장치로 올리기 전에
    block_gen.check_key_mask로 확인한다."""
    vals = [1.0] * (image_tokens + bucket.valid) + [0.0] * bucket.padded
    return vals, bucket.tail
