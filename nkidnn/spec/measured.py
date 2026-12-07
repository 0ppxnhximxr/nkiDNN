"""계획기(nkidnn/spec/planner.py)가 쓰는 측정 자료. 커밋하는 작은 표이고 값마다 출처를 적는다.

로컬 결과 파일에 기대지 않는다. 측정이 바뀌면 이 파일을 고친다(출처와 날짜를 같이).
"""

# ---------------------------------------------------------------- 한 커널로 컴파일되지 않는 것으로 알려진 구성
#
# 계획기는 여기에 맞는 블록을 생성기 호출 여럿으로 나누고(split) 폴백으로 기록한다. 원인이 고쳐지면 지운다.
# 항목: name, match(spec, inp, self_kernel) -> bool, split(spec) -> 절반 번호 묶음들, error, source


def _anima_width_a2_bf16(spec, inp, self_kernel):
    """Anima 폭(D 2048, 셀프 head 16·dh 128), attention2_fm, bf16 잔차, 그리고 배치 2 이상이거나 샘플 토큰 수가
    두 코어에 고르게 나뉘지 않는(B*L이 128의 배수가 아닌) 경우."""
    if spec.dim != 2048 or spec.residual != "bf16" or self_kernel != "attention2_fm":
        return False
    if len(spec.halves) < 3:
        return False                     # 절반 둘씩은 모두 컴파일됐다(아래 source)
    uneven = (inp.batch * inp.tokens) % 128 != 0
    return inp.batch >= 2 or uneven


def _split_first_half(spec):
    """첫 절반(셀프 어텐션)만 따로, 나머지를 함께."""
    return ((0,), tuple(range(1, len(spec.halves))))


KNOWN_SINGLE_KERNEL_FAILURES = (
    dict(
        name="a2_bf16_anima_width",
        match=_anima_width_a2_bf16,
        split=_split_first_half,
        error="neuronx-cc NCC_EGCA111 (SBUF allocation failed, 'Spilling is disabled for kernels')",
        source=("2026-12-07 L-T2, Trn2 nki.execute, LNC 2: dit_block_fused_fm(attn='a2')와 block_gen_fm 둘 다 "
                "Anima 배치 2 bf16(L 4096)과 배치 1 bf16(L 4160)에서 실패. K1 이전 main 소스에서도 같은 memloc. "
                "attn='fm'은 배치 2 bf16에서 컴파일된다. 생성기로 절반 둘씩(셀프, 크로스+FFN, 셀프+크로스, 셀프+FFN)은 "
                "배치 2 bf16에서 모두 컴파일된다. fp32 잔차는 배치 2·L 4160에서 컴파일된다. 원인 규명은 K2 트랙(attention2)"),
    ),
)


# ---------------------------------------------------------------- attention2_fm의 SBUF(호스트 미리 보기가 없다)
#
# attention2_fm은 SBUF 양을 커널 안에서만 센다(A2Shape가 nl.tile_size를 읽는다). 그래서 길이별로 들어가는 인자를
# 추적(compile to BIR, 커널 assert)으로 재서 적어 둔다. SBUF는 key 길이에 따라 늘고(K/V 버퍼) head 수와는 무관하다.
# 항목: (경로, 인자, 들어간다고 확인한 가장 긴 key 길이). 계획기는 경로마다 위에서부터 보고 key 길이가 확인한
# 길이 이하인 첫 항목을 쓴다(인자가 빈 것이 커널 기본값). 모든 항목보다 길면 마지막 항목을 쓰고 "확인 안 됨"을 적는다.
# 성능은 재지 않았다(기본값보다 느릴 수 있다. 긴 시퀀스의 인자 조율은 K2 트랙 몫).
ATTENTION2_SBUF = (
    ("fast", {}, 16896),
    ("fast", {"n_kv": 1}, 20480),
    ("general", {}, 12377),
    ("general", {"kblock": 16}, 16896),
    ("general", {"n_kv": 1}, 20480),
)
ATTENTION2_SBUF_SOURCE = (
    "2026-12-08 L-T3, WSL nki 0.8.0 추적(scripts/remote/spec_plan_check.py trace, head 2, LNC 2): 기본값은 빠른 경로 "
    "N 16896까지, 일반 경로 N 12377까지 들어가고 일반 경로 N 16512(232,884 B), 빠른 경로 N 20480(237,056 B)에서 "
    "넘친다. 일반 경로 kblock 16은 N 16896까지(N 20480에서 239,952 B), n_kv 1은 두 경로 모두 N 20480까지 들어간다. "
    "kblock 8, chunk_q 1024는 N 20480에서 넘친다")


# ---------------------------------------------------------------- 단계 일정 인자(측정으로 고른 값)
#
# {(커널 이름, 조건 이름): {인자: 값}}. 지금은 비어 있다: 모든 단계가 커널의 기본값·자동 계획을 쓴다(Anima는 지금
# KernelDiT와 같아야 하므로 기본값이 기준이다). 측정으로 더 빠른 값을 찾으면 여기에 출처와 같이 넣는다.
STAGE_PARAMS = {}
