"""계획기(nkidnn/spec/planner.py)가 쓰는 측정 자료. 커밋하는 작은 표이고 값마다 출처를 적는다.

로컬 결과 파일에 기대지 않는다. 측정이 바뀌면 이 파일을 고친다(출처와 날짜를 같이).
"""

# ---------------------------------------------------------------- 계획 사다리(planner.RUNGS)
#
# 계획기는 블록마다 사다리의 칸을 고른다: default(기본 계획) -> relaxed(절반 단계마다 등록한 "SBUF를 덜 쓰는 계획"
# 인자) -> split(블록을 생성기 호출 둘로) -> stages(단계 커널을 하나씩 따로). 컴파일이 SBUF 할당 실패(NCC_EGCA111,
# NCC_IBIR229)로 멈추면 실행기가 다음 칸으로 내려가고 고른 칸과 이유를 기록한다. 아래 표는 이미 아는 구성이라
# 실패하는 컴파일을 다시 하지 않고 바로 그 칸으로 간다.

# relaxed 칸: 단계 커널마다 SBUF를 덜 쓰는 일정 인자. 블록에 그 커널이 있으면 붙인다. 커널 종류마다 등록한다
# (ffn_glu_fm은 K3가 main에 오른 뒤). 출처는 RELAX_SOURCE.
RELAX_PARAMS = {
    "cross_half_fm": {"n_hn": 1},
    "ffn_glu_fm": {"ln_chunk": 128, "w_ring": 4, "x_bufs": 1},
}
RELAX_SOURCE = {
    "cross_half_fm": (
        "2026-12-08 K2(a2 블록 NCC_EGCA111 원인): cross_half_fm은 SBUF를 혼자 쓴다고 보고 예산의 97~99%까지 계획한다"
        "(호스트 계획 210,192 B / 212,984 B). 절반 여럿을 한 프로그램에 넣으면 스케줄러가 옮긴 이웃 절반의 버퍼가 겹쳐 "
        "할당이 실패한다. n_hn 1이면 Anima a2 블록이 배치 2 bf16과 토큰 4160 배치 1 bf16에서 컴파일되고 칩 출력이 "
        "fm 블록과 상대 L2 1.4e-5~1.7e-5(scripts/remote/a2_block_compile.py, K2 워크트리)"),
    "ffn_glu_fm": (
        "2026-12-08 L: glu_plan의 SBUF 손잡이 가운데 토큰 블록을 건드리지 않는 것만 가장 작은 값으로(정규화 덩어리 128, "
        "가중치 링 4, x 덩어리 버퍼 1). 토큰 블록은 은닉 나누기(토큰 512 이하)에서 토큰 수로 고정이라 넣지 않는다. "
        "기본 계획보다 SBUF를 덜 쓰는 것만 확인했다(glu_sbuf_bytes). 이 칸이 필요했던 구성과 시간은 아직 없다"),
}


def _anima_key(residual):
    from nkidnn.models.specs.anima import anima_block   # torch 없이 import된다
    return anima_block(residual).key()


def known_rungs():
    """이미 아는 구성의 칸: {(명세 키, 샘플당 토큰, 배치, lnc, context 길이): (칸, 이유)}. 명세 키는 계획기가 실제로
    쓰는 명세(크로스 융합 여부를 정한 뒤)의 BlockSpec.key()다."""
    a16 = _anima_key("bf16")
    fail = ("default fails: NCC_EGCA111 (2026-12-07 L-T2 nki.execute; 2026-12-08 K2 원인 규명: cross_half_fm이 "
            "SBUF 97~99%를 계획해 이웃 절반 버퍼와 겹친다)")
    return {
        (a16, 4096, 2, 2, 512): (KNOWN_B2_RUNG, fail + "; " + KNOWN_B2_WHY),
        (a16, 4160, 1, 2, 512): ("relaxed", fail + "; relaxed(n_hn 1) compiles (K2). split 대비 시간은 재지 않았다"),
    }


# 배치 2 bf16 Anima a2 블록의 칸: relaxed(n_hn 1, 커널 하나)와 split(호출 둘)의 블록 시간을 --perf 한 번에 번갈아 재서
# 빠른 쪽(scripts/remote/spec_block_check.py compile + rung-time).
KNOWN_B2_RUNG = "split"
KNOWN_B2_WHY = (
    "2026-12-08 L, Trn2 논리 코어 2, nrtpy device, --perf, 8라운드 x 20회 번갈아: relaxed 8.802 ms(커널 하나), "
    "split 8.725 ms(셀프 절반 3.900 + 크로스·FFN 4.825). split이 0.87% 빠르다. split의 값은 두 NEFF 시간의 합이라 "
    "호출 전환 비용(호출당 약 0.03 ms, 블록의 0.3%)이 빠져 있다. 그것을 더해도 split이 빠르다")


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
