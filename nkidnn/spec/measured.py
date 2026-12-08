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


# 이미 아는 구성의 칸: {shape_key: (칸, 이유)}. 모델 명세 모듈(예: nkidnn/models/specs/anima.py)이 import될 때
# register_known_rung으로 올린다(명세 층이 모델 층을 import하지 않게: 리뷰 권고). 그 명세를 만들려면 그 모듈을
# import해야 하므로, 계획기가 그 명세를 볼 때는 늘 올라 있다.
_KNOWN_RUNGS = {}


def register_known_rung(key, rung, reason):
    """key: planner.shape_key(명세, PlanInput)와 같은 꼴 (명세 키, 샘플당 토큰, 배치, lnc, context 길이)."""
    _KNOWN_RUNGS[tuple(key)] = (rung, reason)


def known_rungs():
    """이미 아는 구성의 칸 {shape_key: (칸, 이유)}(등록된 것 전부)."""
    return dict(_KNOWN_RUNGS)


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


# ---------------------------------------------------------------- 컴파일 크기(호스트 메모리) 추정
#
# 큰 길이에서는 "컴파일해 보고 실패하면 내려간다"가 통하지 않는다: 시도 자체가 호스트 메모리를 다 쓴다(head 24, N 20480의
# attention2_fm 한 호출이 84 GB를 넘어 중단). 그래서 계획기는 프로그램마다 컴파일 최대 RSS를 추정하고(planner.program_gb),
# 한도(COMPILE_LIMIT_GB)를 넘으면 컴파일하지 않고 stages 칸 + 어텐션 head 묶음으로 간다.
#
# 추정식(COMPILE_SIZE):
#   attention2_fm 한 호출   gb_per_attn_slot × 코어당 슬롯. 코어당 슬롯 = ceil(B·H·ceil(Lq/q_block) / LNC) × ceil(Lk/k_tile)
#                           (컴파일 RSS가 코어당 (head, query 단위) × key 타일 수에 비례한다: K2-T6)
#   토큰 단계 한 호출        gb_per_token × 코어당 토큰 ceil(B·L / LNC) (앞단·뒷단·크로스 절반·FFN이 같다고 둔다)
#   생성기 프로그램(블록 커널) fused_factor × (그 안 단계들의 합). 장벽 검사 컴파일(실행기가 처음 부를 때 하는 것)의 값이다
# 상수는 아래 COMPILE_POINTS(실측)로 맞췄다. rules 게이트가 이 점들을 추정식으로 다시 계산해 본다.
COMPILE_LIMIT_GB = 36.0
# stages 칸의 head 묶음은 위 한도가 아니라 어텐션 호출 하나의 추정이 HEAD_GROUP_TARGET_GB 이하인 가장 작은 묶음 수로
# 고른다(HEAD_GROUP_TARGET_SOURCE). 묶음을 잘게 해도 실행 비용은 작고 컴파일 시간·메모리는 묶음 크기에 비례한다.
HEAD_GROUP_TARGET_GB = 17.0
HEAD_GROUP_TARGET_SOURCE = (
    "2026-12-08 주 세션 판정: 칩에서 확인된 점 attention2_fm head 4 @ N 20480(16 GB, 3.5분)에 맞춘다(head 8은 33 GB, 15분). "
    "묶음을 잘게 해도 실행 비용은 호출당 약 0.03 ms + v 열 뷰 0.08~0.1 ms뿐이다(K2·K1 측정). 이 목표로 MOSS 16512는 "
    "head 6씩 4묶음, 20480은 head 4씩 6묶음, 1456² + 텍스트 4096(12377)은 head 8씩 3묶음이다(rules 게이트가 확인)")
COMPILE_SIZE = {
    "gb_per_attn_slot": 1.3e-3,
    "gb_per_token": 3.5e-4,
    "fused_factor": 1.43,
    "q_block": 512,
    "k_tile": 128,
}
# (이름, 프로그램 꼴 dict, 실측 최대 RSS GB(None이면 재지 않음), 컴파일 결과, 출처)
#   꼴: kind "attention"(B, H, Lq, Lk, lnc) | "token"(T, lnc) | "block"(B, H, L, n_token_stages, lnc: 셀프 어텐션 하나와
#   토큰 단계 n개를 담은 생성기 프로그램)
COMPILE_POINTS = (
    ("attention2_fm head 4, N 20480", {"kind": "attention", "B": 1, "H": 4, "Lq": 20480, "Lk": 20480, "lnc": 2},
     16.0, "ok, 3.5 min", "2026-12-08 K2-T6(c1/k2-attn 564f97b) 컴파일 최대 RSS"),
    ("attention2_fm head 8, N 20480", {"kind": "attention", "B": 1, "H": 8, "Lq": 20480, "Lk": 20480, "lnc": 2},
     33.0, "ok, 15 min", "2026-12-08 K2-T6 컴파일 최대 RSS"),
    ("attention2_fm head 24, N 20480", {"kind": "attention", "B": 1, "H": 24, "Lq": 20480, "Lk": 20480, "lnc": 2},
     None, "aborted above 84 GB", "2026-12-08 K2-T6(84 GB를 넘어 중단)"),
    ("attn_front_fm MOSS (D 3072), N 16512", {"kind": "token", "T": 16512, "lnc": 2},
     2.9, "ok, 61-76 s", "2026-12-08 K1-T8 k1_t8_compile.sh(/usr/bin/time -v)"),
    ("MOSS joint block (block_gen_fm, barrier check), N 8192",
     {"kind": "block", "B": 1, "H": 24, "L": 8192, "n_token_stages": 3, "lnc": 2},
     29.0, "ok, 1347-1698 s", "2026-12-08 M-T1 moss_trn2_pass.py bcheck(장벽 검사 컴파일)"),
    ("MOSS joint block (block_gen_fm, barrier check), N 4158",
     {"kind": "block", "B": 1, "H": 24, "L": 4158, "n_token_stages": 3, "lnc": 2},
     None, "ok, 251-265 s", "2026-12-08 M-T1(RSS는 재지 않음)"),
)
COMPILE_SIZE_SOURCE = (
    "2026-12-08 L-T6: K2-T6의 attention2_fm 두 점(head 4·8, N 20480: 16 GB, 33 GB)으로 슬롯당 1.3e-3 GB, K1-T8의 앞단 "
    "N 16512(2.9 GB, 코어당 8256토큰)로 토큰당 3.5e-4 GB, M의 결합 블록 N 8192 장벽 검사 컴파일(29 GB: 어텐션 16.0 + 토큰 "
    "단계 셋 4.3 = 20.3 GB의 1.43배)로 생성기 배율 1.43. 한도 36 GB는 컴파일이 끝난 가장 큰 실측(33 GB, 15분)에 추정의 "
    "어긋남(점마다 ±10% 안)만큼 여유를 둔 값이다(인스턴스 메모리 124 GB, 20 GB 이상 컴파일은 bigcompile 잠금으로 하나씩). "
    "이 한도로 Anima 1024²·1536², MOSS 1024²(텍스트 4096까지)·1456²(텍스트 512까지)는 지금처럼 블록 하나 = 커널 하나이고, "
    "MOSS 1456² + 텍스트 4096(12377토큰)과 2048²는 stages + head 묶음이다. 뒷단·ffn_glu의 토큰당 값과 2048² 결합 블록은 "
    "재지 않았다(앞단과 같다고 둔다)")


# ---------------------------------------------------------------- 단계 일정 인자(측정으로 고른 값)
#
# {(커널 이름, 조건 이름): {인자: 값}}. 지금은 비어 있다: 모든 단계가 커널의 기본값·자동 계획을 쓴다(Anima는 지금
# KernelDiT와 같아야 하므로 기본값이 기준이다). 측정으로 더 빠른 값을 찾으면 여기에 출처와 같이 넣는다.
STAGE_PARAMS = {}
