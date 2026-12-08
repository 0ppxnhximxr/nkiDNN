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
# 추정식(COMPILE_SIZE). 실측보다 낮게 나오는 점이 없게 맞춘다(높은 것은 괜찮다. rules 게이트가 점마다 확인한다):
#   attention2_fm 한 호출(stages 칸의 단계 하나 = head 묶음 하나. 생성기 프로그램 안의 어텐션 몫도 같은 식)
#       경로 계수 × max(gb_per_attn_slot × 코어당 슬롯, attn_kt3 × 코어당 단위 × kt³)
#       코어당 단위 = ceil(B·H·ceil(Lq/q_block) / LNC), kt = ceil(Lk/k_tile), 코어당 슬롯 = 코어당 단위 × kt.
#       경로 계수 = 1(빠른 경로, 키 마스크 꼬리 k_tile 이하) | general_factor(일반 경로, 또는 빠른 경로라도 마스크 꼬리가
#       k_tile보다 긴 것: 그 꼴은 재지 않아서 일반 경로 계수로 높게 잡는다).
#       두 항이 서로 다른 구간을 덮는다. 슬롯 비례 항(19 GB ÷ 12288슬롯 ≈ 1.55e-3)은 짧은 길이(N 8192 head 24 19 GB,
#       N 16384 head 4 12 GB)를, kt³ 항은 N 20480 위(kt³ 항이 슬롯 비례보다 빨리 는다: N 16512 -> 20480에서 실측이
#       2.3배, 슬롯은 1.5배)를 덮는다. kt³ 항만으로는 짧은 길이를 크게 낮게 낸다(8192 head 24를 2.6 GB). 실측 점은 N
#       8192~20480이고 그 밖은 외삽이다.
#       general_factor 1.43은 같은 꼴(N, head)의 일반 경로 / 빠른 경로 실측 비의 최댓값이다(16512 head 4·8, 마스크 128).
#   토큰 단계 한 호출
#       gb_per_token × 코어당 토큰 ceil(B·L / LNC)(앞단 D 3072의 점 하나. 뒷단·크로스 절반·FFN·다른 폭도 같다고 둔다)
#   생성기 프로그램(블록 커널 하나, 장벽 검사 컴파일 = 실행기가 처음 부를 때 하는 것)
#       fused_factor × (어텐션 몫 + 토큰 단계들의 합). 배율은 결합 블록 N 8192의 점 하나로 맞췄다.
COMPILE_LIMIT_GB = 36.0
# stages 칸의 head 묶음은 위 한도가 아니라 어텐션 호출 하나의 추정이 HEAD_GROUP_TARGET_GB 이하인 가장 작은 묶음 수로
# 고른다(HEAD_GROUP_TARGET_SOURCE). 묶음을 잘게 해도 실행 비용은 작고 컴파일 시간·메모리는 묶음 크기에 비례한다.
# 가장 잘게 나눠도 단계 하나의 추정이 COMPILE_LIMIT_GB를 넘으면 계획기가 계획 단계에서 오류(planner.CompileSizeError)를
# 낸다(컴파일을 시도하지 않는다). 목표와 한도 사이는 허용하고 기록한다(size["attention_over_target"]).
HEAD_GROUP_TARGET_GB = 20.0
HEAD_GROUP_TARGET_SOURCE = (
    "2026-12-08 주 세션 판정: 높게 잡은 추정식에서도 칩에서 확인된 묶음 크기(attention2_fm head 4 @ N 20480: 16 GB, "
    "3.5분)가 나오도록 20 GB로 둔다(17에서 올림). 묶음을 잘게 해도 실행 비용은 호출당 약 0.03 ms + v 열 뷰 0.08~0.1 ms"
    "뿐이다(K2·K1 측정). 경로마다 따로 고른다(rules 게이트가 확인): MOSS 빠른 경로는 16512가 head 6씩 4묶음(19.8 GB), "
    "20480이 head 4씩 6묶음(19.8 GB), 12377(1456² + 텍스트 4096)이 head 8씩 3묶음(15.0 GB), 일반 경로는 16512가 head 4씩 "
    "6묶음, 20480이 head 2씩 12묶음, 12377이 head 6씩 4묶음")
COMPILE_SIZE = {
    "gb_per_attn_slot": 1.55e-3,
    "attn_kt3": 5.1e-8,
    "general_factor": 1.43,
    "gb_per_token": 3.6e-4,
    "fused_factor": 1.24,
    "q_block": 512,
    "k_tile": 128,
}
# (이름, 프로그램 꼴 dict, 실측 최대 RSS GB(None이면 재지 않음), 컴파일 결과, 출처)
#   꼴: kind "attention"(B, H, Lq, Lk, lnc, path "fast"|"general", mask_tail) | "token"(T, lnc) | "block"(B, H, L,
#   n_token_stages, lnc, path, mask_tail, cross_ctx: 셀프 어텐션 하나(cross_ctx가 있으면 key cross_ctx개짜리 크로스
#   어텐션 하나 더)와 토큰 단계 n개를 담은 생성기 프로그램)
#   결과가 "aborted above X GB"인 줄의 실측 값은 하한이다(추정이 그 값 이상이어야 한다). 결과가 "점 없음"인 줄은 재지
#   않은 꼴이다: 추정을 보여 줄 뿐 맞는지 모른다.
COMPILE_POINTS = (
    ("attention2_fm head 24, N 8192, fast", {"kind": "attention", "B": 1, "H": 24, "Lq": 8192, "Lk": 8192, "lnc": 2,
                                             "path": "fast", "mask_tail": 0},
     19.0, "ok, 5.6 min", "2026-12-08 K2 컴파일 최대 RSS(주 세션 전달)"),
    ("attention2_fm head 4, N 16384, fast", {"kind": "attention", "B": 1, "H": 4, "Lq": 16384, "Lk": 16384, "lnc": 2,
                                             "path": "fast", "mask_tail": 0},
     12.0, "ok, 6.6 min", "2026-12-08 K2 컴파일 최대 RSS(주 세션 전달). K2-T6 이전 커널의 측정이라 지금 커널과 다를 수 "
     "있다(같은 꼴 N 16512 head 4는 T6 뒤 7 GB). 그래도 덮는다"),
    ("attention2_fm head 4, N 20480, fast", {"kind": "attention", "B": 1, "H": 4, "Lq": 20480, "Lk": 20480, "lnc": 2,
                                             "path": "fast", "mask_tail": 0},
     16.0, "ok, 3.5 min", "2026-12-08 K2-T6(c1/k2-attn 564f97b) 컴파일 최대 RSS"),
    ("attention2_fm head 4, N 20480, general", {"kind": "attention", "B": 1, "H": 4, "Lq": 20480, "Lk": 20480,
                                                "lnc": 2, "path": "general", "mask_tail": 0},
     20.0, "ok", "2026-12-08 K2-T6 컴파일 최대 RSS(주 세션 전달)"),
    ("attention2_fm head 4, N 20480, general + mask 4096", {"kind": "attention", "B": 1, "H": 4, "Lq": 20480,
                                                            "Lk": 20480, "lnc": 2, "path": "general", "mask_tail": 4096},
     22.0, "ok", "2026-12-08 K2-T6 컴파일 최대 RSS(주 세션 전달)"),
    ("attention2_fm head 8, N 20480, fast", {"kind": "attention", "B": 1, "H": 8, "Lq": 20480, "Lk": 20480, "lnc": 2,
                                             "path": "fast", "mask_tail": 0},
     33.0, "ok, 15 min", "2026-12-08 K2-T6 컴파일 최대 RSS"),
    ("attention2_fm head 8, N 20480, general + mask 4096", {"kind": "attention", "B": 1, "H": 8, "Lq": 20480,
                                                            "Lk": 20480, "lnc": 2, "path": "general", "mask_tail": 4096},
     45.0, "ok", "2026-12-08 K2-T6 컴파일 최대 RSS(주 세션 전달)"),
    ("attention2_fm head 4, N 16512, fast", {"kind": "attention", "B": 1, "H": 4, "Lq": 16512, "Lk": 16512, "lnc": 2,
                                             "path": "fast", "mask_tail": 0},
     7.0, "ok", "2026-12-08 K2-T6 컴파일 최대 RSS(주 세션 전달)"),
    ("attention2_fm head 4, N 16512, general + mask 128", {"kind": "attention", "B": 1, "H": 4, "Lq": 16512,
                                                           "Lk": 16512, "lnc": 2, "path": "general", "mask_tail": 128},
     10.0, "ok", "2026-12-08 K2-T6 컴파일 최대 RSS(주 세션 전달)"),
    ("attention2_fm head 8, N 16512, fast + mask 128", {"kind": "attention", "B": 1, "H": 8, "Lq": 16512, "Lk": 16512,
                                                        "lnc": 2, "path": "fast", "mask_tail": 128},
     14.0, "ok", "2026-12-08 K2-T6 컴파일 최대 RSS(주 세션 전달)"),
    ("attention2_fm head 8, N 16512, general + mask 128", {"kind": "attention", "B": 1, "H": 8, "Lq": 16512,
                                                           "Lk": 16512, "lnc": 2, "path": "general", "mask_tail": 128},
     20.0, "ok", "2026-12-08 K2-T6 컴파일 최대 RSS(주 세션 전달)"),
    ("attention2_fm head 24, N 20480, fast", {"kind": "attention", "B": 1, "H": 24, "Lq": 20480, "Lk": 20480, "lnc": 2,
                                              "path": "fast", "mask_tail": 0},
     84.0, "aborted above 84 GB", "2026-12-08 K2-T6(84 GB를 넘어 중단)"),
    ("attn_front_fm MOSS (D 3072), N 16512", {"kind": "token", "T": 16512, "lnc": 2},
     2.9, "ok, 61-76 s", "2026-12-08 K1-T8 k1_t8_compile.sh(/usr/bin/time -v)"),
    ("MOSS joint block (block_gen_fm, barrier check), N 8192",
     {"kind": "block", "B": 1, "H": 24, "L": 8192, "n_token_stages": 3, "lnc": 2, "path": "fast", "mask_tail": 128},
     29.0, "ok, 1347-1698 s", "2026-12-08 M-T1 moss_trn2_pass.py bcheck(장벽 검사 컴파일)"),
    ("MOSS joint block (block_gen_fm, barrier check), N 4158",
     {"kind": "block", "B": 1, "H": 24, "L": 4158, "n_token_stages": 3, "lnc": 2, "path": "fast", "mask_tail": 128},
     None, "ok, 251-265 s", "2026-12-08 M-T1(RSS는 재지 않음)"),
    ("MOSS joint block, N 8793 (1456² + text 512)",
     {"kind": "block", "B": 1, "H": 24, "L": 8793, "n_token_stages": 3, "lnc": 2, "path": "fast", "mask_tail": 128},
     None, "점 없음", "재지 않음. 추정 34.5 GB가 한도(36) 바로 아래라 default다. 실제로 넘으면 이 꼴부터 손본다"),
    ("Anima block with cross attention (cross_half_fm), 1024² B2",
     {"kind": "block", "B": 2, "H": 16, "L": 4096, "n_token_stages": 4, "lnc": 2, "path": "fast", "mask_tail": 0},
     None, "점 없음", "재지 않음(Anima 블록 커널은 칩에서 컴파일되지만 RSS를 기록하지 않았다)"),
    ("Anima block, unfused cross (key 640), B4",
     {"kind": "block", "B": 4, "H": 16, "L": 4096, "n_token_stages": 5, "lnc": 2, "path": "fast", "mask_tail": 0,
      "cross_ctx": 640},
     None, "점 없음", "재지 않음. 추정 36.5 GB로 한도를 겨우 넘어 stages로 간다(주 세션 판정: 이 꼴은 stages)"),
    ("token stages other than attn_front_fm D 3072 (attn_back_fm, cross_half_fm, ffn_half_fm, ffn_glu_fm, D 2048)",
     {"kind": "token", "T": 16512, "lnc": 2},
     None, "점 없음", "재지 않음. 앞단 D 3072의 토큰당 값을 같이 쓴다"),
)
COMPILE_SIZE_SOURCE = (
    "2026-12-08 L-T6 리뷰 반영(두 번째, 주 세션 판정): attention2_fm 한 호출 = 경로 계수 × max(슬롯 비례, kt³ 항). 슬롯 "
    "비례 1.55e-3은 K2의 N 8192 head 24 점(19 GB, 12288슬롯)을, kt³ 항 5.1e-8은 K2-T6의 N 16512·20480 점들을 덮는다. "
    "일반 경로 계수 1.43은 같은 꼴의 일반/빠른 실측 비의 최댓값. K2의 점 11개 모두에서 추정 >= 실측(rules 게이트가 "
    "단언한다). 토큰당 3.6e-4 GB는 K1-T8의 앞단 N 16512(2.9 GB, 코어당 8256토큰) 이상이 되게, 생성기 배율 1.24는 M의 "
    "결합 블록 N 8192 장벽 검사 컴파일(29 GB: 어텐션 몫 19.05 + 토큰 단계 셋 4.42 = 23.47 GB의 1.24배 = 29.1 GB)로. "
    "한도 36 GB는 컴파일이 끝난 가장 큰 단독 실측(33 GB, 15분)에 여유를 둔 값이다(인스턴스 메모리 124 GB, "
    "20 GB 이상 컴파일은 bigcompile 잠금으로 하나씩). 이 한도로 Anima 1024²·1536², MOSS 1024²(텍스트 4096까지)·1456²"
    "(텍스트 512까지)는 지금처럼 블록 하나 = 커널 하나이고, MOSS 1456² + 텍스트 4096(12377토큰)과 2048²는 stages + "
    "head 묶음이다. 재지 않은 꼴은 COMPILE_POINTS의 \"점 없음\" 줄이다")


# ---------------------------------------------------------------- 단계 일정 인자(측정으로 고른 값)
#
# {(커널 이름, 조건 이름): {인자: 값}}. 지금은 비어 있다: 모든 단계가 커널의 기본값·자동 계획을 쓴다(Anima는 지금
# KernelDiT와 같아야 하므로 기본값이 기준이다). 측정으로 더 빠른 값을 찾으면 여기에 출처와 같이 넣는다.
STAGE_PARAMS = {}
