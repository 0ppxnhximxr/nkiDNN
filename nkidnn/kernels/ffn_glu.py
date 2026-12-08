"""gate형(GLU) feed-forward 반쪽을 한 커널로 융합한다(특징 우선 배치).

    h   = Norm(x) * scale1p + shift                 # Norm: RMSNorm 또는 affine 없는 LayerNorm(특징 축)
    g   = W_g h + b_g,   u = W_u h + b_u            # 첫 선형층(가지 둘)
    a   = act2(u, g)                                # SwiGLU: silu(g) * u
                                                    # SiTU:   bg tanh(g/bg) sigmoid(g) * bu tanh(u/bu)
    y   = W_d a + b_d
    out = x + gate * y

x는 [D, T](특징이 partition 축, 토큰이 free 축)이다. 정규화 입력 h와 은닉 a는 SBUF에만 있고 HBM에 내려가지
않는다. 모델을 모른다: 정규화 가중치, (1 + scale), shift, gate는 호스트가 특징별 벡터로 접어 넘긴다
(MOSS: scale1p = norm_w * (1 + scale_f), 텍스트 인코더: scale1p = 1 + w(fp32), shift = 0, gate = 1).

구조는 ffn_half_fm(nkidnn/kernels/ffn.py)을 바탕으로 한다: 토큰 블록마다 첫 선형층 -> 활성 -> 둘째 선형층,
가중치는 링 버퍼로 미리 읽고, 다음 블록의 정규화를 둘째 선형층 사이사이에 끼운다. 바뀐 곳:
- 첫 선형층 가중치는 (g_j, u_j) 타일을 번갈아 둔 [2H/128, 128, D/128, 128] 하나다(glu_tile_weight). 출력 타일을
  g_j, u_j 순서로 쌓으므로 g_j의 활성 함수(ScalarE)가 u_j의 행렬곱과 겹친다.
- 활성(K3-T1 칩 탐침, scripts/remote/act_table_probe.py). ScalarE가 PSUM을 읽어 fp32로 쓰고 VectorE가 곱해
  bf16 a를 쓴다(반올림은 a에서 한 번).
    SiTU, bg == 4: ScalarE situ4(g + b_g), tanh(u/bu + b_u/bu)(같은 활성 함수 표 situ4_and_others),
                   VectorE (t * bu) * s.
                   situ4는 nki.experimental.situ4다(NKI 0.8.0, "experimental, subject to change"). SDK를 올리면
                   다시 확인한다.
    SiTU, 그 밖:   ScalarE tanh(g/bg + b_g/bg), sigmoid(g + b_g), tanh(u/bu + b_u/bu)(셋 다 sigmoid_and_others),
                   VectorE (t1 * bg) * s, 그 뒤 (t2 * bu) * p.
    SwiGLU:        ScalarE silu(g + b_g)(silu_and_others), VectorE (u_psum + b_u) * s.
  정규화의 rstd는 GpSimd rsqrt로 구한다(ScalarE ln/exp를 쓰면 표가 바뀐다). 그래서 커널 전체가 활성 함수 표
  하나로 돈다(copy, square는 모든 표에 있다).
- 정규화는 K1의 정규화 조각(nkidnn/kernels/norm.py의 PhaseNorm, ffn 변종)이다. LayerNorm 경로는 ffn_half_fm의
  것과 같은 명령 순서이고 RMSNorm은 평균을 빼지 않는다. 이 커널이 쓰는 두 변종(x 덩어리 버퍼 여러 벌 돌려 쓰기
  x_bufs, shift가 없을 때 VectorE 한 명령 정규화)도 PhaseNorm에 있다. 예전 자체 구현(_norm_phases)과 IR이 같다.
- 토큰 블록은 코어의 토큰을 같은 크기로 나눈다(4224/2 = 2112 -> 512 + 64가 아니라 422 x 5). 꼬리 블록이 작으면
  그 블록은 가중치 읽기에 묶인다.
- 코어 나누기(split): 토큰이 많으면 토큰을 반씩(split.core_token_range, ffn_half_fm과 같은 경계). 토큰이 한 블록
  (512 이하)이면 은닉 타일을 반씩
  나눈다. 토큰을 나누면 코어마다 가중치 전부를 읽어야 해서 가중치 읽기에 묶인다. 은닉을 나누면 둘째 선형층이 부분합이
  되므로, 다른 코어 몫 출력 타일을 먼저 내 HBM 교환 버퍼에 쓰고 코어 장벽(nki.lnc.core_barrier) 뒤에 자기 몫 타일을
  꺼낼 때 더한다(장벽 기다림이 자기 몫 행렬곱과 겹친다).
- 다음 블록 정규화 단계는 둘째 선형층 출력 타일 phase_stride(2)개마다 하나씩 끼운다. 타일마다 하나면 VectorE의 특징
  타일 합이 통계 행렬곱보다 늦어 블록 경계에서 Tensor Engine이 섰다.
- 손으로 맞춘 지연 인자는 없다. 엔진 사이 순서는 컴파일러의 의존성 추적에 맡긴다. 컴파일러가 모르는 코어 간 의존
  (은닉 나누기의 교환 버퍼)만 장벽으로 묶고, 장벽 앞에 다른 코어 몫 타일이 모두 있는지 assert로 본다.
- 가중치 링 두 개는 토큰 블록 구간마다 새로 잡는다(glu_seg_blocks). 아래 "긴 길이에서 무너지던 현상".

긴 길이에서 무너지던 현상(K3-T4, 2026-12-08, Trn2 칩, 논리 코어 하나, nrtpy device, scripts/remote/ffn_long*.py)
    예전 커널은 링을 커널 전체에서 한 벌만 썼다. MOSS 꼴(D 3072, H 8192, SiTU, RMSNorm, fp32 잔차)에서 코어당 블록
    10개(토큰 10240)까지 98%이고 11개(11264)부터 40%로 떨어졌다(10.02 -> 26.94 ms, 16512 41.26 ms, 20480 48.84 ms).
    - 원인은 첫 선형층 가중치 링 할당 하나다. 그 링만 구간마다 새로 잡으면 11264에서 11.02 ms(98.2%)이고, 정규화 입력 hn만
      새로 잡으면 26.98 ms 그대로다(두 할당의 행렬곱 읽기 수는 같다).
    - 느린 판의 프로파일: Tensor Engine이 소프트웨어 DGE 큐 세마포어(가중치 DMA 완료)를 기다리는 1 us 넘는 틈이 2723개
      (합 10.5 ms, 빠른 판은 6개), 스로틀 0.5 한도 구간이 시간의 63%(빠른 판 0.3%). 가중치 미리 읽기가 행렬곱보다 앞서지
      못한다. 명령 수는 거의 같다(Tensor Engine 명령 205,688개 대 205,683개).
    - 문턱은 링 할당 하나의 (행렬곱 읽기 수 R, DMA 쓰기 수 W)로 갈린다. 길이 하나가 아니라 R과 W를 따로 움직여 쟀다
      (블록당 R = 출력 타일 x 수축 타일, W = 출력 타일 x 수축 덩어리 수):
        빠름: (30720, 2560) MOSS 블록 10개·H 4096 블록 20개·tok_block 256 블록 10개, (32768, 2048) D 2048 블록 16개,
              (34816, 2176) D 2048 블록 17개, (33792, 1408)·(36864, 1536) w_chunk 24 블록 11·12개, (12288, 3072) w_chunk 4
        느림: (33792, 2816) MOSS 블록 11개·tok_block 256 블록 11개, (32256, 2688) H 4096 블록 21개, (40960, 2560) D 2048
              블록 20개, (27648, 3456)·(30720, 3840) w_chunk 8 블록 9·10개, (18432, 4608) w_chunk 4 블록 6개
      R만으로도 W만으로도 갈리지 않는다(R 34816 빠름 / 32256 느림, W 2560 빠름 / 2560 느림). 컴파일 로그의 alloc_semaphores
      "Max writers / Max Readers"가 이 링의 W, R이다. 문서로 확인한 규칙이 아니라서 잰 빠른 점(RING_FAST_POINTS) 안에
      드는 블록 수만 한 링에 묶는다. 셀프 어텐션(attention2.py 모듈 설명 "긴 구간")도 같은 종류의 현상이다.
      MOSS 앞단 attn_front_fm(q·k·v)은 토큰 20480에서 링이 (31104, 2592)이고 91.8%로 정상이다.
    - 고친 뒤(조용한 칩, --perf, 세 바퀴 최소): 11264 26.94 -> 11.01 ms(98.2%), 16512 41.25 -> 16.13 ms(98.3%),
      20480 48.83 -> 19.97 ms(98.5%). 링을 새로 잡아도 명령은 같고 출력은 같은 입력에서 바이트 단위로 같다. 블록이
      문턱 아래인 구성(4096~10240, MOSS 결합 블록 4224~8793)은 IR이 그대로다.

가중치 배치
    w_ug_t = glu_tile_weight(w_up, w_gate): [2H/128, 128, D/128, 128], 출력 타일 2j는 g_j, 2j+1은 u_j
    w_d_t  = ffn_tile_weight(w_down):       [D/128, 128, H/128, 128]
    w_t[o, p, k, i] = W[o*128 + i, k*128 + p]   (nn.Linear.weight [d_out, d_in])
"""

import nki
import nki.experimental  # noqa: F401  (situ4)
import nki.isa as nisa
import nki.language as nl
import nki.lnc as lnc

from nkidnn.kernels.budget import SBUF_BYTES_TRN2, sbuf_budget
from nkidnn.kernels.ffn import (F_MOV, LN_CHUNK, P, W_CHUNK_TILES, _cdiv, _dma_kw, _load_vec_pk, _segments,
                                ffn_tile_weight)
from nkidnn.kernels.norm import PhaseNorm
from nkidnn.kernels.split import core_token_range, core_token_ranges

ACTS = ("swiglu", "situ")
NORMS = ("rms", "layer")
SITU4_BETA = 4.0        # nki.experimental.situ4(x) = 4 tanh(x/4) sigmoid(x)


# ------------------------------------------------------------------------------------------------- 호스트 도우미

def glu_tile_weight(w_up, w_gate):
    """nn.Linear.weight 두 개 [H, D](u, g 가지) -> 커널용 [2H/128, 128, D/128, 128]. 출력 타일 2j = g_j, 2j+1 = u_j.

    NumPy 배열을 받는다. 모델을 올릴 때 한 번만 한다.
    """
    assert w_up.shape == w_gate.shape, "w_up and w_gate must have the same shape"
    H, D = w_up.shape
    assert H % P == 0 and D % P == 0, "H and D must be multiples of 128"
    import numpy as np
    gt = ffn_tile_weight(w_gate)            # [H/128, 128, D/128, 128]
    ut = ffn_tile_weight(w_up)
    out = np.empty((2 * (H // P), P, D // P, P), dtype=gt.dtype)
    out[0::2] = gt
    out[1::2] = ut
    return out


def glu_tile_weight_fused(w_ug, up_first=True):
    """하나로 합쳐 저장된 첫 선형층 [2H, D] -> glu_tile_weight 배치. up_first: 앞 절반이 u(MOSS ffn_up_gate)."""
    H = w_ug.shape[0] // 2
    a, b = w_ug[:H], w_ug[H:]
    return glu_tile_weight(a, b) if up_first else glu_tile_weight(b, a)


def glu_kernel_args(w_up, w_gate, w_down, b_up=None, b_gate=None, b_down=None):
    """따로 저장된 선형층(nn.Linear.weight [H, D], [H, D], [D, H]와 bias [H], [H], [D]) -> ffn_glu_fm 인자 dict.

    w_ug_t, w_d_t(bf16 타일 배치), b_u, b_g, b_d(fp32. 없으면 빠진다). 정규화 가중치·변조·gate는 모델 배선이 정한다
    (변조가 없는 블록은 shift, gate를 None으로 넘긴다). NumPy 배열을 받는다. 모델을 올릴 때 한 번만 한다.
    """
    import ml_dtypes
    import numpy as np
    bf16 = ml_dtypes.bfloat16
    assert (b_up is None) == (b_gate is None), "give both b_up and b_gate or neither"
    H, D = w_up.shape
    assert tuple(w_down.shape) == (D, H), "w_down must be [D, H]"
    out = {"w_ug_t": glu_tile_weight(np.asarray(w_up).astype(bf16), np.asarray(w_gate).astype(bf16)),
           "w_d_t": ffn_tile_weight(np.asarray(w_down).astype(bf16))}
    if b_up is not None:
        out["b_u"] = np.asarray(b_up, dtype=np.float32).reshape(H)
        out["b_g"] = np.asarray(b_gate, dtype=np.float32).reshape(H)
    if b_down is not None:
        out["b_d"] = np.asarray(b_down, dtype=np.float32).reshape(D)
    return out


def act_kind(act, act_params):
    """-> (종류, 상수). "situ4": bg == 4라 nki.experimental.situ4를 쓴다. "situ": 일반 꼴. "swiglu"."""
    assert act in ACTS, f"act must be one of {ACTS}"
    if act == "swiglu":
        assert tuple(act_params) == (), "swiglu takes no act_params"
        return "swiglu", ()
    assert len(act_params) == 2, "situ needs act_params=(beta_gate, beta_up)"
    bg, bu = float(act_params[0]), float(act_params[1])
    assert bg > 0 and bu > 0, "situ betas must be positive"
    return ("situ4" if bg == SITU4_BETA else "situ"), (bg, bu)


# 활성 한 쌍(g_j, u_j)이 쓰는 fp32 임시 칸 수. 두 쌍이 동시에 살아 있게 두 배로 잡는다.
GLU_SLOTS = {"situ4": 2, "situ": 4, "swiglu": 1}
GLU_PAIRS_IN_FLIGHT = 2
HSPLIT_OTH_BUFS = 2     # split="hidden": 다른 코어 부분합을 싣는 칸 수


def glu_sbuf_bytes(D, H, B, tok_block, ln_chunk, w_ring, kind, norm="rms", ln_keep_d=False, out_bytes=2,
                   ln_presum=True, x_bytes=2, bias=False, hparts=1, x_bufs=1, w_chunk=W_CHUNK_TILES):
    """partition당 SBUF 사용량 추정(바이트). 커널이 잡는 버퍼를 그대로 센다(ffn_sbuf_bytes와 같은 셈 + GLU 몫).

    hparts: 은닉 나누기(split="hidden")의 코어 수. 은닉 a는 1/hparts만 두고, 자기 몫 출력 타일의 부분합(fp32)과
    합치기 임시값을 더 둔다.
    """
    Dt, Ht = D // P, H // P
    keep_sep = norm == "layer" and ln_keep_d and x_bytes != 4
    return (2 * (Ht // hparts) * tok_block                    # 은닉 a (bf16)
            + 2 * Dt * tok_block                               # 정규화 입력 hn (bf16)
            + x_bytes * Dt * ln_chunk * x_bufs                 # x 덩어리(잔차 dtype), 버퍼 x_bufs개
            + (0 if ln_presum else 2 * Dt * ln_chunk)          # 제곱(bf16, 미리 더하기를 안 쓸 때만)
            + (4 * Dt * ln_chunk * x_bufs if keep_sep else 0)  # 평균을 뺀 값(fp32, LayerNorm)
            + 2 * 2 * w_ring * w_chunk * P                     # 가중치 링 두 개(bf16)
            + 8 * 4 * ln_chunk                                 # 정규화 임시값(fp32)
            + 2 * (x_bytes + out_bytes) * tok_block            # residual 재적재, 출력 스테이징
            + 4 * GLU_SLOTS[kind] * GLU_PAIRS_IN_FLIGHT * tok_block   # 활성 임시값(fp32)
            + ((HSPLIT_OTH_BUFS + 3) * 4 * tok_block if hparts > 1 else 0)   # 다른 코어 부분합 칸, 임시값
            + 4 * (3 * B * Dt + (4 * Ht + Dt if bias else 0)))       # 변조 벡터, bias


def glu_plan(D, H, B, kind, norm="rms", tok_block=None, ln_chunk=None, w_ring=None, ln_keep_d=None,
             budget=SBUF_BYTES_TRN2, out_bytes=2, ln_presum=True, x_bytes=2, bias=False, hparts=1, x_bufs=None,
             single_block=False, w_chunk=W_CHUNK_TILES):
    """-> (tok_block, ln_chunk, w_ring, ln_keep_d, x_bufs, bytes). 주지 않은 값은 SBUF에 들어가는 것 중에서 고른다.

    선호 순(칩에서 번갈아 잰 결과, 보고서 K3-T2):
    - 큰 토큰 블록이 먼저다(가중치를 덜 다시 읽는다).
    - 블록이 여럿이면 깊은 가중치 링 > 큰 정규화 덩어리이고 x 덩어리 버퍼는 하나다. 첫 블록의 정규화만 시작 지연에
      들어가고 나머지는 둘째 선형층 사이에 숨는다.
    - 블록이 하나면(single_block, 토큰이 적을 때) x 덩어리 버퍼 둘 > 큰 정규화 덩어리 > 깊은 링. 정규화 전체가 시작
      지연이다(D 4096, H 12288, 토큰 512: 버퍼 둘 1.062 ms, 하나 1.074 ms).
    - 평균 뺀 값 보관(LayerNorm)은 마지막.
    아무것도 안 들어가면 마지막 후보와 그 바이트 수를 돌려준다(커널이 assert로 막는다). x 덩어리 버퍼를 둘 이상
    지정했는데 정규화 덩어리가 모두 토큰 블록 하나를 덮으면(ln_chunk >= tok_block) 후보가 없으므로 assert로 멈춘다.
    한계: split="hidden"이면 커널이 토큰 블록을 토큰 수(64 단위 올림) 하나로 고정해 넘기므로 더 작은 블록으로 내려가지
    않는다. 큰 폭(Krea 크기 D 6144, H 16384, 토큰 512)에서 이 한 블록이 넘치는 조합(예: 일반 SiTU + bias + fp32 잔차,
    213,760 B > 212,984 B)은 다른 계획으로 넘어가지 않고 assert에서 멈춘다(1단계 범위 밖).
    """
    blocks = [tok_block] if tok_block is not None else [512, 384, 256, 128]
    # 링 깊이: 블록이 하나(토큰이 적어 가중치 읽기가 지배)면 깊을수록 좋았다(D 4096, H 12288, 토큰 128: 6칸 0.542,
    # 12칸 0.510, 16칸 0.513, 20칸 0.521 ms). 블록이 여럿이면 fp32 잔차 6칸, bf16 잔차 4칸(ffn_half_fm과 같다).
    if w_ring is not None:
        rings = [w_ring]
    elif single_block:
        rings = [12, 6, 4]
    else:
        rings = [6, 4] if x_bytes == 4 else [4]
    keeps = [ln_keep_d] if ln_keep_d is not None else ([True, False] if norm == "layer" else [False])
    # x 덩어리 버퍼 둘은 블록이 하나일 때만 고른다. 블록이 여럿이면 오히려 느렸다(MOSS 폭, 토큰 4096: 둘 4.083 ms,
    # 하나 4.062 ms. 토큰 4224: 4.287, 4.231 ms. 같은 세션에서 번갈아 잰 nrtpy device).
    xbs = [x_bufs] if x_bufs is not None else ([2, 1] if single_block else [1])
    last = None
    for tb in blocks:
        chunks = [ln_chunk] if ln_chunk is not None else sorted({min(LN_CHUNK, tb), 256, 128}, reverse=True)
        chunks = sorted({min(c, tb) for c in chunks}, reverse=True)
        if single_block:
            combos = [(wr, lc, xb) for xb in xbs for lc in chunks for wr in rings]
        else:
            combos = [(wr, lc, xb) for wr in rings for lc in chunks for xb in xbs]
        for wr, lc, xb in combos:
            if xb > 1 and lc >= tb:
                continue                # 덩어리가 하나면 버퍼를 둘 둘 이유가 없다
            for keep in keeps:
                need = glu_sbuf_bytes(D, H, B, tb, lc, wr, kind, norm, keep, out_bytes, ln_presum, x_bytes, bias,
                                      hparts, xb, w_chunk)
                last = (tb, lc, wr, keep, xb, need)
                if need <= budget:
                    return last
    assert last is not None, (
        f"x_bufs={x_bufs} needs ln_chunk < tok_block (blocks {blocks}, ln_chunk {ln_chunk}): two or more x chunk "
        "buffers only help when a token block has more than one norm chunk; use x_bufs=1 or a smaller ln_chunk")
    return last


def glu_split(T, D, H, n_prog, split="auto"):
    """-> "tokens" 또는 "hidden". LNC 2에서 토큰이 한 블록(512 이하)이면 은닉을 코어마다 나눈다.

    토큰 나누기는 코어마다 가중치 전부를 읽는다. 토큰이 적으면(코어당 256 이하) 가중치 읽기가 행렬곱보다 길어진다
    (D 4096, H 12288, 토큰 512: 코어당 302 MB를 0.98 ms에 읽어야 한다). 은닉 나누기는 코어마다 절반만 읽고, 둘째
    선형층의 부분합을 HBM으로 바꿔 더한다(코어 장벽 하나).
    """
    assert split in ("auto", "tokens", "hidden"), "split must be auto, tokens or hidden"
    ok = n_prog > 1 and T <= 512 and (H // P) % n_prog == 0 and (D // P) % n_prog == 0
    if split == "auto":
        return "hidden" if ok else "tokens"
    if split == "hidden":
        assert ok, "split='hidden' needs LNC > 1, T <= 512 and H/128, D/128 divisible by the core count"
    return split


def _blocks(t_lo, t_hi, tok_block):
    """[t_lo, t_hi)를 tok_block 이하의 같은 크기 블록으로 나눈다 -> [(t0, n)]."""
    n = t_hi - t_lo
    if n <= 0:
        return []
    nb = _cdiv(n, tok_block)
    base, rem = divmod(n, nb)
    out, t = [], t_lo
    for i in range(nb):
        sz = base + (1 if i < rem else 0)
        out.append((t, sz))
        t += sz
    return out


def _tiles(n):
    return [(i * F_MOV, min(F_MOV, n - i * F_MOV)) for i in range(_cdiv(n, F_MOV))]


# 가중치 링 할당 하나가 견디는 (행렬곱 읽기 수, DMA 쓰기 수). 이 점들 중 하나 이하(두 수 모두)면 칩에서 빠르다고 잰
# 점이다(K3-T4, 2026-12-08, nrtpy device. 모듈 설명 "긴 길이에서 무너지던 현상"). 가장 가까운 느린 점은
# (32256, 2688)(H 4096, 블록 21개), (40960, 2560)(D 2048, 블록 20개), (27648, 3456)(w_chunk 8, 블록 9개)다.
# 컴파일러의 규칙을 문서로 확인하지 못해 잰 점만 쓴다(두 수 중 하나가 늘어서 빨라지는 일은 없다고 본다).
RING_FAST_POINTS = ((36864, 1536), (34816, 2176), (30720, 2560), (12288, 3072))


def glu_ring_counts(Dt, Ht_c, n_tiles, w_chunk):
    """토큰 블록 하나가 가중치 링 할당 하나에 내는 (행렬곱 읽기 수, DMA 쓰기 수) -> (첫 선형층 링, 둘째 선형층 링)."""
    return ((2 * Ht_c * Dt * n_tiles, 2 * Ht_c * _cdiv(Dt, w_chunk)),
            (Dt * Ht_c * n_tiles, Dt * _cdiv(Ht_c, w_chunk)))


def _ring_ok(reads, writes):
    return any(reads <= r and writes <= w for r, w in RING_FAST_POINTS)


def glu_seg_blocks(Dt, Ht_c, n_tiles, w_chunk, n_blocks):
    """가중치 링 한 벌을 같이 쓸 블록 수의 최대값: 두 링 모두 (블록 수 x 블록당 수)가 RING_FAST_POINTS 안에 드는 가장 큰
    수. 블록 하나도 넘치면 1(블록마다 새 링). n_blocks 이상이면 구간이 하나다(예전과 같은 명령열)."""
    per = glu_ring_counts(Dt, Ht_c, n_tiles, w_chunk)
    s = max(1, n_blocks)
    while s > 1 and not all(_ring_ok(s * r, s * w) for r, w in per):
        s -= 1
    return s


def _seg_index(n_blocks, seg_blocks):
    """블록 n_blocks개를 seg_blocks개 이하의 같은 크기 구간으로 나눈다 -> 블록마다 구간 번호."""
    if n_blocks <= 0:
        return []
    n_seg = _cdiv(n_blocks, max(1, int(seg_blocks)))
    out = []
    for s in range(n_seg):
        lo, hi = (n_blocks * s) // n_seg, (n_blocks * (s + 1)) // n_seg
        out += [s] * (hi - lo)
    return out


def _linear(w_hbm, ring, outs, ks, mov, tok_tiles, evac, before_out=None, w_dma=None):
    """출력 타일 o(outs 순서)마다 sum_{k in ks} w[o, :, k, :].T @ mov(k)를 PSUM에 쌓고 evac(o, accs)로 넘긴다.

    w_hbm: HBM [n_out, 128, n_k, 128](ffn_tile_weight 배치). ring: SBUF [128, NR, 덩어리 타일 수, 128], NR-1 덩어리
    앞서 싣는다. w_dma: DMA 경로 하나 또는 덩어리마다 돌려 쓸 경로 튜플. ks: 연속 구간(range). mov(k, n0, nsz): 수축 타일 k의 moving AP. before_out(i, o): i번째 출력 타일의
    행렬곱 앞에 끼울 일. outs = range(n_out), ks = range(n_k)면 ffn._linear_fm과 같은 명령 순서다.
    """
    nr, kc = ring.shape[1], ring.shape[2]
    k_lo, k_hi = ks.start, ks.stop
    n_kc = _cdiv(k_hi - k_lo, kc)
    loads = [(o, c) for o in outs for c in range(n_kc)]

    def issue(i):
        o, c = loads[i]
        k0 = k_lo + c * kc
        ksz = min(kc, k_hi - k0)
        mode = w_dma[i % len(w_dma)] if isinstance(w_dma, tuple) else w_dma
        nisa.dma_copy(dst=ring[0:P, i % nr, 0:ksz, 0:P], src=w_hbm[o, 0:P, k0:k0 + ksz, 0:P], **_dma_kw(mode))

    for i in range(min(nr - 1, len(loads))):
        issue(i)
    li = 0
    for oi, o in enumerate(outs):
        if before_out is not None:
            before_out(oi, o)
        # PSUM bank마다 따로 할당한다. 한 타일을 잘라 누산하면 칩에서 값이 틀어진다(ffn.py).
        accs = [nl.ndarray((P, F_MOV), dtype=nl.float32, buffer=nl.psum) for _ in tok_tiles]
        for c in range(n_kc):
            if li + nr - 1 < len(loads):
                issue(li + nr - 1)
            slot = li % nr
            k0 = k_lo + c * kc
            for kk in range(min(kc, k_hi - k0)):
                k = k0 + kk
                for n, (n0, nsz) in enumerate(tok_tiles):
                    nisa.nc_matmul(dst=accs[n][0:P, 0:nsz], stationary=ring[0:P, slot, kk, 0:P], moving=mov(k, n0, nsz),
                                   accumulate=(k > k_lo))
            li += 1
        evac(o, accs)


# ------------------------------------------------------------------------------------------------- 커널

@nki.jit
def ffn_glu_fm(x_T, scale1p, shift, gate, w_ug_t, w_d_t, b_u=None, b_g=None, b_d=None,
               act="swiglu", act_params=(), norm="rms", eps=1e-6, tok_block=None, ln_chunk=None, w_ring=None,
               ln_keep_d=None, out_dtype=None, plan=None, split="auto", w_dma=None, mod_dma=None, x_dma_split=4,
               ln_presum=True, ln_first_fp32=True, ln_first_fold=False, x_dma=None, io_dma=None, x_bufs=None,
               w_chunk=W_CHUNK_TILES, xch_barrier=True, phase_stride=2, seg_blocks=None):
    """gate형 feed-forward 반쪽. 반환: 갱신된 residual [D, T], x_T와 같은 dtype(out_dtype으로 바꿀 수 있다).

    x_T:      [D, T] HBM bf16 또는 fp32. T = B * (샘플당 토큰), 샘플마다 토큰이 연속 구간이다. fp32면 정규화 통계와
              residual 덧셈을 반올림 없이 하고 fp32로 쓴다(정규화 입력과 은닉은 bf16).
    scale1p:  [B, D] fp32. 정규화 뒤에 곱하는 특징별 배율(정규화 가중치와 1 + scale을 호스트가 접는다).
    shift:    [B, D] fp32 또는 None(없음. 정규화가 VectorE 한 명령이 된다).
    gate:     [B, D] fp32 또는 None(없음, 1과 같다).
    w_ug_t:   [2H/128, 128, D/128, 128] bf16, glu_tile_weight(w_up, w_gate)
    w_d_t:    [D/128, 128, H/128, 128] bf16, ffn_tile_weight(w_down)
    b_u, b_g: [H] fp32 또는 None.  b_d: [D] fp32 또는 None.
    act:      "swiglu" 또는 "situ". act_params: situ면 (beta_gate, beta_up). beta_gate가 4면 situ4 명령을 쓴다.
    norm:     "rms" 또는 "layer"(affine 없음). eps.
    tok_block, ln_chunk, w_ring, ln_keep_d, x_bufs: 주지 않으면 glu_plan이 SBUF에 들어가는 값을 고른다(x_bufs: 정규화용
              x 덩어리 버퍼 수. 둘이면 다음 덩어리 적재가 이번 덩어리 처리와 겹친다).
    plan:     (tok_block, ln_chunk, w_ring, ln_keep_d, x_bufs)를 통째로 고정한다(검증 변형이 실제 구성과 같은 계획을 쓰게).
    out_dtype: 검증용. bf16 잔차에 float32를 주면 out - x가 갱신항을 반올림 없이 드러낸다.
    split:    "auto", "tokens", "hidden"(glu_split). LNC 2에서 토큰을 64 단위로 반씩 나누거나(tokens), 토큰이 한
              블록(512 이하)이면 은닉 타일을 반씩 나누고 둘째 선형층의 부분합을 HBM으로 바꿔 더한다(hidden).
    w_chunk:  가중치 DMA 한 번에 싣는 수축 타일 수(기본 16 = bf16에서 partition당 4 KiB).
    phase_stride: 다음 블록 정규화 단계를 둘째 선형층의 출력 타일 몇 개마다 하나씩 끼울지(최대값. 단계가 많으면 줄인다).
    xch_barrier: 검증 전용. False면 split="hidden"의 코어 장벽을 빼서 틀린 결과가 나와야 한다(검증의 검증).
    seg_blocks: 가중치 링 한 벌을 같이 쓰는 토큰 블록 수. None이면 glu_seg_blocks(코어당 블록이 많은 긴 길이에서만
              나눈다). 검증용으로 작게 줄 수 있다(출력은 같아야 한다).
    w_dma, mod_dma, x_dma, io_dma: 가중치(튜플이면 덩어리마다 돌려 쓴다), 변조 벡터, 정규화용 x 적재, residual 재적재·출력·부분합 교환의 DMA 경로
              ("sync", "act", None=컴파일러 기본).
    ln_presum, ln_first_fp32: ffn_half_fm과 같다(둘째 블록부터 특징 타일을 VectorE에서 먼저 더함 / 첫 블록의 제곱합을
              fp32 행렬곱으로). ln_first_fold: 첫 블록도 VectorE로 먼저 더한다(Tensor Engine의 fp32 행렬곱 대신).

    D와 H는 128의 배수. LNC=1/2 모두 된다.
    """
    D, T = x_T.shape
    B = scale1p.shape[0]
    Ht = w_ug_t.shape[0] // 2
    Dt = D // P
    H = Ht * P
    assert D % P == 0, "D must be a multiple of 128"
    assert tuple(w_ug_t.shape) == (2 * Ht, P, Dt, P), "w_ug_t must be [2H/128, 128, D/128, 128]"
    assert tuple(w_d_t.shape) == (Dt, P, Ht, P), "w_d_t must be [D/128, 128, H/128, 128]"
    assert tuple(scale1p.shape) == (B, D), "scale1p must be [B, D]"
    assert shift is None or tuple(shift.shape) == (B, D), "shift must be [B, D] or None"
    assert gate is None or tuple(gate.shape) == (B, D), "gate must be [B, D] or None"
    assert T % B == 0, "T must be a multiple of the batch size"
    assert (b_u is None) == (b_g is None), "give both b_u and b_g or neither"
    assert norm in NORMS, f"norm must be one of {NORMS}"
    kind, betas = act_kind(act, act_params)
    tok_per_sample = T // B
    xdt = x_T.dtype
    bf16, fp32 = nl.bfloat16, nl.float32
    assert xdt in (bf16, fp32), "x_T must be bf16 or fp32"
    x32 = xdt == fp32
    x_kw = _dma_kw(x_dma)
    io_kw = _dma_kw(io_dma)

    o_dt = xdt if out_dtype is None else out_dtype
    out = nl.ndarray((D, T), dtype=o_dt, buffer=nl.shared_hbm)
    bias = b_u is not None or b_d is not None

    # ---- 코어 나누기와 SBUF 계획. 넘치면 칩 컴파일이 NCC_INLA001로 죽고 시뮬레이터는 잡지 못하므로 먼저 막는다.
    n_prog = nl.num_programs()
    pid = nl.program_id(0)
    split = glu_split(T, D, H, n_prog, split)
    hparts = n_prog if split == "hidden" else 1
    out_bytes = 4 if (out_dtype is not None or x32) else 2
    if plan is not None:
        tok_block, ln_chunk, w_ring, ln_keep_d, x_bufs = plan
    if split == "hidden" and tok_block is None:
        tok_block = _cdiv(T, 64) * 64          # 토큰 전부가 한 블록
    # 계획은 코어 0의 몫(가장 많은 몫)으로 정해 모든 코어가 같은 계획을 쓴다.
    per_core_tok = T if split == "hidden" else core_token_ranges(T, n_prog)[0][1]
    budget = sbuf_budget()
    tok_block, ln_chunk, w_ring, ln_keep_d, x_bufs, sbuf_need = glu_plan(
        D, H, B, kind, norm, tok_block, ln_chunk, w_ring, ln_keep_d, budget, out_bytes,
        ln_presum, 4 if x32 else 2, bias, hparts, x_bufs, single_block=per_core_tok <= 512, w_chunk=w_chunk)
    assert tok_block % 64 == 0 and tok_block <= 512, "tok_block must be a multiple of 64 and <= 512"
    assert sbuf_need <= budget, (
        f"SBUF per partition: need ~{sbuf_need} B > {budget} B; lower tok_block, ln_chunk or w_ring")

    if split == "hidden":
        assert T <= tok_block, "split='hidden' keeps all tokens in one block"
        blocks = [(0, T)]
        Ht_c, Dt_c = Ht // n_prog, Dt // n_prog
        h0, d0 = pid * Ht_c, pid * Dt_c        # 이 코어의 은닉 타일 [h0, h0+Ht_c), 출력 타일 [d0, d0+Dt_c)
    else:
        t_lo, n_tok = core_token_range(T, n_prog, pid)
        t_hi = t_lo + n_tok
        blocks = _blocks(t_lo, t_hi, tok_block)
        Ht_c, Dt_c, h0, d0 = Ht, Dt, 0, 0

    # ---- 상수, 변조 벡터, bias
    ones = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    ones32 = nl.ndarray((P, P), dtype=fp32, buffer=nl.sbuf)
    nisa.memset(dst=ones32, value=1.0)
    s1p_sb = nl.ndarray((P, B, Dt), dtype=fp32, buffer=nl.sbuf)
    shift_sb = None if shift is None else nl.ndarray((P, B, Dt), dtype=fp32, buffer=nl.sbuf)
    gate_sb = None if gate is None else nl.ndarray((P, B, Dt), dtype=fp32, buffer=nl.sbuf)
    bu_sb = bg_sb = bus_sb = bgs_sb = bd_sb = None
    if b_u is not None:
        bu_sb = nl.ndarray((P, Ht), dtype=fp32, buffer=nl.sbuf)
        bg_sb = nl.ndarray((P, Ht), dtype=fp32, buffer=nl.sbuf)
        if kind != "swiglu":
            bus_sb = nl.ndarray((P, Ht), dtype=fp32, buffer=nl.sbuf)     # b_u / beta_up
        if kind == "situ":
            bgs_sb = nl.ndarray((P, Ht), dtype=fp32, buffer=nl.sbuf)     # b_g / beta_gate
    if b_d is not None:
        bd_sb = nl.ndarray((P, Dt), dtype=fp32, buffer=nl.sbuf)

    def load_vectors():
        for b in range(B):
            _load_vec_pk(s1p_sb[0:P, b, 0:Dt], scale1p, Dt, b, mod_dma)
            if shift is not None:
                _load_vec_pk(shift_sb[0:P, b, 0:Dt], shift, Dt, b, mod_dma)
            if gate is not None:
                _load_vec_pk(gate_sb[0:P, b, 0:Dt], gate, Dt, b, mod_dma)
        if b_u is not None:
            _load_vec_pk(bu_sb[0:P, 0:Ht], b_u, Ht, None, mod_dma)
            _load_vec_pk(bg_sb[0:P, 0:Ht], b_g, Ht, None, mod_dma)
            if bus_sb is not None:
                nisa.tensor_scalar(dst=bus_sb, data=bu_sb, op0=nl.multiply, operand0=1.0 / betas[1])
            if bgs_sb is not None:
                nisa.tensor_scalar(dst=bgs_sb, data=bg_sb, op0=nl.multiply, operand0=1.0 / betas[0])
        if b_d is not None:
            _load_vec_pk(bd_sb[0:P, 0:Dt], b_d, Dt, None, mod_dma)

    # ---- 큰 버퍼는 한 번만 잡고 블록마다 다시 쓴다. 가중치 링 둘만 구간(블록 몇 개)마다 새로 잡는다(glu_seg_blocks,
    # 모듈 설명 "긴 길이에서 무너지던 현상"). 구간이 하나면 예전과 같은 명령열이다.
    a_sb = nl.ndarray((P, Ht_c, tok_block), dtype=bf16, buffer=nl.sbuf)
    hn_sb = nl.ndarray((P, Dt, tok_block), dtype=bf16, buffer=nl.sbuf)
    # 정규화 조각(norm.PhaseNorm, ffn 변종): x 덩어리 버퍼 x_bufs벌과 평균 뺀 값 버퍼를 여기서 잡는다(예전 자리 그대로).
    # fp32 잔차면 평균을 뺀 값을 x 덩어리에 제자리로 쓴다. shift가 없으면 VectorE 한 명령 정규화다.
    ln = PhaseNorm(x_T, D, T, tok_per_sample, eps, s1p_sb, shift_sb, ln_chunk, ln_keep_d, x_dma_split, x_kw,
                   kind=norm, ones=ones, ones32=ones32, x_bufs=x_bufs)

    def new_rings():
        return (nl.ndarray((P, w_ring, w_chunk, P), dtype=w_ug_t.dtype, buffer=nl.sbuf),
                nl.ndarray((P, w_ring, w_chunk, P), dtype=w_d_t.dtype, buffer=nl.sbuf))

    rings = {0: new_rings()}
    nslot = GLU_SLOTS[kind]
    glu_tmp = nl.ndarray((P, GLU_PAIRS_IN_FLIGHT * nslot, tok_block), dtype=fp32, buffer=nl.sbuf)
    if seg_blocks is None:
        seg_blocks = glu_seg_blocks(Dt, Ht_c, _cdiv(tok_block, F_MOV), w_chunk, len(blocks))
    seg_of = _seg_index(len(blocks), seg_blocks)

    def phases_for(bi, fold, first):
        t0, tb = blocks[bi]
        return ln.phases(hn_sb, t0, tb, fold=fold, first=first)

    def run_all(phases):
        for f in phases:
            f()

    def finish(j, acc, xr, o_sb, tiles, segs):
        """o_sb[:, 토큰] = xr + gate * (acc + b_d). acc(i, lo, hi)는 토큰 [lo, hi)의 행렬곱 결과 AP(PSUM 또는 SBUF)."""
        for n, (n0, nsz) in enumerate(tiles):
            for off, ln, b in segs:
                lo = max(off, n0)
                hi = min(off + ln, n0 + nsz)
                if hi <= lo:
                    continue
                if gate_sb is None:
                    if bd_sb is None:
                        nisa.tensor_tensor(dst=o_sb[0:P, lo:hi], data1=acc(n, lo, hi), data2=xr[0:P, lo:hi],
                                           op=nl.add)
                    else:
                        nisa.scalar_tensor_tensor(dst=o_sb[0:P, lo:hi], data=acc(n, lo, hi), op0=nl.add,
                                                  operand0=bd_sb[0:P, j:j + 1], op1=nl.add, operand1=xr[0:P, lo:hi])
                    continue
                g = gate_sb[0:P, b, j:j + 1]
                if bd_sb is None:
                    nisa.scalar_tensor_tensor(dst=o_sb[0:P, lo:hi], data=acc(n, lo, hi), op0=nl.multiply,
                                              operand0=g, op1=nl.add, operand1=xr[0:P, lo:hi])
                else:
                    tmp = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=tmp[0:P, 0:hi - lo], data=acc(n, lo, hi), op0=nl.add,
                                       operand0=bd_sb[0:P, j:j + 1], op1=nl.multiply, operand1=g)
                    nisa.tensor_tensor(dst=o_sb[0:P, lo:hi], data1=tmp[0:P, 0:hi - lo], data2=xr[0:P, lo:hi],
                                       op=nl.add)

    if len(blocks) > 0:
        first = phases_for(0, ln_first_fold, ln_first_fp32 and not ln_first_fold)
        first[0]()          # 첫 x 덩어리를 가장 먼저 싣는다
        load_vectors()
        run_all(first[1:])
    else:
        load_vectors()

    for bi, (t0, tb) in enumerate(blocks):
        tiles = _tiles(tb)
        segs = _segments(t0, tb, tok_per_sample)
        if seg_of[bi] not in rings:
            rings[seg_of[bi]] = new_rings()     # 새 구간의 첫 블록: 가중치 링 둘을 새로 잡는다
        ug_ring, d_ring = rings[seg_of[bi]]

        # ---- 첫 선형층: 출력 타일 2j = g_j, 2j+1 = u_j. g_j를 꺼내며 gate 가지 활성, u_j를 꺼내며 곱까지.
        def evac1(o, accs, tiles=tiles):
            j = o // 2
            base = (j % GLU_PAIRS_IN_FLIGHT) * nslot
            for n, (n0, nsz) in enumerate(tiles):
                ps = accs[n][0:P, 0:nsz]

                def slot(s, n0=n0, nsz=nsz):
                    return glu_tmp[0:P, base + s, n0:n0 + nsz]

                if o % 2 == 0:          # g_j
                    if kind == "situ4":
                        nisa.activation(dst=slot(0), op=nki.experimental.situ4, data=ps,
                                        bias=None if bg_sb is None else bg_sb[0:P, j:j + 1])
                    elif kind == "situ":
                        bgv = betas[0]
                        nisa.activation(dst=slot(0), op=nl.tanh, data=ps, scale=1.0 / bgv,
                                        bias=None if bgs_sb is None else bgs_sb[0:P, j:j + 1])
                        nisa.activation(dst=slot(1), op=nl.sigmoid, data=ps,
                                        bias=None if bg_sb is None else bg_sb[0:P, j:j + 1])
                        nisa.scalar_tensor_tensor(dst=slot(2), data=slot(0), op0=nl.multiply, operand0=bgv,
                                                  op1=nl.multiply, operand1=slot(1))
                    else:
                        nisa.activation(dst=slot(0), op=nl.silu, data=ps,
                                        bias=None if bg_sb is None else bg_sb[0:P, j:j + 1])
                else:                   # u_j
                    dst = a_sb[0:P, j - h0, n0:n0 + nsz]
                    if kind in ("situ4", "situ"):
                        bu = betas[1]
                        t_slot = 1 if kind == "situ4" else 3
                        g_slot = 0 if kind == "situ4" else 2
                        nisa.activation(dst=slot(t_slot), op=nl.tanh, data=ps, scale=1.0 / bu,
                                        bias=None if bus_sb is None else bus_sb[0:P, j:j + 1])
                        nisa.scalar_tensor_tensor(dst=dst, data=slot(t_slot), op0=nl.multiply, operand0=bu,
                                                  op1=nl.multiply, operand1=slot(g_slot))
                    elif bu_sb is None:
                        nisa.tensor_tensor(dst=dst, data1=ps, data2=slot(0), op=nl.multiply,
                                           engine=nisa.engine.vector)
                    else:
                        nisa.scalar_tensor_tensor(dst=dst, data=ps, op0=nl.add, operand0=bu_sb[0:P, j:j + 1],
                                                  op1=nl.multiply, operand1=slot(0))

        _linear(w_ug_t, ug_ring, range(2 * h0, 2 * (h0 + Ht_c)), range(Dt),
                lambda k, n0, nsz: hn_sb[0:P, k, n0:n0 + nsz], tiles, evac1, w_dma=w_dma)
        a_mov = lambda k, n0, nsz: a_sb[0:P, k - h0, n0:n0 + nsz]

        if split == "hidden":
            # ---- 둘째 선형층(은닉 절반의 부분합). 다른 코어 몫의 출력 타일을 먼저 내서 HBM 교환 버퍼에 쓴다. 그다음
            # 장벽을 두고 다른 코어가 쓴 부분합을 미리 읽어 두면, 자기 몫 출력 타일은 PSUM을 꺼낼 때 바로 더하고
            # gate, 잔차를 붙인다(장벽 기다림과 합치기가 자기 몫 행렬곱과 겹친다).
            xch = nl.ndarray((D, T), dtype=fp32, buffer=nl.shared_hbm)
            mine = range(d0, d0 + Dt_c)
            order = [o for o in range(Dt) if o not in mine] + list(mine)
            n_oth = Dt - Dt_c
            oth = nl.ndarray((P, HSPLIT_OTH_BUFS, tok_block), dtype=fp32, buffer=nl.sbuf)
            xres = {}

            # 장벽 앞에 다른 코어 몫 타일이 모두 있어야 한다(교환 버퍼를 읽는 것은 자기 몫 타일뿐이다).
            assert 0 < n_oth < Dt and all(o not in mine for o in order[:n_oth]), "hidden split order"

            def before2h(i, o, tb=tb):
                if i == n_oth and xch_barrier:
                    lnc.core_barrier(xch, (0, 1))
                if o in mine:
                    # 다른 코어의 부분합은 그 출력 타일의 행렬곱 직전에 싣는다(버퍼 HSPLIT_OTH_BUFS칸을 돌려 쓴다)
                    nisa.dma_copy(dst=oth[0:P, (o - d0) % HSPLIT_OTH_BUFS, 0:tb], src=xch[o * P:(o + 1) * P, 0:tb],
                                  **io_kw)
                    xr = nl.ndarray((P, tok_block), dtype=xdt, buffer=nl.sbuf)
                    nisa.dma_copy(dst=xr[0:P, 0:tb], src=x_T[o * P:(o + 1) * P, 0:tb], **io_kw)
                    xres[o] = xr

            def evac2h(o, accs, tiles=tiles, tb=tb, segs=segs):
                if o not in mine:
                    st = nl.ndarray((P, tok_block), dtype=fp32, buffer=nl.sbuf)
                    for n, (n0, nsz) in enumerate(tiles):
                        nisa.tensor_copy(dst=st[0:P, n0:n0 + nsz], src=accs[n][0:P, 0:nsz],
                                         engine=nisa.engine.vector)
                    nisa.dma_copy(dst=xch[o * P:(o + 1) * P, 0:tb], src=st[0:P, 0:tb], **io_kw)
                    return
                sm = nl.ndarray((P, tok_block), dtype=fp32, buffer=nl.sbuf)
                for n, (n0, nsz) in enumerate(tiles):
                    nisa.tensor_tensor(dst=sm[0:P, n0:n0 + nsz], data1=accs[n][0:P, 0:nsz],
                                       data2=oth[0:P, (o - d0) % HSPLIT_OTH_BUFS, n0:n0 + nsz], op=nl.add)
                o_sb = nl.ndarray((P, tok_block), dtype=o_dt, buffer=nl.sbuf)
                finish(o, lambda n, lo, hi, sm=sm: sm[0:P, lo:hi], xres.pop(o), o_sb, tiles, segs)
                nisa.dma_copy(dst=out[o * P:(o + 1) * P, 0:tb], src=o_sb[0:P, 0:tb], **io_kw)

            _linear(w_d_t, d_ring, order, range(h0, h0 + Ht_c), a_mov, tiles, evac2h, before_out=before2h,
                    w_dma=w_dma)
            continue

        # ---- 둘째 선형층: out = x + gate * (W_d a + b_d). 다음 블록의 정규화를 사이사이 끼운다.
        nxt = phases_for(bi + 1, ln_presum, False) if bi + 1 < len(blocks) else []
        xres = {}

        # 다음 블록 정규화 단계를 출력 타일 phase_stride개마다 하나씩 흘린다. 단계 사이가 출력 타일 하나(MOSS 폭에서
        # 약 11 us)뿐이면 VectorE의 특징 타일 합이 다음 통계 행렬곱보다 늦어 Tensor Engine이 블록마다 7~11 us 섰다.
        stride = max(1, min(phase_stride, Dt // max(1, len(nxt))))

        def before2(i, j, nxt=nxt, t0=t0, tb=tb, stride=stride):
            if i % stride == 0 and i // stride < len(nxt):
                nxt[i // stride]()
            if i == Dt - 1:
                run_all(nxt[_cdiv(Dt, stride):])
            xr = nl.ndarray((P, tok_block), dtype=xdt, buffer=nl.sbuf)
            nisa.dma_copy(dst=xr[0:P, 0:tb], src=x_T[j * P:(j + 1) * P, t0:t0 + tb], **io_kw)
            xres[j] = xr

        def evac2(j, accs, tiles=tiles, t0=t0, tb=tb, segs=segs):
            xr = xres.pop(j)
            o_sb = nl.ndarray((P, tok_block), dtype=o_dt, buffer=nl.sbuf)
            finish(j, lambda n, lo, hi, n0=None: accs[n][0:P, lo - tiles[n][0]:hi - tiles[n][0]], xr, o_sb, tiles,
                   segs)
            nisa.dma_copy(dst=out[j * P:(j + 1) * P, t0:t0 + tb], src=o_sb[0:P, 0:tb], **io_kw)

        _linear(w_d_t, d_ring, range(Dt), range(Ht), a_mov, tiles, evac2, before_out=before2, w_dma=w_dma)

    return out
