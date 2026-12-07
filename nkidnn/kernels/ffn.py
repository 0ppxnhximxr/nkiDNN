"""DiT 블록의 feed-forward 반쪽을 한 커널로 융합한다(특징 우선 배치).

    h   = LayerNorm(x) * (1 + scale) + shift      # 특징 축 LayerNorm, affine 없음
    y   = W2 @ act(W1 @ h + b1) + b2
    out = x + gate * y

x는 [D, T] (특징이 partition 축, 토큰이 free 축)이다. 정규화 입력 h와 은닉 act(...)는
SBUF에만 있고 HBM에 내려가지 않는다. HBM 트래픽은 x 두 번 읽기, out 한 번 쓰기,
가중치를 토큰 블록마다 한 번씩 읽는 것뿐이다.

설계 요점(측정과 근거는 scripts/remote/10_ffn_check.py, ffn_prof.py와 보고서)
- LayerNorm 통계는 토큰마다 128개 partition x D/128 타일에 걸친 합이다. 1로 채운 [128, 128]
  행렬을 stationary로 두고 흘리면 PSUM 128개 행 모두에 열 합이 나온다(partition 합과 브로드캐스트를
  행렬곱 한 번에). 첫 블록은 타일마다 행렬곱 한 번(통계당 D/128번, 제곱합은 fp32 행렬곱)으로 빨리
  끝내고, 다음 블록부터는 VectorE가 특징 타일을 fp32로 먼저 더한 뒤 bf16 hi+lo 두 조각만 행렬곱한다
  (통계당 2번). 분산은 큰 채널 몇 개가 정하므로 제곱을 bf16으로 반올림하면 토큰별 분산이 0.27%까지
  틀린다(실제 활성값). 그래서 기본 설정에서는 제곱을 어느 블록이든 fp32로 더한다(ln_presum=False인
  둘째 블록 이후만 bf16 제곱이다).
- 분산은 평균을 뺀 값을 제곱해 더한다(두 번 읽기). Anima 실제 활성값에서는 |mean|/sigma가 0.04 이하라
  E[x^2]-mean^2의 상쇄가 작지만 다른 모델에서는 보장되지 않고, 평균을 뺀 값은 정규화에 어차피 필요해
  추가 비용이 없다. 그 값은 fp32로 두고 bf16 반올림은 matmul 입력이 될 때 한 번만 한다.
  rsqrt는 GpSimd(1 ULP)에서 한다. ScalarE rsqrt는 4e4 ULP다.
- 토큰별 1/sigma는 free 축 방향 배율이라 ScalarE activation의 partition별 scale로는 못 넣는다.
  그래서 LayerNorm을 첫 행렬곱에 대수적으로 접지 않고 앞(D개 특징)에서 명시적으로 한다. 접으면
  같은 토큰별 곱을 뒤(H개 특징, 4배 많은 원소)에서 해야 한다.
- 활성화와 b1은 첫 행렬곱 PSUM을 ScalarE가 꺼낼 때, gate 곱과 residual 덧셈은 둘째 행렬곱 PSUM을
  VectorE가 꺼낼 때 한 명령으로 한다. 다음 토큰 블록의 LayerNorm은 둘째 행렬곱 사이사이에 넣어
  Tensor Engine이 기다리지 않게 한다.
- LNC=2에서는 토큰을 반씩 나눈다. 두 코어가 같은 가중치를 각자 읽지만 코어 사이 동기화가 없다.
  가중치 트래픽은 코어당 토큰 512개마다 64 MiB(T=4096에서 약 140 GB/s/코어)이고 병목이 아니었다.
- 잔차 x_T는 bf16 또는 fp32다(입력 dtype으로 고른다). fp32면 LayerNorm 통계와 residual 덧셈을 반올림하지
  않은 잔차로 하고 출력도 fp32다. 정규화 입력과 은닉은 bf16 그대로라 행렬곱은 bf16 판과 같다. 바뀌는 곳:
  x 덩어리와 residual 재적재가 fp32, 첫 블록의 x 합은 fp32 1 행렬과의 fp32 행렬곱(bf16 1 행렬과 fp32 x를
  섞지 않는다), 평균 뺀 값은 x 덩어리에 제자리로 쓴다(x는 합을 낸 뒤 타일마다 한 번만 읽힌다. SBUF는 bf16
  판보다 적다). fp32 잔차의 가중치 링은 6칸이다(X32_W_RING). bf16 잔차의 명령과 출력은 fp32 경로를 넣기 전과
  같다(칩에서 비트 단위로 확인).

가중치 배치(ffn_tile_weight로 만든다. gemm.arrange_weight(W.T)와 같은 배치다)
    w_t[o, p, k, i] = W[o*128 + i, k*128 + p]     # W는 nn.Linear.weight [d_out, d_in]
    w1_t: [H/128, 128, D/128, 128],  w2_t: [D/128, 128, H/128, 128]
출력 타일 o 하나의 가중치가 partition마다 연속이라 DMA가 partition당 4 KiB 이상으로 나간다.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from nkidnn.kernels.budget import SBUF_BYTES_TRN2, sbuf_budget

P = 128            # partition 수, 행렬곱 수축 타일
F_MOV = 512        # moving free 한도 = PSUM bank 하나의 fp32 원소 수
LN_CHUNK = 512     # LayerNorm 통계를 한 번에 구하는 토큰 수(PSUM bank 하나)
W_CHUNK_TILES = 16  # 가중치 DMA 한 번에 싣는 수축 타일 수(bf16에서 partition당 4 KiB)

ACTIVATIONS = {
    "gelu": nl.gelu,                       # erf GELU (torch.nn.GELU 기본값)
    "gelu_tanh": nl.gelu_apprx_tanh,
    "gelu_sigmoid": nl.gelu_apprx_sigmoid,
    "silu": nl.silu,
    "relu": nl.relu,
    "identity": nl.copy,
}


def _cdiv(a, b):
    return (a + b - 1) // b


def ffn_tile_weight(w):
    """nn.Linear.weight [d_out, d_in] (NumPy 배열) -> 커널용 [d_out/128, 128, d_in/128, 128].

    모델을 올릴 때 한 번만 한다. torch 텐서는 .numpy() 뒤에 넘기거나 같은 순서로
    reshape(Ot, 128, Kt, 128).permute(0, 3, 2, 1)을 쓴다.
    """
    d_out, d_in = w.shape
    assert d_out % P == 0 and d_in % P == 0, "d_out and d_in must be multiples of 128"
    return w.reshape(d_out // P, P, d_in // P, P).transpose(0, 3, 2, 1).copy()


# fp32 잔차에서 (LN x 적재, residual 재적재·출력 저장)의 DMA 경로(ffn_half_fm의 x_dma, io_dma="auto")
X32_DMA = (None, None)
X32_W_RING = 6


def ffn_sbuf_bytes(D, H, B, tok_block, ln_chunk, ln_keep_d, w_ring, out_bytes=2, ln_presum=True, x_bytes=2):
    """partition당 SBUF 사용량 추정(바이트). 커널이 실제로 잡는 버퍼를 그대로 센다.

    x_bytes: 잔차 원소 크기(bf16 2, fp32 4). fp32 잔차에서 평균을 뺀 값은 x 덩어리에 제자리로 쓴다(따로 잡지 않는다).
    """
    Dt, Ht = D // P, H // P
    keep_sep = ln_keep_d and x_bytes != 4
    return (2 * Ht * tok_block                    # 은닉 h (bf16)
            + 2 * Dt * tok_block                  # 정규화 입력 hn (bf16)
            + x_bytes * Dt * ln_chunk             # x 덩어리 (잔차 dtype)
            + (0 if ln_presum else 2 * Dt * ln_chunk)   # 제곱 (bf16, 미리 더하기를 안 쓸 때만)
            + (4 * Dt * ln_chunk if keep_sep else 0)    # 평균을 뺀 값 (fp32)
            + 2 * 2 * w_ring * W_CHUNK_TILES * P  # 가중치 링 두 개 (bf16)
            + 8 * 4 * ln_chunk                    # LN 임시값 (fp32)
            + 2 * (x_bytes + out_bytes) * tok_block     # residual 재적재, 출력 스테이징
            + 4 * (3 * B * Dt + Ht + Dt))         # 변조 벡터, bias


def ffn_plan(D, H, B, tok_block=None, ln_keep_d=None, w_ring=4, budget=SBUF_BYTES_TRN2, out_bytes=2,
             ln_presum=True, x_bytes=2, pin_out_bytes=None):
    """(tok_block, ln_chunk, ln_keep_d, bytes). 지정하지 않은 값은 SBUF에 들어가는 가장 빠른 쪽으로 고른다.

    토큰 블록이 클수록 가중치를 덜 다시 읽는다. Anima(D=2048, H=8192)는 512, 평균 뺀 값 보관이 들어간다.
    pin_out_bytes: 계획 고정. 주면 (tok_block, ln_keep_d)는 출력 원소가 이 크기일 때(실제 구성)의 값으로 고르고,
    돌려주는 바이트는 out_bytes(실제로 잡는 출력 스테이징)로 센다. 검증용 fp32 출력(out_dtype)이 실제 구성과 다른
    계획을 고르지 않게 한다. 그 계획에 fp32 출력이 들어가지 않으면 바이트가 예산을 넘고 커널이 assert로 멈춘다.
    """
    pb = out_bytes if pin_out_bytes is None else pin_out_bytes
    blocks = [tok_block] if tok_block is not None else [512, 384, 256, 128]
    keeps = [ln_keep_d] if ln_keep_d is not None else [True, False]
    for tb in blocks:
        for keep in keeps:
            c = min(LN_CHUNK, tb)
            if ffn_sbuf_bytes(D, H, B, tb, c, keep, w_ring, pb, ln_presum, x_bytes) <= budget:
                return tb, c, keep, ffn_sbuf_bytes(D, H, B, tb, c, keep, w_ring, out_bytes, ln_presum, x_bytes)
    tb, keep = blocks[-1], keeps[-1]
    c = min(LN_CHUNK, tb)
    return tb, c, keep, ffn_sbuf_bytes(D, H, B, tb, c, keep, w_ring, out_bytes, ln_presum, x_bytes)


def _segments(t_abs, n, tok_per_sample):
    """토큰 구간 [t_abs, t_abs+n)을 샘플 경계에서 자른다 -> [(구간 내 오프셋, 길이, 샘플)]."""
    segs = []
    off = 0
    while off < n:
        b = (t_abs + off) // tok_per_sample
        end = min(n, (b + 1) * tok_per_sample - t_abs)
        segs.append((off, end - off, b))
        off = end
    return segs


def _tok_tiles(n):
    """n개 토큰을 moving 타일(<=512)로 자른다 -> [(오프셋, 길이)]."""
    return [(i * F_MOV, min(F_MOV, n - i * F_MOV)) for i in range(_cdiv(n, F_MOV))]


def _dma_kw(mode):
    """DMA 발행 경로. None이면 컴파일러 기본(GpSimd가 서술자를 만드는 software DGE)."""
    if mode == "sync":
        return {"dge_mode": nisa.dge_mode.hwdge, "engine": nisa.engine.sync}
    if mode == "act":
        return {"dge_mode": nisa.dge_mode.hwdge, "engine": nisa.engine.scalar}
    if mode == "static":
        # 서술자를 런타임이 실행 전에 HBM에 만들어 둔다(주소가 컴파일 때 정해진 DMA만). GpSimd도 DGE도 안 쓴다.
        return {"dge_mode": nisa.dge_mode.none}
    assert mode is None, f"unknown dma mode {mode}"
    return {}


def _load_vec_pk(dst, src, n_tiles, b_idx=None, dma=None):
    """HBM [..., n_tiles*128] 벡터를 partition별 [128, n_tiles] 배치로 싣는다."""
    width = src.shape[-1]
    off = 0 if b_idx is None else b_idx * width
    nisa.dma_copy(dst=dst, src=src.ap(pattern=[[1, P], [P, n_tiles]], offset=off), **_dma_kw(dma))


def _linear_fm(w_hbm, ring, n_out, n_k, mov_sb, tok_tiles, evac, before_out=None, w_dma=None):
    """out_tile[o] = sum_k w[o, :, k, :].T @ mov[:, k, :] 를 출력 타일마다 PSUM에 쌓고 evac에 넘긴다.

    w_hbm:   HBM [n_out, 128, n_k, 128] (ffn_tile_weight 배치)
    ring:    SBUF [128, NR, W_CHUNK_TILES, 128] 가중치 링 버퍼. NR-1 덩어리 앞서 싣는다.
    mov_sb:  SBUF [128, n_k, >=토큰 수] 활성값(moving)
    evac(o, accs): 출력 타일 o의 PSUM 타일 목록(tok_tiles 순)을 꺼내는 훅
    before_out(o): 출력 타일 o의 행렬곱 앞에 끼워 넣을 일(다음 블록 LayerNorm 등)
    w_dma:   가중치 DMA 발행 경로(_dma_kw). Sync 엔진 hwdge로 나눠 봤지만 기본(swdge)보다 12 us 느렸다.

    나중에 공용 SBUF 행렬곱 블록으로 바꿀 자리라서 이 함수 밖에서는 행렬곱을 하지 않는다.
    """
    nr = ring.shape[1]
    kc = ring.shape[2]
    n_kc = _cdiv(n_k, kc)
    loads = [(o, c) for o in range(n_out) for c in range(n_kc)]

    def issue(i):
        o, c = loads[i]
        k0 = c * kc
        ksz = min(kc, n_k - k0)
        nisa.dma_copy(dst=ring[0:P, i % nr, 0:ksz, 0:P], src=w_hbm[o, 0:P, k0:k0 + ksz, 0:P],
                      **_dma_kw(w_dma))

    for i in range(min(nr - 1, len(loads))):
        issue(i)
    li = 0
    for o in range(n_out):
        if before_out is not None:
            before_out(o)
        # PSUM bank마다 따로 할당한다. 한 타일을 잘라 누산하면 칩에서 값이 틀어진다.
        accs = [nl.ndarray((P, F_MOV), dtype=nl.float32, buffer=nl.psum) for _ in tok_tiles]
        for c in range(n_kc):
            if li + nr - 1 < len(loads):
                issue(li + nr - 1)
            slot = li % nr
            k0 = c * kc
            for kk in range(min(kc, n_k - k0)):
                k = k0 + kk
                for n, (n0, nsz) in enumerate(tok_tiles):
                    nisa.nc_matmul(
                        dst=accs[n][0:P, 0:nsz],
                        stationary=ring[0:P, slot, kk, 0:P],
                        moving=mov_sb[0:P, k, n0:n0 + nsz],
                        accumulate=(k > 0),
                    )
            li += 1
        evac(o, accs)


@nki.jit
def ffn_half_fm(x_T, scale1p, shift, gate, w1_t, w2_t, b1=None, b2=None,
                act="gelu", eps=1e-6, tok_block=None, w_ring="auto", out_dtype=None, w_dma=None, mod_dma=None,
                ln_keep_d=None, x_dma_split=4, ln_presum=True, ln_first_fp32=True, x_dma="auto", io_dma="auto",
                pin_plan=True):
    """DiT feed-forward 반쪽. 반환: 갱신된 residual [D, T], x_T와 같은 dtype.

    x_T:     [D, T] HBM bf16 또는 fp32. T = B * (샘플당 토큰), 샘플마다 토큰이 연속 구간이다. fp32면 잔차를
             반올림 없이 읽어 LayerNorm 통계와 residual 덧셈을 그 값으로 하고 fp32로 쓴다(정규화 입력과 은닉은
             bf16 그대로). 잔차 값이 커서(1e4 이상) bf16 저장의 반올림이 통과 오차의 절반을 만든다.
    scale1p: [B, D] HBM, (1 + scale). float32 권장(DMA가 fp32로 바꿔 싣는다).
    shift:   [B, D] HBM.
    gate:    [B, D] HBM.
    w1_t:    [H/128, 128, D/128, 128] bf16, ffn_tile_weight(layer1.weight)
    w2_t:    [D/128, 128, H/128, 128] bf16, ffn_tile_weight(layer2.weight)
    b1, b2:  [H], [D] 또는 None.
    act:     ACTIVATIONS의 키. Anima는 "gelu"(erf).
    tok_block: 코어 안에서 한 번에 처리하는 토큰 수(128의 배수). 은닉 [H, tok_block]이 SBUF에 있어야 한다.
             None이면 ffn_plan이 SBUF(파티션당 208 KiB)에 들어가는 가장 큰 값을 고른다.
    w_ring:  가중치 링 버퍼 깊이(먼저 싣는 덩어리 수 + 1). 4가 3보다 0.6% 빠르고 5는 차이가 없었다. "auto"는 bf16
             잔차면 4, fp32 잔차면 X32_W_RING(잔차 DMA가 두 배라 링을 깊게 한다).
    w_dma, mod_dma: 가중치/변조 벡터 DMA 발행 경로("sync", "act", None=컴파일러 기본).
    ln_keep_d: 평균을 뺀 값을 fp32로 SBUF에 남겨 정규화 때 다시 계산하지 않는다(VectorE 한 패스 절약).
             None이면 SBUF가 허락할 때 켠다.
    x_dma_split: LN용 x 덩어리를 몇 개의 DMA로 나눠 싣는지. 나누면 앞 특징 타일의 통계 행렬곱이 먼저
             시작한다(4가 1보다 0.5% 빨랐고 16은 4보다 느렸다).
    ln_presum: 둘째 블록부터 LN 통계의 특징 타일 합을 VectorE에서 fp32로 먼저 더하고, 그 합을 bf16 hi+lo로
             나눠 1 행렬곱 2번으로 partition 합을 낸다(통계 행렬곱 2*D/128번 -> 4번). 첫 블록은 시작 지연이
             늘지 않게 행렬곱만 쓴다.
    ln_first_fp32: 첫 블록의 제곱합을 fp32 행렬곱으로 낸다(False면 bf16 제곱을 bf16 행렬곱으로 더한다).
    out_dtype: None이면 x_T와 같다. 검증용으로 float32를 주면 out - x가 갱신항 gate*y를
             bf16 반올림 없이 드러낸다(residual이 크면 bf16 출력에서는 갱신항이 반올림에 묻힌다).
    x_dma, io_dma: LN x 적재, residual 재적재·출력 저장의 DMA 경로(_dma_kw). "auto"는 bf16 잔차면 None(컴파일러 기본,
             가중치와 같은 software DGE 큐), fp32 잔차면 X32_DMA다.
    pin_plan: 계획 고정(ffn_plan의 pin_out_bytes). True면 out_dtype을 줘도 SBUF 계획(tok_block, ln_keep_d)은 출력이
             잔차 dtype일 때(실제 구성)의 것이다. 검증 변형이 실제 구성과 다른 커널을 시험하지 않게 한다. 그 계획에
             검증용 출력 스테이징이 들어가지 않으면 assert로 멈춘다. False면 실제 출력 dtype으로 계획을 고른다.

    D와 H는 128의 배수, T >= 1. LNC=1/2 모두 된다.
    """
    D, T = x_T.shape
    B = scale1p.shape[0]
    Ht = w1_t.shape[0]
    Dt = D // P
    H = Ht * P
    assert D % P == 0, "D must be a multiple of 128"
    assert tuple(w1_t.shape) == (Ht, P, Dt, P), "w1_t must be [H/128, 128, D/128, 128]"
    assert tuple(w2_t.shape) == (Dt, P, Ht, P), "w2_t must be [D/128, 128, H/128, 128]"
    assert tuple(scale1p.shape) == (B, D) and tuple(shift.shape) == (B, D) and tuple(gate.shape) == (B, D)
    assert T % B == 0, "T must be a multiple of the batch size"
    assert tok_block is None or tok_block % P == 0, "tok_block must be a multiple of 128"
    assert act in ACTIVATIONS, f"unsupported activation {act}"
    act_op = ACTIVATIONS[act]
    tok_per_sample = T // B
    xdt = x_T.dtype                    # 잔차 dtype (bf16 또는 fp32)
    bf16 = nl.bfloat16                 # 행렬곱 입력(정규화 입력, 은닉)과 통계 조각의 dtype
    fp32 = nl.float32
    assert xdt in (bf16, fp32), "x_T must be bf16 or fp32"
    x32 = xdt == fp32
    if w_ring == "auto":
        w_ring = X32_W_RING if x32 else 4
    if x_dma == "auto":
        x_dma = X32_DMA[0] if x32 else None
    if io_dma == "auto":
        io_dma = X32_DMA[1] if x32 else None
    x_kw, io_kw = _dma_kw(x_dma), _dma_kw(io_dma)

    o_dt = x_T.dtype if out_dtype is None else out_dtype
    out = nl.ndarray((D, T), dtype=o_dt, buffer=nl.shared_hbm)

    # ---- SBUF 계획. 넘치면 컴파일러 할당기가 NCC_INLA001로 죽고 시뮬레이터는 잡지 못하므로 여기서 먼저 막는다.
    budget = sbuf_budget()
    x_bytes = 4 if x32 else 2
    tok_block, ln_chunk, ln_keep_d, sbuf_need = ffn_plan(
        D, H, B, tok_block, ln_keep_d, w_ring, budget,
        4 if (out_dtype is not None or x32) else 2, ln_presum, x_bytes, pin_out_bytes=x_bytes if pin_plan else None)
    assert sbuf_need <= budget, (
        f"SBUF per partition: need ~{sbuf_need} B > {budget} B; lower tok_block or w_ring"
        + ("" if out_dtype is None else " (the out_dtype validation variant keeps the production plan: pin_plan)"))

    # 코어마다 토큰을 연속 구간으로 나눈다. 64 단위로 맞춰 moving 타일이 너무 잘게 쪼개지지 않게 한다.
    n_prog = nl.num_programs()
    pid = nl.program_id(0)
    per_core = _cdiv(_cdiv(T, n_prog), 64) * 64
    t_lo = min(T, pid * per_core)
    t_hi = min(T, t_lo + per_core)
    blocks = [(t0, min(tok_block, t_hi - t0)) for t0 in range(t_lo, t_hi, tok_block)]

    # ---- 상수와 변조 벡터(샘플별, 특징별 -> partition별 스칼라)
    ones = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    ones32 = nl.ndarray((P, P), dtype=fp32, buffer=nl.sbuf)
    nisa.memset(dst=ones32, value=1.0)
    s1p_sb = nl.ndarray((P, B, Dt), dtype=fp32, buffer=nl.sbuf)
    shift_sb = nl.ndarray((P, B, Dt), dtype=fp32, buffer=nl.sbuf)
    gate_sb = nl.ndarray((P, B, Dt), dtype=fp32, buffer=nl.sbuf)
    b1_sb = None if b1 is None else nl.ndarray((P, Ht), dtype=fp32, buffer=nl.sbuf)
    b2_sb = None if b2 is None else nl.ndarray((P, Dt), dtype=fp32, buffer=nl.sbuf)

    def load_vectors():
        # 원소 단위로 흩어 읽는 작은 DMA다. 첫 LayerNorm 정규화 전에만 끝나면 된다.
        for b in range(B):
            _load_vec_pk(s1p_sb[0:P, b, 0:Dt], scale1p, Dt, b, mod_dma)
            _load_vec_pk(shift_sb[0:P, b, 0:Dt], shift, Dt, b, mod_dma)
            _load_vec_pk(gate_sb[0:P, b, 0:Dt], gate, Dt, b, mod_dma)
        if b1 is not None:
            _load_vec_pk(b1_sb[0:P, 0:Ht], b1, Ht, None, mod_dma)
        if b2 is not None:
            _load_vec_pk(b2_sb[0:P, 0:Dt], b2, Dt, None, mod_dma)

    # ---- 큰 버퍼는 한 번만 잡고 블록마다 다시 쓴다(SBUF 예산을 컴파일러 추측에 맡기지 않는다).
    h_sb = nl.ndarray((P, Ht, tok_block), dtype=bf16, buffer=nl.sbuf)
    hn_sb = nl.ndarray((P, Dt, tok_block), dtype=bf16, buffer=nl.sbuf)
    x_sb = nl.ndarray((P, Dt, ln_chunk), dtype=xdt, buffer=nl.sbuf)
    if ln_keep_d and x32:
        # fp32 잔차: 평균을 뺀 값을 x 덩어리에 제자리로 쓴다(x는 합을 낸 뒤 타일마다 한 번만 읽힌다).
        d_sb = x_sb
    else:
        d_sb = nl.ndarray((P, Dt, ln_chunk), dtype=fp32, buffer=nl.sbuf) if ln_keep_d else None
    w1_ring = nl.ndarray((P, w_ring, W_CHUNK_TILES, P), dtype=w1_t.dtype, buffer=nl.sbuf)
    w2_ring = nl.ndarray((P, w_ring, W_CHUNK_TILES, P), dtype=w2_t.dtype, buffer=nl.sbuf)
    inv_d = 1.0 / D

    def col_sum_bcast(dst_psum, parts, csz):
        """parts: [P, csz] 타일 목록(같은 토큰들의 특징 타일). dst_psum의 128개 행 모두에 열 합을 쓴다."""
        for k, part in enumerate(parts):
            nisa.nc_matmul(dst=dst_psum[0:P, 0:csz], stationary=ones[0:P, 0:P], moving=part,
                           accumulate=(k > 0))

    def fold_hi_lo(acc, csz):
        """fp32 partition별 부분합을 bf16 hi + lo로 나눈다. 둘의 합은 fp32 값의 상위 약 16비트를 보존한다."""
        hi = nl.ndarray((P, ln_chunk), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=hi[0:P, 0:csz], src=acc[0:P, 0:csz])
        lo = nl.ndarray((P, ln_chunk), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=lo[0:P, 0:csz], data1=acc[0:P, 0:csz], data2=hi[0:P, 0:csz], op=nl.subtract)
        return [hi[0:P, 0:csz], lo[0:P, 0:csz]]

    def ln_phases(t0, tb, fold=False, first=False):
        """블록 [t0, t0+tb)의 LayerNorm+변조를 hn_sb에 쓰는 단계들. 다른 일 사이에 끼워 넣을 수 있게 나눈다."""
        phases = []
        for c0 in range(0, tb, ln_chunk):
            csz = min(ln_chunk, tb - c0)
            st = {}

            def load(c0=c0, csz=csz, st=st):
                ns = max(1, min(x_dma_split, Dt))
                for g in range(ns):
                    k0, k1 = (Dt * g) // ns, (Dt * (g + 1)) // ns
                    nisa.dma_copy(dst=x_sb[0:P, k0:k1, 0:csz],
                                  src=x_T.ap(pattern=[[T, P], [P * T, k1 - k0], [1, csz]],
                                             offset=k0 * P * T + t0 + c0), **x_kw)

            def stats1(c0=c0, csz=csz, st=st):
                # 열 합: 1 행렬과 곱하면 128개 행 모두에 sum_d x[d, t]가 나온다(브로드캐스트 포함).
                s1 = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.psum)
                if fold and Dt > 1:
                    acc = nl.ndarray((P, ln_chunk), dtype=fp32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=acc[0:P, 0:csz], data1=x_sb[0:P, 0, 0:csz], data2=x_sb[0:P, 1, 0:csz],
                                       op=nl.add)
                    for k in range(2, Dt):
                        nisa.tensor_tensor(dst=acc[0:P, 0:csz], data1=acc[0:P, 0:csz], data2=x_sb[0:P, k, 0:csz],
                                           op=nl.add)
                    col_sum_bcast(s1, fold_hi_lo(acc, csz), csz)
                elif x32:
                    # fp32 잔차를 bf16 1 행렬과 섞지 않는다: fp32 행렬곱(stationary는 fp32 1 행렬)
                    for k in range(Dt):
                        nisa.nc_matmul(dst=s1[0:P, 0:csz], stationary=ones32[0:P, 0:P], moving=x_sb[0:P, k, 0:csz],
                                       accumulate=(k > 0), is_stationary_onezero=True)
                else:
                    col_sum_bcast(s1, [x_sb[0:P, k, 0:csz] for k in range(Dt)], csz)
                st["s1"] = s1
                if fold and Dt > 1:
                    # 제곱합도 VectorE에서 fp32로 먼저 더한다. 제곱은 ScalarE가 fp32로 낸다.
                    acc2 = nl.ndarray((P, ln_chunk), dtype=fp32, buffer=nl.sbuf)
                    for k in range(Dt):
                        if ln_keep_d:
                            d = d_sb[0:P, k, 0:ln_chunk]
                        else:
                            d = nl.ndarray((P, ln_chunk), dtype=fp32, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=d[0:P, 0:csz], data=s1[0:P, 0:csz], op0=nl.multiply,
                                                  operand0=-inv_d, op1=nl.add, operand1=x_sb[0:P, k, 0:csz])
                        if k == 0:
                            nisa.activation(dst=acc2[0:P, 0:csz], op=nl.square, data=d[0:P, 0:csz])
                        else:
                            sq = nl.ndarray((P, ln_chunk), dtype=fp32, buffer=nl.sbuf)
                            nisa.activation(dst=sq[0:P, 0:csz], op=nl.square, data=d[0:P, 0:csz])
                            nisa.tensor_tensor(dst=acc2[0:P, 0:csz], data1=acc2[0:P, 0:csz], data2=sq[0:P, 0:csz],
                                               op=nl.add)
                    st["sq"] = fold_hi_lo(acc2, csz)
                    return
                if first:
                    # 분산은 큰 채널 몇 개가 거의 다 정한다. 그 제곱을 bf16으로 반올림하면 토큰별 분산이
                    # 최대 2.7e-3 틀린다(실제 활성값으로 잰 값). 첫 블록은 Tensor Engine이 놀고 있으므로
                    # fp32 제곱을 fp32 행렬곱(bf16의 1/4 속도)으로 바로 더한다.
                    s2 = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.psum)
                    for k in range(Dt):
                        if ln_keep_d:
                            d = d_sb[0:P, k, 0:ln_chunk]
                        else:
                            d = nl.ndarray((P, ln_chunk), dtype=fp32, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=d[0:P, 0:csz], data=s1[0:P, 0:csz], op0=nl.multiply,
                                                  operand0=-inv_d, op1=nl.add, operand1=x_sb[0:P, k, 0:csz])
                        sq = nl.ndarray((P, ln_chunk), dtype=fp32, buffer=nl.sbuf)
                        nisa.activation(dst=sq[0:P, 0:csz], op=nl.square, data=d[0:P, 0:csz])
                        nisa.nc_matmul(dst=s2[0:P, 0:csz], stationary=ones32[0:P, 0:P], moving=sq[0:P, 0:csz],
                                       accumulate=(k > 0), is_stationary_onezero=True)
                    st["s2"] = s2
                    return
                sq_all = nl.ndarray((P, Dt, ln_chunk), dtype=bf16, buffer=nl.sbuf)
                for k in range(Dt):
                    if ln_keep_d:
                        d = d_sb[0:P, k, 0:ln_chunk]
                    else:
                        d = nl.ndarray((P, ln_chunk), dtype=fp32, buffer=nl.sbuf)
                    nisa.scalar_tensor_tensor(dst=d[0:P, 0:csz], data=s1[0:P, 0:csz], op0=nl.multiply,
                                              operand0=-inv_d, op1=nl.add, operand1=x_sb[0:P, k, 0:csz])
                    nisa.activation(dst=sq_all[0:P, k, 0:csz], op=nl.square, data=d[0:P, 0:csz])
                st["sq"] = [sq_all[0:P, k, 0:csz] for k in range(Dt)]

            def stats2(c0=c0, csz=csz, st=st):
                if "s2" in st:
                    return
                s2 = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.psum)
                col_sum_bcast(s2, st["sq"], csz)
                st["s2"] = s2

            def normalize(c0=c0, csz=csz, st=st):
                s1, s2 = st["s1"], st["s2"]
                var = nl.ndarray((P, ln_chunk), dtype=fp32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=var[0:P, 0:csz], data=s2[0:P, 0:csz], op0=nl.multiply, operand0=inv_d,
                                   op1=nl.add, operand1=eps)
                # ScalarE rsqrt는 오차가 4e4 ULP(약 0.5%)라 쓰지 않는다. GpSimd rsqrt는 1 ULP.
                rstd = nl.ndarray((P, ln_chunk), dtype=fp32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=rstd[0:P, 0:csz], data=var[0:P, 0:csz], op0=nl.rsqrt, operand0=0.0,
                                   engine=nisa.engine.gpsimd)
                segs = _segments(t0 + c0, csz, tok_per_sample)
                for k in range(Dt):
                    # 평균을 뺀 값은 fp32로 쓴다. bf16으로 저장하면 반올림이 한 번 더 생긴다.
                    if ln_keep_d:
                        d = d_sb[0:P, k, 0:ln_chunk]
                    else:
                        d = nl.ndarray((P, ln_chunk), dtype=fp32, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=d[0:P, 0:csz], data=s1[0:P, 0:csz], op0=nl.multiply,
                                                  operand0=-inv_d, op1=nl.add, operand1=x_sb[0:P, k, 0:csz])
                    xn = nl.ndarray((P, ln_chunk), dtype=fp32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=xn[0:P, 0:csz], data1=d[0:P, 0:csz], data2=rstd[0:P, 0:csz],
                                       op=nl.multiply)
                    for off, n, b in segs:
                        nisa.activation(dst=hn_sb[0:P, k, c0 + off:c0 + off + n], op=nl.copy,
                                        data=xn[0:P, off:off + n], scale=s1p_sb[0:P, b, k:k + 1],
                                        bias=shift_sb[0:P, b, k:k + 1])

            phases += [load, stats1, stats2, normalize]
        return phases

    def run_all(phases):
        for f in phases:
            f()

    if len(blocks) > 0:
        first = ln_phases(*blocks[0], first=ln_first_fp32)
        first[0]()          # 첫 x 덩어리를 가장 먼저 싣는다(첫 행렬곱까지의 지연이 여기서 정해진다)
        load_vectors()
        run_all(first[1:])
    else:
        load_vectors()

    for bi, (t0, tb) in enumerate(blocks):
        tiles = _tok_tiles(tb)

        # ---- 첫 행렬곱: h = act(W1 @ hn + b1). PSUM을 ScalarE가 꺼내며 활성화를 건다.
        def evac1(m, accs, tiles=tiles):
            for n, (n0, nsz) in enumerate(tiles):
                nisa.activation(dst=h_sb[0:P, m, n0:n0 + nsz], op=act_op, data=accs[n][0:P, 0:nsz],
                                bias=None if b1_sb is None else b1_sb[0:P, m:m + 1])

        _linear_fm(w1_t, w1_ring, Ht, Dt, hn_sb, tiles, evac1, w_dma=w_dma)

        # ---- 둘째 행렬곱: out = x + gate * (W2 @ h + b2). 다음 블록의 LayerNorm을 사이사이 끼운다.
        nxt = ln_phases(*blocks[bi + 1], fold=ln_presum) if bi + 1 < len(blocks) else []
        xres = {}
        segs = _segments(t0, tb, tok_per_sample)

        def before2(j, nxt=nxt, t0=t0, tb=tb):
            # 다음 블록 LN 단계를 출력 타일마다 하나씩 흘린다(TensorE가 LN 대기로 놀지 않게).
            if j < len(nxt):
                nxt[j]()
            if j == Dt - 1:
                run_all(nxt[Dt:])
            xr = nl.ndarray((P, tok_block), dtype=xdt, buffer=nl.sbuf)
            nisa.dma_copy(dst=xr[0:P, 0:tb], src=x_T[j * P:(j + 1) * P, t0:t0 + tb], **io_kw)
            xres[j] = xr

        def evac2(j, accs, tiles=tiles, t0=t0, tb=tb, segs=segs):
            xr = xres.pop(j)
            o_sb = nl.ndarray((P, tok_block), dtype=o_dt, buffer=nl.sbuf)
            for n, (n0, nsz) in enumerate(tiles):
                for off, ln, b in segs:
                    lo = max(off, n0)
                    hi = min(off + ln, n0 + nsz)
                    if hi <= lo:
                        continue
                    g = gate_sb[0:P, b, j:j + 1]
                    if b2_sb is None:
                        nisa.scalar_tensor_tensor(dst=o_sb[0:P, lo:hi], data=accs[n][0:P, lo - n0:hi - n0],
                                                  op0=nl.multiply, operand0=g, op1=nl.add,
                                                  operand1=xr[0:P, lo:hi])
                    else:
                        tmp = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=tmp[0:P, 0:hi - lo], data=accs[n][0:P, lo - n0:hi - n0],
                                           op0=nl.add, operand0=b2_sb[0:P, j:j + 1], op1=nl.multiply, operand1=g)
                        nisa.tensor_tensor(dst=o_sb[0:P, lo:hi], data1=tmp[0:P, 0:hi - lo],
                                           data2=xr[0:P, lo:hi], op=nl.add)
            nisa.dma_copy(dst=out[j * P:(j + 1) * P, t0:t0 + tb], src=o_sb[0:P, 0:tb], **io_kw)

        _linear_fm(w2_t, w2_ring, Dt, Ht, h_sb, tiles, evac2, before_out=before2, w_dma=w_dma)

    return out
