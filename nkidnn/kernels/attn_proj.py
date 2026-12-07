"""어텐션 절반의 앞뒤 선형대수 커널(특징 우선 배치).

attn_front_fm: residual -> 어텐션 입력
    h = LayerNorm(x) * (1 + scale) + shift                      # affine 없는 LayerNorm
    q = RoPE(RMSNorm_q(W_q h)),  k = RoPE(RMSNorm_k(W_k h)),  v = W_v h
attn_back_fm: 어텐션 출력 -> residual
    out = x + gate * (W_o o)

배치(어텐션 코어 attention_fm의 계약): residual은 [D, B*L](샘플마다 토큰 연속). q, k는 샘플 우선 [B*F, L]
([B, F, L] 연속, 배치를 head 축에 접는다), v는 토큰 우선 [L, B*F], 코어 출력 o도 [B*F, L]이다.
head h는 특징 행 [h*dh, (h+1)*dh)이다.

설계 요점(측정과 근거는 scripts/remote/13_attn_proj_check.py, attn_proj_ubench.py와 보고서)
- split-half RoPE는 특징 i와 i + dh/2를 짝짓는다. 특징 우선 배치에서는 두 짝이 같은 head 타일의 서로 다른
  partition(p, p+64)에 있다. q, k 가중치의 출력 행 순서를 미리 바꿔 두면(attn_tile_qk_weight) 출력 타일 2g에
  head 몇 개의 앞 절반, 2g+1에 같은 head들의 뒤 절반이 오고 짝이 같은 partition의 두 타일에 놓인다. RoPE는
  partition 이동 없이 128 lane을 다 쓰는 원소 연산이 되고, HBM에 쓸 때 DMA가 원래 head 행으로 되돌린다.
- head별 RMSNorm의 제곱합은 크기 dh/2짜리 블록 대각 1 행렬과의 행렬곱으로 낸다(head마다 합이 그 head의
  partition 전부에 브로드캐스트된다). 두 타일의 bf16 제곱을 같은 PSUM에 누산한다(VectorE 덧셈 대신).
  rsqrt는 ScalarE가 PSUM에서 바로 rsqrt(합/dh + eps)로 한다. 문서의 ScalarE rsqrt 오차(4e4 ULP)는 전 범위
  최악값이고 칩에서 1e-4..1e7 입력으로 잰 최대 상대 오차는 4.6e-7이다(attn_proj_rsqrt_probe.py).
  GpSimd rsqrt([128, 512]에 2.2 us)는 GpSimd를 막아 DMA 서술자 생성이 밀렸다.
- RMSNorm 가중치는 PSUM을 꺼낼 때 ScalarE의 partition별 scale로 곱한다. 토큰별 1/rms와 위치별 cos/sin은
  free 축 방향이라 VectorE가 fp32로 곱하고 bf16 반올림은 마지막에 한 번만 한다(기준 구현도 RoPE는 fp32).
  짝 하나의 마무리(제곱합 행렬곱, rsqrt, RoPE, 저장)는 두 짝 뒤 projection 다음으로 미룬다(qk_defer).
  Tensor Engine이 제곱합 행렬곱 앞에서 ScalarE의 제곱을 기다리지 않게 하기 위해서다.
- v는 활성값 타일(토큰 128개)을 stationary, 가중치(수축 128 x 출력 512)를 moving으로 두어 PSUM에 토큰이
  partition으로 오게 계산한다(토큰 우선 출력, 전치 없음, 행렬곱 비용은 특징 우선과 같다).
- LayerNorm은 ffn.py와 같은 방식이다(1 행렬 행렬곱으로 partition 합, 평균 뺀 값 fp32 보관, 첫 블록 제곱합 fp32,
  다음 블록부터 VectorE 미리 더하기). 다음 토큰 블록의 LayerNorm은 이번 블록 projection 사이에 끼운다. 정규화 조각은
  nkidnn/kernels/norm.py의 PhaseNorm이다(attn_proj 변종: 통계 행렬곱 onezero, ScalarE rsqrt, 미리 더하기 엔진 명시).
- 출력 저장 DMA: q, k는 GpSimd software DGE, v는 Sync 엔진 하드웨어 DGE. 전부 하드웨어 DGE 한 큐에 넣으면
  큐가 초당 약 35 GB에서 막혀 VectorE/ScalarE가 저장 버퍼를 기다렸다.
- LNC=2에서는 토큰을 반씩 나눈다. 행렬곱 루프는 _WeightStream 한 곳에 있다(공용 SBUF 행렬곱 블록으로 바꿀 자리).
- 잔차 x_T는 bf16 또는 fp32다(입력 dtype으로 고른다). fp32면 앞 커널은 LayerNorm을 반올림하지 않은 잔차로
  하고(q, k, v는 bf16 그대로), 뒤 커널은 residual 덧셈을 fp32로 하고 fp32로 쓴다. LayerNorm의 바뀌는 곳은
  ffn.py와 같다(fp32 1 행렬로 첫 블록 x 합, 평균 뺀 값을 x 덩어리에 제자리로). bf16 잔차의 명령과 출력은
  fp32 경로를 넣기 전과 같다(칩에서 비트 단위로 확인). fp32 잔차는 블록마다 실을 x가 두 배라 그 DMA가 몰리는 동안
  가중치 링(4칸)이 비어 Tensor Engine이 섰다. DMA 큐를 바꿔도(sync, act, static) 나아지지 않았고, 링을 8칸으로
  깊게 하고 x를 16조각으로 나누면(X32_FRONT) bf16 판과 같은 시간이 된다. 뒤 커널은 링 6칸(X32_BACK_W_RING).

가중치 배치(attn_tile_weight / attn_tile_qk_weight / attn_tile_v_weight_tm으로 만든다)
    w_t[o, p, k, i] = W'[o*128 + i, k*128 + p]    # W'는 nn.Linear.weight [d_out, d_in] (q, k는 행 순서를 바꾼 것)
    v(토큰 우선): w_t[g, p, k, j] = W[g*G + j, k*128 + p], G = 512
RoPE 표: attn_rope_table_fm(rope) -> [2, dh/2, L] fp32 (모델 표 [2, L, dh/2]의 전치). L은 샘플당 토큰 수.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from nkidnn.kernels.budget import SBUF_BYTES_TRN2, sbuf_budget  # noqa: F401  (SBUF_BYTES_TRN2: 호스트 미리 보기)
from nkidnn.kernels.norm import KINDS, PhaseNorm
from nkidnn.kernels.split import core_token_range

P = 128            # partition 수, 행렬곱 수축 타일
F_MOV = 512        # moving free 한도 = PSUM bank 하나의 fp32 원소 수
LN_CHUNK = 512     # LayerNorm 통계를 한 번에 구하는 토큰 수(PSUM bank 하나)
W_CHUNK_TILES = 16  # 가중치 DMA 한 번에 싣는 수축 타일 수(bf16에서 partition당 4 KiB)
# fp32 잔차의 x 적재 DMA 경로(attn_front_fm의 x_dma="auto"). bf16 잔차는 컴파일러 기본(None) 그대로다.
X32_DMA_DEFAULT = None
# fp32 잔차에서 attn_front_fm의 "auto" 값(칩 측정으로 정했다. res32 보고 참고)
X32_FRONT = {"tok_block": 512, "tok_block_v_only": 1024, "w_ring": 8, "x_dma_split": 16}
# fp32 잔차에서 attn_back_fm의 (residual 재적재, 출력 저장) DMA 경로("auto")
X32_BACK_DMA = (None, None)
X32_BACK_W_RING = 6


def _cdiv(a, b):
    return (a + b - 1) // b


# ---------------------------------------------------------------------------
# 호스트 쪽 도우미(모델을 올릴 때 한 번)
# ---------------------------------------------------------------------------

def attn_tile_weight(w):
    """nn.Linear.weight [d_out, d_in] (NumPy) -> [d_out/128, 128, d_in/128, 128]. ffn_tile_weight와 같은 배치."""
    d_out, d_in = w.shape
    assert d_out % P == 0 and d_in % P == 0, "d_out and d_in must be multiples of 128"
    return w.reshape(d_out // P, P, d_in // P, P).transpose(0, 3, 2, 1).copy()


def attn_qk_row_order(n_features, head_dim):
    """q, k 가중치 출력 행의 새 순서. 타일 2g = head 그룹 g의 앞 절반들, 2g+1 = 같은 head들의 뒤 절반들.

    그룹 하나는 128/(dh/2)개 head다(dh=128이면 2개). 반환값 r에 대해 W' = W[r].
    """
    half = head_dim // 2
    assert head_dim % 2 == 0 and P % half == 0, "head_dim/2 must divide 128"
    n_hp = P // half
    n_heads = n_features // head_dim
    assert n_features % head_dim == 0 and n_heads % n_hp == 0, (
        f"number of heads must be a multiple of {n_hp} for head_dim {head_dim}")
    order = []
    for g in range(n_heads // n_hp):
        for part in (0, 1):
            for j in range(n_hp):
                h = g * n_hp + j
                order.extend(range(h * head_dim + part * half, h * head_dim + (part + 1) * half))
    return order


def attn_tile_qk_weight(w, head_dim=128):
    """q_proj/k_proj.weight [H*dh, D] (NumPy) -> 행 순서를 바꿔 타일링한 [H*dh/128, 128, D/128, 128]."""
    return attn_tile_weight(w[attn_qk_row_order(w.shape[0], head_dim)])


def attn_v_group(n_features):
    """토큰 우선 V projection에서 moving 피연산자 하나가 덮는 출력 특징 수(512 이하, 128의 배수)."""
    return max(n for n in (512, 384, 256, 128) if n_features % n == 0)


def attn_tile_v_weight_tm(w):
    """v_proj.weight [F, D] (NumPy) -> 토큰 우선 V용 [F/G, 128, D/128, G], G = attn_v_group(F).

    w_t[g, p, k, j] = W[g*G + j, k*128 + p]. 가중치가 moving 피연산자(수축 128 x 출력 특징 G)가 되고
    활성값 타일이 stationary가 되어, PSUM 결과에 토큰이 partition으로 온다.
    """
    f, d = w.shape
    g = attn_v_group(f)
    assert d % P == 0, "d_in must be a multiple of 128"
    return w.reshape(f // g, g, d // P, P).transpose(0, 3, 2, 1).copy()


def attn_rope_table_fm(rope):
    """모델의 RoPE 표 [2, L, dh/2] (cos, sin; fp32, NumPy) -> 커널용 [2, dh/2, L] fp32."""
    return rope.transpose(0, 2, 1).astype("float32").copy()


# ---------------------------------------------------------------------------
# 커널 안에서 쓰는 조각
# ---------------------------------------------------------------------------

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
    return [(i * F_MOV, min(F_MOV, n - i * F_MOV)) for i in range(_cdiv(n, F_MOV))]


def _load_vec_pk(dst, src, n_tiles, b_idx=None):
    """HBM [..., n_tiles*128] 벡터를 partition별 [128, n_tiles] 배치로 싣는다."""
    width = src.shape[-1]
    off = 0 if b_idx is None else b_idx * width
    nisa.dma_copy(dst=dst, src=src.ap(pattern=[[1, P], [P, n_tiles]], offset=off))


def _core_blocks(T, tok_block, first_block=None):
    """LNC 코어마다 토큰을 연속 구간으로 나누고(split.core_token_range) 토큰 블록 목록을 만든다.

    first_block을 주면 첫 블록만 그 크기다(첫 LayerNorm은 앞에 숨길 일이 없어 짧을수록 좋다).
    """
    t_lo, n_tok = core_token_range(T, nl.num_programs(), nl.program_id(0))
    t_hi = t_lo + n_tok
    blocks = []
    t = t_lo
    while t < t_hi:
        sz = min(first_block if (first_block and not blocks) else tok_block, t_hi - t)
        blocks.append((t, sz))
        t += sz
    return blocks


class _PsumAlloc:
    """PSUM bank 할당. ring이 None이면 컴파일러 자동 할당, 아니면 명시 주소로 bank를 돌려 쓴다.

    자동 할당은 방금 비운 bank를 바로 다시 주는 경향이 있어 Tensor Engine이 그 bank의 ScalarE 비우기를
    기다린다. 돌려 쓰면 같은 bank를 다시 쓸 때까지 (링 길이 - 1)개 타일만큼 여유가 생긴다.
    """

    BANK = 2048   # partition당 바이트

    def __init__(self, banks=None):
        self.banks = banks
        self.i = 0

    def take(self):
        if self.banks is None:
            return nl.ndarray((P, F_MOV), dtype=nl.float32, buffer=nl.psum)
        b = self.banks[self.i % len(self.banks)]
        self.i += 1
        return nl.ndarray((P, F_MOV), dtype=nl.float32, buffer=nl.psum, address=(0, b * self.BANK))


def _rsqrt(dst, src_psum, scale, eps, engine):
    """dst = 1/sqrt(src*scale + eps). src는 PSUM. scalar: ScalarE 한 명령. gpsimd: VectorE로 꺼낸 뒤 GpSimd rsqrt."""
    if engine == "scalar":
        nisa.activation(dst=dst, op=nl.rsqrt, data=src_psum, scale=scale, bias=eps)
        return
    var = nl.ndarray(tuple(dst.shape), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=var, data=src_psum, op0=nl.multiply, operand0=scale, op1=nl.add, operand1=eps)
    nisa.tensor_scalar(dst=dst, data=var, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)


def _dma_kw(mode):
    """DMA 발행 경로. None이면 컴파일러 기본(GpSimd가 서술자를 만드는 software DGE)."""
    if mode == "sync":
        return {"dge_mode": nisa.dge_mode.hwdge, "engine": nisa.engine.sync}
    if mode == "act":
        return {"dge_mode": nisa.dge_mode.hwdge, "engine": nisa.engine.scalar}
    if mode == "static":
        # 서술자를 런타임이 실행 전에 HBM에 만들어 둔다(주소가 컴파일 때 정해진 DMA만). GpSimd도 DGE 큐도 안 쓴다.
        return {"dge_mode": nisa.dge_mode.none}
    assert mode is None, f"unknown dma mode {mode}"
    return {}


class _WeightStream:
    """(가중치, 출력 타일) 목록을 차례로 계산한다. 가중치는 링 버퍼로 w_ring-1 덩어리 앞서 싣는다.

    w_t 배치는 [n_out, 128, n_k, 128]. 출력 타일 하나의 K 덩어리(최대 16 타일, partition당 4 KiB)가
    DMA 하나다. 행렬곱 루프는 여기에만 있다(나중에 공용 행렬곱 블록으로 바꿀 자리).
    """

    def __init__(self, items, n_k, ring, w_dtype, dma=None, psum=None):
        self.items = items                  # [(w_hbm, o)]
        self.psum = psum if psum is not None else _PsumAlloc()
        self.dma = _dma_kw(dma)
        self.width = ring.shape[3]          # 출력 특징 폭(특징 우선 128, 토큰 우선 V는 최대 512)
        self.n_k = n_k
        self.ring = ring
        self.nr = ring.shape[1]
        self.kc = ring.shape[2]
        self.n_kc = _cdiv(n_k, self.kc)
        self.loads = [(w, o, c) for (w, o) in items for c in range(self.n_kc)]
        self.issued = 0
        self.li = 0
        for _ in range(min(self.nr - 1, len(self.loads))):
            self._issue()

    def _issue(self):
        i = self.issued
        w, o, c = self.loads[i]
        k0 = c * self.kc
        ksz = min(self.kc, self.n_k - k0)
        wd = self.width
        nisa.dma_copy(dst=self.ring[0:P, i % self.nr, 0:ksz, 0:wd], src=w[o, 0:P, k0:k0 + ksz, 0:wd], **self.dma)
        self.issued += 1

    def tile(self, mov_sb, tok_tiles):
        """다음 항목 하나를 계산해 PSUM 타일 목록(tok_tiles 순)을 돌려준다."""
        # PSUM bank마다 따로 할당한다. 한 타일을 잘라 누산하면 칩에서 값이 틀어진다.
        accs = [self.psum.take() for _ in tok_tiles]
        for c in range(self.n_kc):
            if self.issued < len(self.loads):
                self._issue()
            slot = self.li % self.nr
            k0 = c * self.kc
            for kk in range(min(self.kc, self.n_k - k0)):
                k = k0 + kk
                for n, (n0, nsz) in enumerate(tok_tiles):
                    nisa.nc_matmul(dst=accs[n][0:P, 0:nsz], stationary=self.ring[0:P, slot, kk, 0:P],
                                   moving=mov_sb[0:P, k, n0:n0 + nsz], accumulate=(k > 0))
            self.li += 1
        return accs

    def tile_tm(self, act_sb, t0, n, evac):
        """토큰 우선: 활성값 [128 토큰] 타일을 stationary, 가중치 [수축, 폭]을 moving으로 둔다.

        PSUM 결과 [토큰 <=128, 폭]에 토큰이 partition으로 온다. 토큰 부분 타일 하나의 누산이 끝날
        때마다 evac(psum_ap, s0, ssz)를 불러 바로 비운다(PSUM bank를 오래 잡지 않는다).
        """
        assert self.n_kc == 1, "token-major projection expects one weight chunk per item"
        if self.issued < len(self.loads):
            self._issue()
        slot = self.li % self.nr
        wd = self.width
        for s0 in range(0, n, P):
            ssz = min(P, n - s0)
            acc = self.psum.take()
            for k in range(self.n_k):
                nisa.nc_matmul(dst=acc[0:ssz, 0:wd], stationary=act_sb[0:P, k, t0 + s0:t0 + s0 + ssz],
                               moving=self.ring[0:P, slot, k, 0:wd], accumulate=(k > 0))
            evac(acc[0:ssz, 0:wd], s0, ssz)
        self.li += 1


def _merge_units(a, b):
    """두 일 목록을 비율대로 섞는다(b의 일을 a 사이에 고르게 끼운다)."""
    out, ia, ib = [], 0, 0
    na, nb = len(a), len(b)
    while ia < na or ib < nb:
        if ib < nb and (ia >= na or (ib + 1) * (na + 1) <= (ia + 1) * (nb + 1)):
            out.append(b[ib])
            ib += 1
        else:
            out.append(a[ia])
            ia += 1
    return out


def _spread(steps, n_slots, frac=1.0):
    """steps를 앞쪽 frac 비율의 자리에 고르게 펼친다 -> 자리별 목록(n_slots개).

    LN 단계 사이에 행렬곱 몇 타일을 끼워 VectorE/ScalarE 일이 끝날 틈을 준다. 마지막 단계(정규화)가 블록
    끝에 너무 가까우면 다음 블록 첫 행렬곱이 그 결과를 기다린다(ScalarE 순서 큐에서 q/k 일 뒤에 밀린다).
    """
    n_slots = max(1, n_slots)
    span = max(1, min(n_slots, int(round(n_slots * frac))))
    slots = [[] for _ in range(n_slots)]
    for i, f in enumerate(steps):
        slots[min(span - 1, (i * span) // max(1, len(steps)))].append(f)
    return slots


# ---------------------------------------------------------------------------
# attn_front_fm
# ---------------------------------------------------------------------------

def attn_front_sbuf_bytes(D, F, tok_block, ln_chunk, keep_d, presum, w_ring, rope, v_token, x_bytes=2, kind="layer",
                          masked=False):
    """partition당 SBUF 사용량 추정(바이트). x_bytes: 잔차 원소 크기(bf16 2, fp32 4). kind: 잔차 정규화(layer/rms).
    masked: 키 마스크(key_mask)를 쓰면 꼬리 블록의 마스크 버퍼를 더한다(마스크 행 fp32, k용 RoPE 표 사본, bf16 행,
    v 마스크 열. 이번 블록과 다음 블록 두 벌)."""
    Dt = D // P
    vg = attn_v_group(F)
    return (2 * 2 * Dt * tok_block                               # hn 두 벌
            + PhaseNorm.sbuf_bytes(D, ln_chunk, keep_d, presum, x_bytes, kind)
            + 2 * w_ring * W_CHUNK_TILES * P                     # q, k (특징 우선 v) 가중치 링
            + (2 * 2 * Dt * vg if v_token else 0)                # 토큰 우선 v 가중치 링(두 벌)
            + (2 * 4 * tok_block * 2 if rope else 0)             # cos/sin 표 [P, 2, tb] fp32, 두 벌
            + 10 * 4 * F_MOV                                     # q/k 짝 하나의 fp32 임시값
            + 4 * 2 * 2 * tok_block                              # 출력 스테이징 bf16
            + 4 * 4 * F // P                                     # 정규화 가중치, 변조 벡터
            + ((2 * 4 + 2 * 8 + 2 * 2) * tok_block + 2 * 4 * _cdiv(tok_block, P) + 2 if masked else 0))


FRONT_TOK_BLOCKS = (512, 384, 256, 128)   # 자동 계획이 고르는 토큰 블록 후보(선호 값보다 작은 것만 차례로)


def attn_front_plan(D, F, rope, v_token, x_bytes=2, tok_block=None, ln_keep_d=None, w_ring=4, ln_presum=True,
                    budget=SBUF_BYTES_TRN2, pref=512, kind="layer", masked=False):
    """attn_front_fm의 SBUF 계획 -> (tok_block, ln_chunk, ln_keep_d, bytes). 커널이 추적 단계에서 같은 함수를 부른다.

    지정하지 않은 값(None)은 SBUF(budget)에 들어가는 것 가운데 고른다: 토큰 블록은 pref부터 FRONT_TOK_BLOCKS의
    더 작은 값 순서, 같은 블록 안에서는 평균 뺀 값 보관(ln_keep_d)을 켠 쪽을 먼저(ffn_plan과 같은 순서: 블록이 클수록
    가중치를 덜 다시 읽는다). 하나도 들어가지 않으면 가장 작은 조합과 그 바이트를 돌려준다(커널이 assert로 멈춘다).
    Anima(D=F=2048)는 bf16·fp32 잔차 모두 (512, 512, True)로 예전 고정값과 같다. MOSS 폭(D=F=3072, q·k·v + RoPE,
    bf16 잔차)은 (512, 512, False, 192,896 B)다. masked: 키 마스크 버퍼를 더해 센다(attn_front_sbuf_bytes).
    """
    blocks = [tok_block] if tok_block is not None else [pref] + [t for t in FRONT_TOK_BLOCKS if t < pref]
    keeps = [ln_keep_d] if ln_keep_d is not None else [True, False]
    if kind == "rms":
        keeps = [False]                     # RMSNorm은 평균 뺀 값이 없다
    for tb in blocks:
        for keep in keeps:
            c = min(LN_CHUNK, tb)
            need = attn_front_sbuf_bytes(D, F, tb, c, keep, ln_presum, w_ring, rope, v_token, x_bytes, kind, masked)
            if need <= budget:
                return tb, c, keep, need
    tb, keep = blocks[-1], keeps[-1]
    c = min(LN_CHUNK, tb)
    return tb, c, keep, attn_front_sbuf_bytes(D, F, tb, c, keep, ln_presum, w_ring, rope, v_token, x_bytes, kind,
                                              masked)


@nki.jit
def attn_front_fm(x_T, scale1p, shift, wq_t=None, wk_t=None, wv_t=None, q_norm_w=None, k_norm_w=None,
                  rope_T=None, head_dim=128, eps=1e-6, norm_eps=1e-6, layout="sample", v_layout="token",
                  tok_block="auto", w_ring="auto", x_dma_split="auto", ln_presum=True, ln_keep_d=None, rsqrt_engine="scalar",
                  store_dma="qk_sw", w_dma=None, store_merge=True, qk_stat="pe", ln_sum_on_pe=False,
                  ln_presum_engine="vector", ln_spread=1.0, psum_ring=False, v_last=True, qk_defer=None,
                  qk_store=None, first_block=None, x_dma="auto", x_norm="layer", key_mask=None, mask_tail=None):
    """residual -> (q, k, v). 반환: 요청한 출력의 튜플, (q, k, v) 순서에서 가중치를 준 것만.

    x_T:      [D, T] HBM bf16 또는 fp32. T = B * L(샘플당 토큰), 샘플마다 토큰이 연속이다. fp32면 LayerNorm을
              반올림하지 않은 잔차로 한다. q, k, v는 어느 쪽이든 bf16이다.
    scale1p:  [B, D] (1 + scale), shift: [B, D]. float32 권장.
    wq_t, wk_t: attn_tile_qk_weight(q_proj/k_proj.weight, head_dim) [F/128, 128, D/128, 128] bf16. 없으면 None.
    wv_t:     v_layout="token"이면 attn_tile_v_weight_tm(v_proj.weight) [F/G, 128, D/128, G],
              "feature"면 attn_tile_weight(v_proj.weight) [F/128, 128, D/128, 128]. 없으면 None.
    q_norm_w, k_norm_w: head별 RMSNorm 가중치 [head_dim] (float32 권장). None이면 정규화하지 않는다.
    rope_T:   attn_rope_table_fm(rope) [2, head_dim/2, L] fp32. None이면 RoPE를 걸지 않는다.
    layout:   q, k(와 특징 우선 v)의 배치.
              "sample" -> [B*F, L]  ([B, F, L]이 연속. attention_fm에 heads=B*H로 그대로 넘긴다)
              "global" -> [F, T]
    v_layout: "token"   -> v [L, B*F] (layout="sample") 또는 [T, F] ("global"). attention_fm의 v_layout="token"
              "feature" -> q와 같은 배치
    tok_block: 코어 안 토큰 블록. 가중치를 블록마다 한 번 다시 읽는다.
    tok_block, w_ring, x_dma_split의 "auto": bf16 잔차면 512, 4, 4(예전 값 그대로), fp32 잔차면 X32_FRONT의 값이다.
             fp32 잔차는 블록마다 실을 x가 두 배라, x DMA가 몰리는 동안 가중치 링이 비지 않게 링을 깊게 하고 x를 잘게
             나눈다. q/k 없이 특징 우선 v만 내는 호출(마지막 층)은 LayerNorm이 시간을 정하므로 블록을 키운다.
             tok_block "auto"의 값은 선호 값이고, SBUF에 들어가지 않으면 attn_front_plan이 더 작은 블록을 고른다.
    ln_keep_d: 평균 뺀 값(fp32)을 SBUF에 남길지. None이면 attn_front_plan이 SBUF가 허락할 때 켠다(Anima는 켜진다).
    first_block: 첫 블록 크기(None이면 tok_block). 첫 LayerNorm이 끝나야 행렬곱이 시작하므로 작게 둘 수 있다.
    rsqrt_engine: "scalar"(기본) 또는 "gpsimd".
    store_dma, w_dma: 출력 저장/가중치 DMA 발행 경로("sync" = Sync 엔진의 하드웨어 DGE, None = 컴파일러 기본인
             GpSimd software DGE). 출력 저장은 블록당 100개 가까운 DMA라 GpSimd 서술자 생성이 병목이 됐다.
    store_merge: q, k 짝 타일 하나의 head별 행 구간을 DMA 하나로 쓴다(HBM 쪽 3차원 패턴).
    qk_stat:  head별 제곱합. "vector": 두 타일 제곱을 VectorE가 더한 뒤 행렬곱 한 번. "pe": bf16 제곱 두 개를
             행렬곱 두 번으로 누산(VectorE 일 하나를 Tensor Engine 행렬곱 하나로 바꾼다).
    ln_sum_on_pe, ln_presum_engine: LayerNorm 통계 배분(VectorE를 RoPE에 비워 두기 위한 선택지).
    ln_spread: 다음 블록 LayerNorm 단계를 이번 블록 일의 앞쪽 몇 비율에 펼칠지.
    psum_ring: PSUM bank를 명시 주소로 돌려 쓴다(LayerNorm 통계 2개 + 나머지 6개 링).
    v_last:   토큰 우선 v 그룹을 q/k 짝 몇 개마다 끼우되 블록의 마지막 일이 v가 되게 한다(꼬리 단축).
    qk_defer: q/k 짝의 마무리(제곱합 행렬곱 이후)를 몇 단위 뒤 projection 다음으로 미룰지. 0이면 바로.
             None이면 RoPE가 있을 때 2(칩에서 1, 2, 3, 4, 6을 재서 2가 가장 빨랐다), 없을 때 0(PSUM을 바로 읽는
             경로라 PSUM을 오래 잡지 않게).
    qk_store: "pair"(head마다 앞뒤 절반을 DMA 하나로) / "half"(절반 타일마다). None이면 RoPE 유무로 고른다
             (칩에서 cross 0.641 -> 0.600 ms로 pair가, self 1.502 -> 1.535 ms로 half가 빨랐다).
    x_norm:   잔차 쪽 정규화. "layer"(affine 없는 LayerNorm, Anima) 또는 "rms"(RMSNorm, 가중치는 scale1p에 접는다).
             정규화 조각은 nkidnn/kernels/norm.py의 PhaseNorm(attn_proj 변종)이다.
    x_dma:    LayerNorm x 적재의 DMA 경로(_dma_kw: None, "sync", "act", "static"). "auto"는 bf16 잔차면 None(컴파일러
             기본, 가중치와 같은 software DGE 큐), fp32 잔차면 X32_DMA_DEFAULT다.
    key_mask: HBM [B, L] fp32(1 유효, 0 채움) 또는 None(마스크 없음: 넣기 전과 같은 명령열). 실행 중 입력이다.
             마스크가 0인 토큰의 k와 v 출력을 정확히 0(부호 무관)으로 낸다. q는 건드리지 않고, 유효 토큰의 q·k·v는
             마스크 없는 실행과 비트 단위로 같다. 어텐션 커널(attention2_fm의 key_mask)의 계약 "마스크가 0인 키의 k_T 열과
             v 행은 호출자가 정확히 0으로 둔다"를 이 커널이 지킨다. v는 토큰 우선(v_layout="token")이어야 한다.
             꼬리 구간 [L - mask_tail, L) 밖의 마스크 값은 읽지 않는다(유효로 본다. attention2_fm과 같다).
             방법(꼬리에 걸치는 토큰 블록에서만): 마스크 행을 partition 보폭 0 DMA로 [128, 블록] fp32에 싣는다(꼬리 밖은 1).
             k는 RoPE 표 cos·sin에 마스크를 곱한 사본으로 RoPE를 걸어(블록마다 VectorE 두 명령) 채운 토큰이 0이 된다.
             RoPE가 없으면 rstd(또는 출력)에 마스크를 곱한다. v는 PSUM을 비우는 ScalarE 복사의 partition별 scale에
             마스크 열을 넣는다(명령이 늘지 않는다). 그 열은 bf16 마스크 행을 1열 행렬곱으로 전치해 만든다(128토큰마다 하나).
             다음 블록의 마스크 준비는 이번 블록 일 사이에 끼운다(DMA는 블록 처음, VectorE·Tensor Engine 일은 중간).
    mask_tail: 마스크가 1이 아닐 수 있는 샘플 끝 토큰 수(컴파일 시점 값, None이면 L). attention2_fm의 같은 인자와
             단위가 같다(샘플당 key 수). 이 구간에 걸치는 토큰 블록만 위 일을 한다.
    """
    D, T = x_T.shape
    B = scale1p.shape[0]
    Dt = D // P
    assert D % P == 0, "D must be a multiple of 128"
    assert T % B == 0, "T must be a multiple of the batch size"
    L = T // B
    assert layout in ("sample", "global") and v_layout in ("token", "feature")
    assert x_norm in KINDS, f"x_norm must be one of {KINDS}"
    # store_dma: "sync"(모두 Sync 하드웨어 DGE), None(모두 GpSimd software DGE),
    #            "qk_sw"(q/k는 software, v는 Sync), "v_sw"(q/k는 Sync, v는 software)
    if store_dma in ("static", None):
        qk_mode = v_mode = store_dma
    else:
        qk_mode = None if store_dma == "qk_sw" else "sync"
        v_mode = None if store_dma == "v_sw" else "sync"
    sdma_qk, sdma_v = _dma_kw(qk_mode), _dma_kw(v_mode)
    v_token = wv_t is not None and v_layout == "token"
    qk = [(nm, w, nw) for nm, w, nw in (("q", wq_t, q_norm_w), ("k", wk_t, k_norm_w)) if w is not None]
    assert len(qk) > 0 or wv_t is not None, "at least one of wq_t, wk_t, wv_t is required"
    if len(qk) > 0:
        Ft = qk[0][1].shape[0]
    elif v_token:
        Ft = wv_t.shape[0] * wv_t.shape[3] // P
    else:
        Ft = wv_t.shape[0]
    F = Ft * P
    for nm, w, _ in qk:
        assert tuple(w.shape) == (Ft, P, Dt, P), f"w{nm}_t must be [F/128, 128, D/128, 128]"
    vg = attn_v_group(F)
    if wv_t is not None:
        if v_token:
            assert tuple(wv_t.shape) == (F // vg, P, Dt, vg), "wv_t must be attn_tile_v_weight_tm(v_proj.weight)"
        else:
            assert tuple(wv_t.shape) == (Ft, P, Dt, P), "wv_t must be [F/128, 128, D/128, 128] for v_layout='feature'"
    half = head_dim // 2
    assert P % half == 0 and Ft % 2 == 0, "head_dim/2 must divide 128 and F/128 must be even"
    n_hp = P // half                     # 타일 하나에 들어가는 head 수(짝 배치)
    n_groups = Ft // 2
    rope = rope_T is not None
    if rope:
        assert tuple(rope_T.shape) == (2, half, L), "rope_T must be [2, head_dim/2, tokens per sample]"
    bf16, fp32 = nl.bfloat16, nl.float32          # bf16: hn, q/k/v 출력. 잔차 x_T는 bf16 또는 fp32
    assert x_T.dtype in (bf16, fp32), "x_T must be bf16 or fp32"
    x_bytes = 4 if x_T.dtype == fp32 else 2
    masked = key_mask is not None
    m_ts = 0
    if masked:
        assert tuple(key_mask.shape) == (B, L) and key_mask.dtype == fp32, "key_mask must be [B, L] fp32 (L tokens/sample)"
        assert wv_t is None or v_token, "key_mask: v must be token-major (v_layout='token')"
        assert wk_t is not None or wv_t is not None, "key_mask: no k or v projection to mask"
        m_len = L if mask_tail is None else int(mask_tail)
        assert 0 < m_len <= L, "mask_tail must be in (0, tokens per sample]"
        m_ts = L - m_len                          # 샘플 안 꼬리 시작 위치
    pref = None
    if tok_block == "auto":
        v_only = len(qk) == 0 and not v_token
        pref = X32_FRONT["tok_block_v_only" if v_only else "tok_block"] if x_bytes == 4 else 512
        tok_block = None
    if w_ring == "auto":
        w_ring = X32_FRONT["w_ring"] if x_bytes == 4 else 4
    if x_dma_split == "auto":
        x_dma_split = X32_FRONT["x_dma_split"] if x_bytes == 4 else 4
    budget = sbuf_budget()
    tok_block, ln_chunk, ln_keep_d, need = attn_front_plan(D, F, rope, v_token, x_bytes, tok_block, ln_keep_d, w_ring,
                                                           ln_presum, budget, pref or 512, x_norm, masked)
    assert need <= budget, (
        f"attn_front_fm SBUF per partition: need ~{need} B > {budget} B (tok_block {tok_block}, ln_keep_d {ln_keep_d}); "
        "lower tok_block")

    outs = {}
    for nm, _, _ in qk:
        outs[nm] = nl.ndarray((B * F, L) if layout == "sample" else (F, T), dtype=bf16, buffer=nl.shared_hbm)
    if wv_t is not None:
        if v_token:
            shape = (L, B * F) if layout == "sample" else (T, F)
        else:
            shape = (B * F, L) if layout == "sample" else (F, T)
        outs["v"] = nl.ndarray(shape, dtype=bf16, buffer=nl.shared_hbm)
    order = [nm for nm in ("q", "k", "v") if nm in outs]

    blocks = _core_blocks(T, tok_block, first_block)

    # ---- 변조 벡터, 정규화 가중치(partition별: 앞 절반 짝은 w[p mod half], 뒤 절반 짝은 w[half + p mod half])
    s1p_sb = nl.ndarray((P, B, Dt), dtype=fp32, buffer=nl.sbuf)
    shift_sb = nl.ndarray((P, B, Dt), dtype=fp32, buffer=nl.sbuf)
    norm_cols = {}
    # hn은 두 벌: 이번 블록 projection이 블록 내내 읽는 동안 다음 블록 LayerNorm이 다른 벌에 쓴다.
    hn_bufs = [nl.ndarray((P, Dt, tok_block), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    if x_dma == "auto":
        x_dma = X32_DMA_DEFAULT if x_bytes == 4 else None
    # 정규화 조각(norm.PhaseNorm, attn_proj 변종): 1 행렬과 x 덩어리, 평균 뺀 값 버퍼를 생성자가 잡는다.
    ln = PhaseNorm(x_T, D, T, L, eps, s1p_sb, shift_sb, ln_chunk, ln_keep_d, x_dma_split, _dma_kw(x_dma), kind=x_norm,
                   onezero_bf16=True,
                   acc2_engine=nisa.engine.gpsimd if ln_presum_engine == "gpsimd" else nisa.engine.vector,
                   rstd_mode=rsqrt_engine, psum=_PsumAlloc([0, 1] if psum_ring else None), sum_on_pe=ln_sum_on_pe)
    psum_main = _PsumAlloc([2, 3, 4, 5, 6, 7] if psum_ring else None)
    blk_ones = None
    if any(nw is not None for _, _, nw in qk):
        # 블록 대각 1 행렬: partition [j*half, (j+1)*half) 안에서만 더한다(head 하나의 합을 그 head에 브로드캐스트)
        blk_ones = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=blk_ones, value=0.0)
        for j in range(n_hp):
            nisa.memset(dst=blk_ones[j * half:(j + 1) * half, j * half:(j + 1) * half], value=1.0)

    def load_vectors():
        for b in range(B):
            _load_vec_pk(s1p_sb[0:P, b, 0:Dt], scale1p, Dt, b)
            _load_vec_pk(shift_sb[0:P, b, 0:Dt], shift, Dt, b)
        for nm, _, nw in qk:
            if nw is None:
                continue
            cols = nl.ndarray((P, 2), dtype=fp32, buffer=nl.sbuf)
            for part in (0, 1):
                for j in range(n_hp):
                    nisa.dma_copy(dst=cols[j * half:(j + 1) * half, part:part + 1],
                                  src=nw.ap(pattern=[[1, half], [1, 1]], offset=part * half))
            norm_cols[nm] = cols

    def load_cs(t0, tb):
        """블록 토큰 위치의 cos, sin [P, 2, tb] fp32. 짝 배치 타일의 partition p는 짝 번호 p mod half다."""
        cs = nl.ndarray((P, 2, tok_block), dtype=fp32, buffer=nl.sbuf)
        for w_i in (0, 1):
            for j in range(n_hp):
                for off, n, b in _segments(t0, tb, L):
                    pos = t0 + off - b * L
                    nisa.dma_copy(dst=cs[j * half:(j + 1) * half, w_i, off:off + n],
                                  src=rope_T[w_i, 0:half, pos:pos + n])
        return cs

    cs_next = None
    if len(blocks) > 0:
        first = ln.phases(hn_bufs[0], *blocks[0], fold=False, first=True)
        first[0]()               # 첫 x 덩어리를 가장 먼저 싣는다
        load_vectors()
        if rope:
            cs_next = load_cs(*blocks[0])
        for f in first[1:]:
            f()
    else:
        load_vectors()

    inv_hd = 1.0 / head_dim

    # ---- 키 마스크(key_mask): 꼬리 블록에서 채운 토큰의 k·v를 0으로(docstring의 key_mask 참고)
    k_rope = rope and wk_t is not None
    one_bf = None
    if masked and v_token:
        one_bf = nl.ndarray((1, 1), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=one_bf, value=1.0)

    def mask_load(t0, tb):
        """블록이 꼬리에 걸치면 마스크 행 [P, tb] fp32(partition 128개에 같은 행, 꼬리 밖은 1)를 싣는다. 아니면 None."""
        rngs = []
        for off, n, b in _segments(t0, tb, L):
            p0 = t0 + off - b * L
            lo = max(p0, m_ts)
            if lo < p0 + n:
                rngs.append((off + lo - p0, p0 + n - lo, b * L + lo))
        if not rngs:
            return None
        mrow = nl.ndarray((P, tok_block), dtype=fp32, buffer=nl.sbuf)
        a = 0
        for o, n, src0 in rngs:
            if o > a:
                nisa.memset(dst=mrow[0:P, a:o], value=1.0)
            nisa.dma_copy(dst=mrow[0:P, o:o + n], src=key_mask.ap(pattern=[[0, P], [1, n]], offset=src0))
            a = o + n
        if a < tb:
            nisa.memset(dst=mrow[0:P, a:tb], value=1.0)
        return {"row": mrow, "tb": tb}

    def mask_vec(mk, cs_blk):
        """VectorE 일: k용 RoPE 표 사본 cs * m(유효 토큰은 cos·sin 그대로, 채운 토큰은 0), v 열을 만들 bf16 행."""
        tb = mk["tb"]
        if k_rope:
            csk = nl.ndarray((P, 2, tok_block), dtype=fp32, buffer=nl.sbuf)
            for w_i in (0, 1):
                nisa.tensor_tensor(dst=csk[0:P, w_i, 0:tb], data1=cs_blk[0:P, w_i, 0:tb], data2=mk["row"][0:P, 0:tb],
                                   op=nl.multiply)
            mk["cs_k"] = csk
        if v_token:
            rb = nl.ndarray((1, tok_block), dtype=bf16, buffer=nl.sbuf)     # 0/1은 bf16에서 정확하다
            nisa.tensor_copy(dst=rb[0:1, 0:tb], src=mk["row"][0:1, 0:tb], engine=nisa.engine.vector)
            mk["row_bf"] = rb

    def mask_col(mk):
        """Tensor Engine 일: 토큰이 partition인 v 마스크 열 [P, 128토큰 타일]. 행 [1, 128]을 stationary, 1을 moving으로
        둔 수축 1짜리 1열 행렬곱이 전치다."""
        if not v_token:
            return
        tb = mk["tb"]
        nsub = _cdiv(tb, P)
        ps = psum_main.take()
        for j in range(nsub):
            ssz = min(P, tb - j * P)
            nisa.nc_matmul(dst=ps[0:ssz, j:j + 1], stationary=mk["row_bf"][0:1, j * P:j * P + ssz],
                           moving=one_bf[0:1, 0:1], accumulate=False)
        mcol = nl.ndarray((P, _cdiv(tok_block, P)), dtype=fp32, buffer=nl.sbuf)
        nfull = tb // P
        if nfull > 0:
            nisa.tensor_copy(dst=mcol[0:P, 0:nfull], src=ps[0:P, 0:nfull], engine=nisa.engine.vector)
        if nfull < nsub:
            r = tb - nfull * P
            nisa.tensor_copy(dst=mcol[0:r, nfull:nsub], src=ps[0:r, nfull:nsub], engine=nisa.engine.vector)
        mk["col"] = mcol

    def store(nm, src_sb, rows, t0, n):
        """특징 우선 출력: src_sb의 partition 구간을 특징 행으로 쓴다. rows: [(src partition, 특징 행, 행 수)].

        rows가 같은 간격으로 이어지면(짝 배치 타일의 head별 구간) HBM 쪽 3차원 패턴으로 DMA 하나에 쓴다.
        """
        dst = outs[nm]
        sdma = sdma_v if nm == "v" else sdma_qk
        merge = store_merge and qk_mode == "sync" and len(rows) > 1 and all(
            rows[i][0] == rows[0][0] + i * rows[0][2] and rows[i][2] == rows[0][2]
            and rows[i][1] - rows[i - 1][1] == rows[1][1] - rows[0][1] for i in range(1, len(rows)))
        cols = dst.shape[1]
        for off, n_, b in (_segments(t0, n, L) if layout == "sample" else [(0, n, 0)]):
            c0 = (t0 + off - b * L) if layout == "sample" else t0
            rbase = b * F if layout == "sample" else 0
            if merge:
                # SBUF 쪽도 partition을 (그룹, 행) 두 축으로 본다(partition_axes). HBM 쪽 바깥 축(그룹 수)이
                # partition 수와 맞아야 DMA가 내려간다. 하드웨어 DGE에서만 된다.
                p0, f0, nr = rows[0]
                step = rows[1][1] - rows[0][1]
                fsb = src_sb.shape[1]
                nisa.dma_copy(dst=dst.ap(pattern=[[step * cols, len(rows)], [cols, nr], [1, n_]],
                                         offset=(rbase + f0) * cols + c0),
                              src=src_sb.ap(pattern=[[nr * fsb, len(rows)], [fsb, nr], [1, n_]],
                                            offset=p0 * fsb + off, partition_axes=[0, 1]),
                              dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                continue
            for p0, f0, nr in rows:
                nisa.dma_copy(dst=dst[rbase + f0:rbase + f0 + nr, c0:c0 + n_], src=src_sb[p0:p0 + nr, off:off + n_],
                              **sdma)

    def store_v_tm(src_sb, ta, ssz, g):
        """토큰 우선 V: src_sb [토큰 ssz, vg]의 행(토큰)을 v[토큰, 특징 g*vg..]로 쓴다."""
        dst = outs["v"]
        for off, n_, b in _segments(ta, ssz, L):
            if layout == "global":
                nisa.dma_copy(dst=dst[ta + off:ta + off + n_, g * vg:(g + 1) * vg], src=src_sb[off:off + n_, 0:vg],
                              **sdma_v)
            else:
                tl = ta + off - b * L
                nisa.dma_copy(dst=dst[tl:tl + n_, b * F + g * vg:b * F + (g + 1) * vg],
                              src=src_sb[off:off + n_, 0:vg], **sdma_v)

    def store_pair(nm, ab_sb, g, t0, n):
        """짝 배치 결과 ab_sb [P, 2, tb](A, B)를 head마다 DMA 하나로 쓴다.

        head j(그룹 안)의 행 [h*dh, (h+1)*dh) = A의 partition [j*half, (j+1)*half) 다음에 B의 같은 구간.
        SBUF 쪽 [half partition, 2, n]과 HBM 쪽 [half 행, 2 조각(간격 half 행), n]의 모양이 같다.
        """
        dst = outs[nm]
        cols = dst.shape[1]
        for off, n_, b in (_segments(t0, n, L) if layout == "sample" else [(0, n, 0)]):
            c0 = (t0 + off - b * L) if layout == "sample" else t0
            rbase = b * F if layout == "sample" else 0
            for j in range(n_hp):
                f0 = (g * n_hp + j) * head_dim
                nisa.dma_copy(dst=dst.ap(pattern=[[cols, half], [half * cols, 2], [1, n_]],
                                         offset=(rbase + f0) * cols + c0),
                              src=ab_sb[j * half:(j + 1) * half, 0:2, off:off + n_], **sdma_qk)

    def pair_rows(g, part):
        """짝 배치 타일(2g+part)의 partition 구간 -> 원래 특징 행."""
        return [(j * half, (g * n_hp + j) * head_dim + part * half, half) for j in range(n_hp)]

    # ---- 블록 안 일의 순서: head 그룹마다 q 짝, k 짝(, 특징 우선 v 두 타일). 토큰 우선 v 그룹은 그 사이에 고르게.
    units = []
    for g in range(n_groups):
        for nm, w, nw in qk:
            units.append(("qk", nm, g, w, nw))
        if wv_t is not None and not v_token:
            units.append(("vf", "v", g, wv_t, None))
    if v_token:
        vu = [("vt", "v", g, wv_t, None) for g in range(F // vg)]
        if v_last and len(units) > 0:
            # q/k 일 n개마다 v 그룹 하나, 블록 끝은 v: 마지막 일의 비우기가 ScalarE 복사뿐이라 꼬리가 짧다
            merged, nq, nv = [], len(units), len(vu)
            for i, u in enumerate(units):
                merged.append(u)
                k = ((i + 1) * nv) // nq
                while len(merged) - (i + 1) < k:
                    merged.append(vu[len(merged) - (i + 1)])
            units = merged
        else:
            units = _merge_units(units, vu)
    # 가중치는 블록 경계를 넘어 한 줄로 흘린다(블록마다 새로 시작하면 첫 적재가 직전 블록 끝 슬롯을 기다린다).
    items = []
    v_items = []
    for kind, nm, g, w, _ in units:
        if kind == "vt":
            v_items.append((w, g))
        else:
            items += [(w, 2 * g), (w, 2 * g + 1)]
    stream = None
    if items:
        # 가중치 링은 가중치 dtype(bf16)이다. 잔차가 fp32여도 행렬곱은 bf16 hn과 bf16 가중치로 한다.
        w_dt = items[0][0].dtype
        ring = nl.ndarray((P, w_ring, W_CHUNK_TILES, P), dtype=w_dt, buffer=nl.sbuf)
        stream = _WeightStream(items * len(blocks), Dt, ring, w_dt, w_dma, psum_main)
    vstream = None
    if v_items:
        vring = nl.ndarray((P, 2, Dt, vg), dtype=wv_t.dtype, buffer=nl.sbuf)
        vstream = _WeightStream(v_items * len(blocks), Dt, vring, wv_t.dtype, w_dma, psum_main)

    pending = []   # 마무리(제곱합 행렬곱, rsqrt, RoPE, 저장)를 미룬 q/k 짝
    if qk_defer is None:
        qk_defer = 2 if rope else 0
    if qk_store is None:
        # RoPE가 있으면 절반씩(앞 절반 저장이 뒤 절반 계산을 기다리지 않게), 없으면 head마다 한 번(DMA 수 절반)
        qk_store = "half" if rope else "pair"
    mk_next = None
    if masked and len(blocks) > 0:
        mk_next = mask_load(*blocks[0])
        if mk_next is not None:
            mask_vec(mk_next, cs_next)
            mask_col(mk_next)
    u_vec = len(units) // 2                       # 다음 블록 마스크의 VectorE 일, 그 두 단위 뒤에 Tensor Engine 일
    u_col = min(len(units) - 1, u_vec + 2)
    for bi, (t0, tb) in enumerate(blocks):
        tiles = _tok_tiles(tb)
        hn_sb = hn_bufs[bi % 2]
        cs = cs_next
        mk, mk_next = mk_next, None
        nxt = []
        if bi + 1 < len(blocks):
            nxt = ln.phases(hn_bufs[(bi + 1) % 2], *blocks[bi + 1], fold=ln_presum)
        sched = _spread(nxt, len(units), ln_spread)
        for ui, (kind, nm, g, w, nw) in enumerate(units):
            for f in sched[ui]:
                f()
            if ui == 0 and rope and bi + 1 < len(blocks):
                cs_next = load_cs(*blocks[bi + 1])
            if masked and bi + 1 < len(blocks):
                if ui == 0:
                    mk_next = mask_load(*blocks[bi + 1])
                if mk_next is not None and ui == u_vec:
                    mask_vec(mk_next, cs_next)
                if mk_next is not None and ui == u_col:
                    mask_col(mk_next)
            if kind == "vt":
                mcol = None if mk is None else mk["col"]

                def evac(ps, s0, ssz, g=g, t0=t0, mcol=mcol):
                    v_sb = nl.ndarray((P, vg), dtype=bf16, buffer=nl.sbuf)
                    if mcol is None:
                        nisa.activation(dst=v_sb[0:ssz, 0:vg], op=nl.copy, data=ps)
                    else:
                        # 채운 토큰(partition)은 scale 0: 출력이 정확히 0, 유효 토큰은 scale 1로 값이 그대로다
                        j = s0 // P
                        nisa.activation(dst=v_sb[0:ssz, 0:vg], op=nl.copy, data=ps, scale=mcol[0:ssz, j:j + 1])
                    store_v_tm(v_sb, t0 + s0, ssz, g)
                vstream.tile_tm(hn_sb, 0, tb, evac)
                continue
            acc_a = stream.tile(hn_sb, tiles)
            acc_b = stream.tile(hn_sb, tiles)
            if kind == "vf":
                for part, acc in ((0, acc_a), (1, acc_b)):
                    o_sb = nl.ndarray((P, tok_block), dtype=bf16, buffer=nl.sbuf)
                    for n, (n0, nsz) in enumerate(tiles):
                        nisa.activation(dst=o_sb[0:P, n0:n0 + nsz], op=nl.copy, data=acc[n][0:P, 0:nsz])
                    store(nm, o_sb, [(0, (2 * g + part) * P, P)], t0, tb)
                continue
            cs_u, kmask = cs, None
            if mk is not None and nm == "k":
                # k: RoPE가 있으면 마스크를 곱한 표로 RoPE를 건다(채운 토큰은 0). 없으면 마무리에서 마스크를 곱한다.
                if k_rope:
                    cs_u = mk["cs_k"]
                else:
                    kmask = mk["row"]
            fin = _qk_pair(nm, g, acc_a, acc_b, tiles, nw is not None, rope, norm_cols.get(nm), cs_u, blk_ones,
                           inv_hd, norm_eps, store_pair if qk_store == "pair" else None,
                           lambda nm_, sb, part, g_, t0_, n_: store(nm_, sb, pair_rows(g_, part), t0_, n_),
                           t0, tb, tok_block, bf16, rsqrt_engine, qk_stat, psum_main, kmask)
            pending.append(fin)
            while len(pending) > qk_defer:
                pending.pop(0)()

    while pending:
        pending.pop(0)()
    return tuple(outs[nm] for nm in order)


def _qk_pair(nm, g, acc_a, acc_b, tiles, norm, rope, cols, cs, blk_ones, inv_hd, norm_eps, store_pair, store_half,
             t0, tb, tok_block, bf16, rsqrt_engine="scalar", qk_stat="pe", psum=None, kmask=None):
    """짝 배치 타일 A(앞 절반), B(뒤 절반)의 PSUM을 RMSNorm, RoPE를 걸어 bf16으로 내보낸다.

    kmask: RoPE가 없는 k의 키 마스크 행 [P, tb] fp32(None이면 없음). 출력에 곱한다(RMSNorm이면 rstd에 곱해 명령 하나).
    RoPE가 있으면 호출자가 마스크를 곱한 cs를 넘기고 kmask는 None이다.

    outA = rstd * (A*w_lo*cos - B*w_hi*sin),  outB = rstd * (B*w_hi*cos + A*w_lo*sin)

    두 단계로 나눈다. 지금 바로 하는 일은 PSUM 비우기(ScalarE: 제곱, 가중치 곱한 사본)뿐이고, 제곱합 행렬곱,
    rsqrt, RoPE, 저장은 돌려주는 finish()에 넣는다. 호출자가 finish()를 다음 짝의 projection 뒤에 부르면
    Tensor Engine이 제곱합 행렬곱 앞에서 ScalarE의 제곱을 기다리지 않는다.
    """
    fp32 = nl.float32
    parts = []
    for n, (n0, nsz) in enumerate(tiles):
        pa, pb = acc_a[n][0:P, 0:nsz], acc_b[n][0:P, 0:nsz]
        st = {"n0": n0, "nsz": nsz}
        if norm:
            if qk_stat == "pe":
                sqs = []
                for pp in (pa, pb):
                    sq = nl.ndarray((P, F_MOV), dtype=bf16, buffer=nl.sbuf)
                    nisa.activation(dst=sq[0:P, 0:nsz], op=nl.square, data=pp)
                    sqs.append(sq[0:P, 0:nsz])
                st["sq"] = sqs
            else:
                sq_a = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.sbuf)
                nisa.activation(dst=sq_a[0:P, 0:nsz], op=nl.square, data=pa)
                sq_b = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.sbuf)
                nisa.activation(dst=sq_b[0:P, 0:nsz], op=nl.square, data=pb)
                s_ = nl.ndarray((P, F_MOV), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=s_[0:P, 0:nsz], data1=sq_a[0:P, 0:nsz], data2=sq_b[0:P, 0:nsz], op=nl.add)
                st["sq"] = [s_[0:P, 0:nsz]]
        if norm and not rope:
            # RoPE가 없으면 마무리에서 PSUM을 바로 읽어 (A*w)*rstd 한 명령으로 끝낸다(ScalarE 사본이 필요 없다)
            st["ps"] = (pa, pb)
        elif norm or rope:
            # RMSNorm 가중치를 곱해 SBUF로 꺼낸다(partition별 scale이라 ScalarE가 공짜로 한다)
            a_w = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.sbuf)
            b_w = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.sbuf)
            for pp, part, dst in ((pa, 0, a_w), (pb, 1, b_w)):
                if norm:
                    nisa.activation(dst=dst[0:P, 0:nsz], op=nl.copy, data=pp, scale=cols[0:P, part:part + 1])
                else:
                    nisa.activation(dst=dst[0:P, 0:nsz], op=nl.copy, data=pp)
            st["ab"] = (a_w, b_w)
        else:
            outs_ = []
            for pp in (pa, pb):
                o = nl.ndarray((P, F_MOV), dtype=bf16, buffer=nl.sbuf)
                nisa.activation(dst=o[0:P, 0:nsz], op=nl.copy, data=pp)
                outs_.append(o)
            st["plain"] = outs_
        parts.append(st)

    def finish():
        if store_pair is not None:
            # A, B 결과를 한 텐서 [P, 2, tb]에 둔다. head 하나의 128행(앞 절반 64 + 뒤 절반 64)이 partition 64개 x
            # (A, B) 두 조각이라 DMA 하나로 쓸 수 있다(store_pair).
            out_ab = nl.ndarray((P, 2, tok_block), dtype=bf16, buffer=nl.sbuf)
            out_a = out_ab[0:P, 0, 0:tok_block]
            out_b = out_ab[0:P, 1, 0:tok_block]
        else:
            out_a = nl.ndarray((P, tok_block), dtype=bf16, buffer=nl.sbuf)
            out_b = nl.ndarray((P, tok_block), dtype=bf16, buffer=nl.sbuf)
        for st in parts:
            n0, nsz = st["n0"], st["nsz"]
            if "plain" in st:
                for o, dst in zip(st["plain"], (out_a, out_b)):
                    if kmask is None:
                        nisa.tensor_copy(dst=dst[0:P, n0:n0 + nsz], src=o[0:P, 0:nsz])
                    else:
                        nisa.tensor_tensor(dst=dst[0:P, n0:n0 + nsz], data1=o[0:P, 0:nsz],
                                           data2=kmask[0:P, n0:n0 + nsz], op=nl.multiply)
                continue
            rstd = None
            if norm:
                # head별 제곱합: 블록 대각 1 행렬과 곱하면 head마다 합이 그 head의 partition 전부에 온다
                ss = psum.take()
                for i, sq in enumerate(st["sq"]):
                    nisa.nc_matmul(dst=ss[0:P, 0:nsz], stationary=blk_ones[0:P, 0:P], moving=sq,
                                   accumulate=(i > 0), is_stationary_onezero=True)
                rstd = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.sbuf)
                _rsqrt(rstd[0:P, 0:nsz], ss[0:P, 0:nsz], inv_hd, norm_eps, rsqrt_engine)
                if kmask is not None:
                    rstd_m = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=rstd_m[0:P, 0:nsz], data1=rstd[0:P, 0:nsz], data2=kmask[0:P, n0:n0 + nsz],
                                       op=nl.multiply)
                    rstd = rstd_m
            if "ps" in st:
                for part, (pp, dst) in enumerate(zip(st["ps"], (out_a, out_b))):
                    nisa.scalar_tensor_tensor(dst=dst[0:P, n0:n0 + nsz], data=pp, op0=nl.multiply,
                                              operand0=cols[0:P, part:part + 1], op1=nl.multiply,
                                              operand1=rstd[0:P, 0:nsz])
                continue
            a_w, b_w = st["ab"]
            cos = cs[0:P, 0, n0:n0 + nsz]
            sin = cs[0:P, 1, n0:n0 + nsz]
            for x1, x2, sign, dst in ((a_w, b_w, nl.subtract, out_a), (b_w, a_w, nl.add, out_b)):
                t1 = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=t1[0:P, 0:nsz], data1=x1[0:P, 0:nsz], data2=cos, op=nl.multiply)
                t2 = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=t2[0:P, 0:nsz], data1=x2[0:P, 0:nsz], data2=sin, op=nl.multiply)
                if norm:
                    t3 = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=t3[0:P, 0:nsz], data1=t1[0:P, 0:nsz], data2=t2[0:P, 0:nsz], op=sign)
                    nisa.tensor_tensor(dst=dst[0:P, n0:n0 + nsz], data1=t3[0:P, 0:nsz], data2=rstd[0:P, 0:nsz],
                                       op=nl.multiply)
                else:
                    nisa.tensor_tensor(dst=dst[0:P, n0:n0 + nsz], data1=t1[0:P, 0:nsz], data2=t2[0:P, 0:nsz],
                                       op=sign)
        if store_pair is not None:
            store_pair(nm, out_ab, g, t0, tb)
        else:
            store_half(nm, out_a, 0, g, t0, tb)
            store_half(nm, out_b, 1, g, t0, tb)

    return finish


# ---------------------------------------------------------------------------
# attn_back_fm
# ---------------------------------------------------------------------------

BACK_TOK_BLOCKS = (1024, 768, 512, 384, 256, 128)   # tok_block="auto"의 후보(큰 것부터)


def attn_back_sbuf_bytes(D, F, B, tok_block, w_ring, x_bytes=2, out_bytes=2, n_obuf=2):
    """attn_back_fm이 잡는 SBUF 버퍼의 partition당 합(바이트). 자동 계획(tok_block="auto")이 블록을 고를 때 쓴다.

    tok_block은 실제로 잡는 블록 길이(코어의 블록 가운데 가장 긴 것, 첫 블록 포함)다. n_obuf: o 블록 벌 수(블록이
    하나면 1). residual 재적재와 출력 스테이징은 블록 루프 안에서 잡으므로 두 벌씩 센다(ffn_sbuf_bytes와 같은 관례).
    이 합이 SBUF를 넘어도 컴파일되는 경우가 많다(칩 컴파일러가 수명을 보고 자리를 다시 쓴다. o 두 벌만으로 한도를 넘는
    F=6144 tok_block 1536·2040도 컴파일됐다. 그때 두 벌이 겹쳐 실리는지는 확인하지 않았다). 자동 계획은 이 합이 예산 안에
    드는 블록을 고르고(다음 블록 o를 미리 싣는 여유를 지키려고), assert는 attn_back_sbuf_need_bytes(하한)로 한다.
    """
    Dt, Ft = D // P, F // P
    return (n_obuf * 2 * Ft * tok_block                   # o 블록 (bf16)
            + 2 * w_ring * W_CHUNK_TILES * P              # 가중치 링 (bf16)
            + 2 * (x_bytes + out_bytes) * tok_block       # residual 재적재, 출력 스테이징
            + 4 * B * Dt)                                 # gate 벡터 (fp32)


def attn_back_sbuf_need_bytes(D, F, B, tok_block, w_ring):
    """attn_back_fm이 SBUF에 반드시 함께 두어야 하는 텐서의 partition당 바이트(하한). 커널 assert가 쓰는 값이다.

    칩 컴파일러는 텐서마다 수명을 보고 자리를 다시 쓴다(커널에서는 HBM으로 내리지 않는다). 그래서 잡은 버퍼의 합
    (attn_back_sbuf_bytes)은 실패 조건이 아니다. 늘 함께 사는 것: 가중치 링과 gate 벡터(커널 내내), 그리고 행렬곱이
    읽는 o 블록 한 벌(행렬곱 명령 하나가 o 텐서 전체와 링을 함께 쓴다). 하한이라 컴파일되는 구성을 막지 않는다.
    칩 컴파일 결과(scripts/remote/k1_compile_probe.py, 2026-12-08, Trn2, D=6144, LNC 2, main 커널을 컴파일만):
        F=6144: tok_block 2040은 이 값 212,416 B로 컴파일되고 2048은 213,184 B로 NCC_IBIR229(한도 212,984 B).
        F=6400: 1960(212,576 B) 컴파일, 1984(214,976 B) 실패. w_ring 8: 1872(212,672 B) 컴파일, 1888(214,208 B) 실패.
        버퍼 합이 323,776 B인 F=6144 tok_block 1536, 221,376 B인 기본 tok_block 1024도 컴파일된다.
    """
    Dt, Ft = D // P, F // P
    return 2 * Ft * tok_block + 2 * w_ring * W_CHUNK_TILES * P + 4 * B * Dt


def attn_back_plan(D, F, B, tok_block=None, first_block=512, w_ring=4, x_bytes=2, out_bytes=2,
                   budget=SBUF_BYTES_TRN2, pin_out_bytes=None):
    """attn_back_fm의 SBUF 계획 -> (tok_block, bytes). 커널이 추적 단계에서 같은 함수를 부른다(tok_block="auto"일 때).

    tok_block이 None이면 BACK_TOK_BLOCKS에서 들어가는 가장 큰 값을 고른다(가중치를 블록마다 다시 읽으므로 클수록
    좋다). 바이트는 첫 블록과 큰 블록 가운데 긴 쪽, o 두 벌로 센다(토큰이 충분히 많을 때의 상한).
    pin_out_bytes: 계획 고정. 주면 블록은 출력 원소가 이 크기일 때(실제 구성)의 값으로 고르고, 돌려주는 바이트는
    out_bytes(검증 변형의 실제 출력)로 센다. 검증용 fp32 출력이 실제 구성과 다른 블록을 고르지 않게 한다.
    Anima(D=F=2048)는 기본 tok_block 1024로 약 94 KiB, Krea 폭(D=F=6144)은 1024에서 221,376 B라 768을 고른다(1024도
    칩에서 컴파일된다. 자동 계획은 다음 블록 o를 미리 실을 자리를 지키려고 버퍼 합으로 고른다. 두 블록의 속도는 재지 않았다).
    """
    pb = out_bytes if pin_out_bytes is None else pin_out_bytes
    blocks = [tok_block] if tok_block is not None else list(BACK_TOK_BLOCKS)
    tb = blocks[-1]
    for cand in blocks:
        if attn_back_sbuf_bytes(D, F, B, max(cand, first_block or 0), w_ring, x_bytes, pb) <= budget:
            tb = cand
            break
    return tb, attn_back_sbuf_bytes(D, F, B, max(tb, first_block or 0), w_ring, x_bytes, out_bytes)


@nki.jit
def attn_back_fm(x_T, o_T, gate, wo_t, o_layout="sample", tok_block=1024, first_block=512, w_ring="auto",
                 o_dma_split=4, out_dtype=None, x_dma="auto", out_dma="auto", pin_plan=True):
    """out = x + gate * (W_o o). 반환: [D, T], x_T와 같은 dtype(out_dtype로 바꿀 수 있다, 검증용).

    x_T:   [D, T] HBM bf16 또는 fp32 (T = B * L). fp32면 residual 덧셈을 반올림하지 않은 잔차로 하고 fp32로 쓴다.
    o_T:   어텐션 출력 bf16. o_layout "sample"이면 [B*F, L]([B, F, L] 연속, attention_fm 출력 그대로),
           "global"이면 [F, T].
    gate:  [B, D] float32 권장.
    wo_t:  attn_tile_weight(output_proj.weight) [D/128, 128, F/128, 128] bf16.
    tok_block: 코어 안 토큰 블록. first_block: 첫 블록만 작게 해서 첫 행렬곱까지의 적재 지연을 줄인다.
             "auto"면 attn_back_plan이 버퍼 합이 SBUF 예산에 드는 가장 큰 블록을 고른다. 함께 살 수밖에 없는 텐서가
             SBUF를 넘으면(컴파일이 실패하는 크기, attn_back_sbuf_need_bytes) 추적 단계에서 assert로 멈춘다.
    x_dma, out_dma: residual 재적재와 출력 저장의 DMA 경로(_dma_kw). "auto"는 bf16 잔차면 None(컴파일러 기본),
             fp32 잔차면 X32_BACK_DMA다(칩에서 sync/act/static 조합이 모두 기본보다 느렸다).
    w_ring:  가중치 링 깊이. "auto"는 bf16 잔차면 4, fp32 잔차면 X32_BACK_W_RING(잔차 DMA가 두 배라 링을 깊게 한다).
    pin_plan: 계획 고정(tok_block="auto"일 때). True면 블록을 출력이 잔차 dtype일 때(실제 구성)의 값으로 고른다.
    """
    D, T = x_T.shape
    B = gate.shape[0]
    Dt = D // P
    Ft = wo_t.shape[2]
    F = Ft * P
    assert tuple(wo_t.shape) == (Dt, P, Ft, P), "wo_t must be [D/128, 128, F/128, 128]"
    assert T % B == 0
    L = T // B
    if o_layout == "global":
        assert tuple(o_T.shape) == (F, T), "o_T must be [F, T] for o_layout='global'"
    else:
        assert o_layout == "sample", "o_layout must be 'sample' or 'global'"
        assert tuple(o_T.shape) == (B * F, L), "o_T must be [B*F, L] for o_layout='sample'"
    xdt, fp32 = x_T.dtype, nl.float32          # 잔차 dtype(bf16 또는 fp32). o 버퍼는 o_T의 dtype(bf16)
    assert xdt in (nl.bfloat16, fp32), "x_T must be bf16 or fp32"
    o_dt = x_T.dtype if out_dtype is None else out_dtype
    if w_ring == "auto":
        w_ring = X32_BACK_W_RING if xdt == fp32 else 4
    if x_dma == "auto":
        x_dma = X32_BACK_DMA[0] if xdt == fp32 else None
    if out_dma == "auto":
        out_dma = X32_BACK_DMA[1] if xdt == fp32 else None
    xr_kw, out_kw = _dma_kw(x_dma), _dma_kw(out_dma)
    out = nl.ndarray((D, T), dtype=o_dt, buffer=nl.shared_hbm)

    # ---- SBUF 계획(넘치면 시뮬레이터는 통과하고 칩 컴파일이 NCC_INLA001로 죽으므로 추적 단계에서 막는다)
    budget = sbuf_budget()
    x_bytes = 4 if xdt == fp32 else 2
    out_bytes = 4 if o_dt == fp32 else 2
    if tok_block == "auto":
        tok_block, _ = attn_back_plan(D, F, B, None, first_block, w_ring, x_bytes, out_bytes, budget,
                                      pin_out_bytes=x_bytes if pin_plan else None)

    # 첫 블록은 작게(o 적재를 빨리 끝내 행렬곱을 일찍 시작), 나머지는 크게(가중치 재적재를 줄인다)
    t_lo, n_tok = core_token_range(T, nl.num_programs(), nl.program_id(0))
    t_hi = t_lo + n_tok
    blocks = []
    t = t_lo
    while t < t_hi:
        sz = min(first_block if not blocks else tok_block, t_hi - t)
        blocks.append((t, sz))
        t += sz
    tb_max = max([n for _, n in blocks] + [1])
    need = attn_back_sbuf_need_bytes(D, F, B, tb_max, w_ring)
    assert need <= budget, (
        f"attn_back_fm SBUF: tensors that must stay resident need ~{need} B per partition > {budget} B (F {F}, block {tb_max}, "
        f"w_ring {w_ring}); lower tok_block/first_block or pass tok_block='auto'")

    gate_sb = nl.ndarray((P, B, Dt), dtype=fp32, buffer=nl.sbuf)
    # o 블록은 두 벌: 이번 블록을 읽는 동안 다음 블록을 싣는다.
    o_bufs = [nl.ndarray((P, Ft, tb_max), dtype=o_T.dtype, buffer=nl.sbuf) for _ in range(min(2, len(blocks)) or 1)]
    ring = nl.ndarray((P, w_ring, W_CHUNK_TILES, P), dtype=wo_t.dtype, buffer=nl.sbuf)

    def load_o(o_sb, t0, tb):
        ns = max(1, min(o_dma_split, Ft))
        for g in range(ns):
            k0, k1 = (Ft * g) // ns, (Ft * (g + 1)) // ns
            if o_layout == "global":
                nisa.dma_copy(dst=o_sb[0:P, k0:k1, 0:tb],
                              src=o_T.ap(pattern=[[T, P], [P * T, k1 - k0], [1, tb]], offset=k0 * P * T + t0))
            else:
                for off, n, b in _segments(t0, tb, L):
                    tl = t0 + off - b * L
                    nisa.dma_copy(dst=o_sb[0:P, k0:k1, off:off + n],
                                  src=o_T.ap(pattern=[[L, P], [P * L, k1 - k0], [1, n]],
                                             offset=(b * F + k0 * P) * L + tl))

    if len(blocks) > 0:
        load_o(o_bufs[0], *blocks[0])
    for b in range(B):
        _load_vec_pk(gate_sb[0:P, b, 0:Dt], gate, Dt, b)
    stream = _WeightStream([(wo_t, j) for j in range(Dt)] * len(blocks), Ft, ring, wo_t.dtype)

    for bi, (t0, tb) in enumerate(blocks):
        o_sb = o_bufs[bi % len(o_bufs)]
        tiles = _tok_tiles(tb)
        segs = _segments(t0, tb, L)
        for j in range(Dt):
            xr = nl.ndarray((P, tb_max), dtype=xdt, buffer=nl.sbuf)
            nisa.dma_copy(dst=xr[0:P, 0:tb], src=x_T[j * P:(j + 1) * P, t0:t0 + tb], **xr_kw)
            accs = stream.tile(o_sb, tiles)
            if j == 0 and bi + 1 < len(blocks):
                # 다음 블록 o는 이번 블록 첫 타일을 시작한 뒤 낸다(다른 벌이라 기다림이 없다)
                load_o(o_bufs[(bi + 1) % len(o_bufs)], *blocks[bi + 1])
            res = nl.ndarray((P, tb_max), dtype=o_dt, buffer=nl.sbuf)
            for n, (n0, nsz) in enumerate(tiles):
                for off, ln_, b in segs:
                    lo, hi = max(off, n0), min(off + ln_, n0 + nsz)
                    if hi <= lo:
                        continue
                    nisa.scalar_tensor_tensor(dst=res[0:P, lo:hi], data=accs[n][0:P, lo - n0:hi - n0],
                                              op0=nl.multiply, operand0=gate_sb[0:P, b, j:j + 1], op1=nl.add,
                                              operand1=xr[0:P, lo:hi])
            nisa.dma_copy(dst=out[j * P:(j + 1) * P, t0:t0 + tb], src=res[0:P, 0:tb], **out_kw)
    return out
