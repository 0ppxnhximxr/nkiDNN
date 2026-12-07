"""Gated delta rule(GDN) 청크 커널. 특징 우선 입출력, 핵심 계산은 fp32 피연산자.

    S_t = e^{g_t} S_{t-1} + k_t (β_t (v_t - (e^{g_t} S_{t-1})ᵀ k_t))ᵀ,   o_t = S_tᵀ (scale · q_t),   S_0 = 0
    S ∈ R^{D×D}(v head마다 하나), v head h는 k head h // (Hv / Hk)를 쓴다.

커널 둘이 같은 핵심(_gdn_core)을 쓴다.

gdn_chunk_fm(q_T, k_T, v_T, g, beta, consts, n_k_heads)       핵심만. q_T, k_T [Hk·D, L](L2 정규화된 값),
    v_T [Hv·D, L], g(log 감쇠 ≤ 0)·β [Hv, L], 모두 fp32 -> o_T [Hv·D, L] fp32. 검증과 nkilib gdn_cte와의 비교용.
gdn_fused_fm(conv, z, a, b, valid, a_log, dt_bias, norm_w, consts, n_k_heads[, conv_w])   앞뒤 단계까지.
    conv [2·Hk·D + Hv·D, L]
    bf16(q|k|v 채널), z [Hv·D, L], a·b [Hv, L] bf16, valid [1, L] fp32(1 유효, 0 채움), a_log·dt_bias [Hv, 1] fp32,
    norm_w [D, 1] fp32 -> y [Hv·D, L] bf16. conv_w [2·Hk·D + Hv·D, K] bf16을 주면 conv는 투영 출력 그대로(conv1d 앞)이고
    커널이 채널별 causal conv(K탭, 앞 K-1토큰은 청크 경계를 넘어 읽고 맨 앞은 0) + SiLU를 fp32로 한다:
        c = Σ_j w[:, j] · u[t - (K-1) + j],  x = silu(c)     (중간 bf16 반올림 없음, q·k·v는 fp32로 핵심에 들어간다)
    기준 구현(HF bf16)은 c와 x를 둘 다 bf16으로 반올림하지만 여기서는 하지 않는다. 근거(te_check full, C16 대비 비율):
    HF처럼 두 번 반올림하면 p1000이 1.03이었다(fp32 conv 0.65). nkilib conv1d처럼 SiLU 뒤에 한 번만 반올림하면 긴
    구간(1000토큰 이상) 기하평균이 0.638(T-T6 리뷰어 측정)로 fp32 conv의 0.692와 표본 5개로는 가르지 못한다.
    fp32로 둔 것은 반올림 자리를 늘리지 않는 쪽을 고른 것이고, 한 번 반올림보다 낫다는 근거는 없다.
    conv_w가 없으면 conv는 이미 conv1d + SiLU를 거친 값이다.
        q, k = x · rsqrt(Σ_d x² + l2_eps)(head별),   g = -exp(a_log) · softplus(a + dt_bias) · valid,
        β = sigmoid(b) · valid,   y = bf16(bf16(w · bf16(o · rsqrt(mean_d o² + eps))) · silu(z))
    (채운 토큰에서 g = β = 0이면 상태가 그대로 지나간다. 기준 구현이 a, b를 -1e4로 바꾼 것과 값이 같다.)
consts = gdn_consts()(호스트에서 한 번 만든 상수 행렬 묶음). L은 청크 길이 C(= 128 = partition 수)의 배수, D ≤ 128.
n_k_heads(Hk)는 명시 인자다: head 크기를 행 수로 거꾸로 세면 d_k ≠ d_v인 입력(예: d_k 64·Hk 4, d_v 128·Hv 4)이 오류 없이
다른 꼴(k head 2개 × 128)로 계산된다. 커널은 d_k = d_v = D만 받고, 다르면 assert로 멈춘다.
LNC 2에서는 v head를 코어 둘이 나눈다(이웃한 v head가 같은 코어에 있으므로 k head도 나뉜다).

청크(길이 C) 안에서 위치 r, Γ_r = Σ_{t≤r} g_t, 청크 시작 상태 S₀:
    A_rs = β_r e^{Γ_r-Γ_s} (k_r·k_s) (s < r),   T = (I + A)⁻¹
    R = diag(β) (V - diag(e^Γ) K S₀),   Ũ = T R
    O = diag(e^Γ) Q S₀ + P Ũ,   P_rs = e^{Γ_r-Γ_s} (q_r·k_s) (s ≤ r)
    S_C = e^{Γ_C} S₀ + (diag(e^{Γ_C-Γ}) K)ᵀ Ũ
(nkidnn.models.qwen35_text.gdn_chunk의 WY 꼴 Ũ = U - W S₀와 같은 식이다.)

지수는 차를 합으로 직접 만든다: Γ_r - Γ_s = Σ_{s<t≤r} g_t는 엄격 하삼각 1 행렬과 G[t, r] = g_t [t ≤ r]의 행렬곱
하나다(큰 누적값끼리 빼지 않는다). e^{Γ}는 곱하는 자리에만 쓴다(밑넘침은 0이 맞는 극한이다).

T는 Schur 배가로 만든다. Tᵀ = (I + B)⁻¹, B = Aᵀ(상삼각). M_ℓ = 크기 2^ℓ 대각 블록들의 역행렬(상삼각 배치),
    M_{ℓ+1} = M_ℓ - M_ℓ Y_ℓ,   Y_ℓ = mask_ℓ ⊙ (B M_ℓ)        (mask_ℓ: 블록 (2i, 2i+1), 블록 크기 b = 2^ℓ)
B M_ℓ은 stationary = A(하삼각 배치), moving = M_ℓ인 행렬곱 하나이고, 마스크는 PSUM에서 꺼낼 때 곱한다(VectorE).
M_ℓ Y는 stationary로 M_ℓᵀ = T_ℓ이 필요해서 단마다 전치가 하나 든다. M_1 = I - mask_0 ⊙ B는 원소 연산이다.
마지막 M_7 = Tᵀ가 순차 단계의 stationary다(Ũ = T R).
칩에서 해 보고 버린 꼴(S 4096, 실제 층 0 입력, nrtpy device):
- 바뀌는 홀수 블록 열(64열)만 moving으로: fp32 행렬곱은 N = 64가 N = 128보다 느렸다(428 ns 대 224 ns,
  pe_fp32_probe.py).
- stationary A - I로 W = I - Y를 VectorE 한 번에 만들고 M_{ℓ+1} = M_ℓ W를 ScalarE로 꺼내는 꼴: VectorE 일은 반이
  되지만 사슬이 ScalarE를 거치고 GpSimd 일(A - I)이 늘어 4.93 ms로 느려졌다(이 꼴 4.33 ms).

fp32 행렬곱은 칩에서 두 번(LDWEIGHTS + MATMUL 두 쌍)으로 돌고 시간은 moving 열 수에 비례한다(N = 128에 224 ns,
bf16의 4배. stationary를 바꾸는 비용은 보이지 않았다). fp32 전치는 111 ns다.

엔진 큐는 프로그램 순서대로 돈다. head 하나의 사슬(행렬곱 → 마스크 → 행렬곱 → ...)을 끝까지 내면 엔진들이 서로를
기다리므로, v head 여러 개(hg개)를 묶어 단계마다 묶음 전체를 내고, 묶음 둘을 단계 단위로 엇갈려 낸다(_interleave).
엇갈림의 제약: 청크 n+1의 묶음은 22번째 단계에서 상태 S를 읽고 청크 n의 같은 묶음은 24번째 단계에서 그것을 쓴다.
그래서 같은 묶음의 이웃한 청크가 2단계 이상 떨어져 들어와야 한다(코어당 묶음이 G개면 새 생성기 사이 간격
offset ≥ ⌈2 / G⌉). 프로그램 순서가 이것을 어기면 읽기가 쓰기보다 앞서 예전 상태(또는 쓰지 않은 버퍼)를 읽는다.
_gdn_core가 offset을 이 조건에 맞추고, _group은 추적할 때 읽기·쓰기 순서를 확인해 어기면 assert로 멈춘다.
DMA는 청크마다 q, k, v, 출력을 한 번씩 낸다(GpSimd가 DMA 명령 하나에 약 0.8 µs를 쓴다).
묶음 크기·깊이(hg:depth)별 시간(S 4096, Qwen3.5 head 수, 실제 층 0 입력, nrtpy device, 같은 세션 3번): 4:1 4.97,
4:2 4.29, 2:2 4.39, 4:3 4.10, 4:4 3.91, 1:8 3.98, 2:8 3.77, 3:4 3.73, 2:4 3.68, 2:6 3.58 ms(기본값). nkilib gdn_cte 5.21 ms.

행렬곱 nisa.nc_matmul(stationary [K, M], moving [K, N]) -> [M, N] = stationaryᵀ · moving(수축은 partition 축).
"""

from __future__ import annotations

import numpy as np

import nki
import nki.isa as nisa
import nki.language as nl

P = 128
N_LEVELS = 7          # log2(128)
# consts 묶음 안의 [P, P] 상수 위치
C_I, C_UINC, C_LSTR, C_ONES, C_W0 = 0, 1, 2, 3, 4
C_MASK = 5            # mask_1 .. mask_6 (상삼각 배치)
N_CONSTS = C_MASK + N_LEVELS - 1
N_CONST_COLS = N_CONSTS * P


def gdn_consts(C: int = P) -> np.ndarray:
    """커널 상수 묶음 [C, N_CONST_COLS] fp32(NumPy). 청크 길이로만 정해진다(모델과 무관).

    I, UINC[s, r] = [s ≤ r], LSTR[t, s] = [t > s], ONES, W0[r, s] = -[r 홀수, s = r - 1](ℓ = 0 블록, 하삼각 배치),
    MASK_ℓ[a, c] = [a // b 짝수이고 c // b = a // b + 1], b = 2^ℓ (ℓ = 1..6, 상삼각 배치)."""
    assert C == P, "chunk length must equal the partition count (128)"
    i = np.arange(C)
    mats = [np.eye(C), (i[:, None] <= i[None, :]), (i[:, None] > i[None, :]), np.ones((C, C)),
            -((i[:, None] % 2 == 1) & (i[None, :] == i[:, None] - 1)).astype(np.float32)]
    for lvl in range(1, N_LEVELS):
        b = 1 << lvl
        a, c = i[:, None] // b, i[None, :] // b
        mats.append((a % 2 == 0) & (c == a + 1))
    return np.concatenate([m.astype(np.float32) for m in mats], axis=1)


def _groups(n: int, size: int):
    return [list(range(s, min(s + size, n))) for s in range(0, n, size)]


def _interleave(gens, depth, offset):
    """생성기들을 단계(yield) 단위로 엇갈려 돌린다. 동시에 최대 depth개, 새 생성기는 앞 것이 offset단계 나아간 뒤
    들어온다. 생성기 하나 = head 묶음 하나의 일이고, 단계마다 그 묶음의 명령을 프로그램 순서에 낸다."""
    active = []
    pending = iter(gens)
    nxt = next(pending, None)
    since = offset
    while active or nxt is not None:
        if nxt is not None and (not active or (len(active) < depth and since >= offset)):
            active.append(nxt)
            nxt = next(pending, None)
            since = 0
        for gen in list(active):
            try:
                next(gen)
            except StopIteration:
                active.remove(gen)
        since += 1


def _rstd(dst, src, scale, eps, mode, tmp):
    """dst = (src · scale + eps)^(-1/2). src는 PSUM. mode "lnexp": ScalarE ln, exp(exp와 같은 표).
    "gpsimd": ScalarE가 src · scale + eps를 SBUF로 꺼내고 GpSimd rsqrt(1 ULP). ScalarE rsqrt는 쓰지 않는다(표 바꿈)."""
    if mode == "gpsimd":
        nisa.activation(dst=tmp, op=nl.copy, data=src, scale=scale, bias=eps)
        nisa.tensor_scalar(dst=dst, data=tmp, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
    else:
        assert mode == "lnexp", f"unknown rstd mode {mode}"
        nisa.activation(dst=tmp, op=nl.log, data=src, scale=scale, bias=eps)
        nisa.activation(dst=dst, op=nl.exp, data=tmp, scale=-0.5)


def _heads_ap(t, row0, D, nh, L, c0, C):
    """특징 우선 HBM 텐서 t [H·D, L]에서 head row0/D부터 nh개, 토큰 c0..c0+C를 [D, nh, C]로 읽는 접근 패턴."""
    return t.ap(pattern=[[L, D], [D * L, nh], [1, C]], offset=row0 * L + c0)


# --------------------------------------------------------------------------- 입출력(핵심 밖의 일)
#
# load_chunk는 청크 하나의 입력을 싣고 그 청크의 상태(dict)를 돌려준다: "kq" [P, nk, 2, C](k head마다 k 다음 q,
# fp32 정규화된 값. k와 q를 붙여 두면 KKᵀ와 KQᵀ가 stationary(k)가 같은 행렬곱 하나가 된다), "v" [P, Hc, C],
# 그리고 출력 버퍼 "ob". 청크 상태를 IO 객체에 두지 않는 것은 청크가 엇갈려 돌기 때문이다.


def _sq(cst, i):
    return cst[0:P, i * P:(i + 1) * P]


class _PlainIO:
    """gdn_chunk_fm: fp32 q, k, v, g, β를 그대로 싣고 o를 fp32로 내린다."""

    def __init__(self, q_T, k_T, v_T, g, beta, out, D, L):
        self.q_T, self.k_T, self.v_T, self.g, self.beta, self.out = q_T, k_T, v_T, g, beta, out
        self.D, self.L = D, L
        self.v_dtype = nl.float32

    def gb_rows(self, h0, Hc, L, cst):
        g_all = nl.ndarray((Hc, L), dtype=nl.float32, buffer=nl.sbuf)
        b_all = nl.ndarray((Hc, L), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=g_all, src=self.g[h0:h0 + Hc, 0:L])
        nisa.dma_copy(dst=b_all, src=self.beta[h0:h0 + Hc, 0:L])
        return g_all, b_all

    def load_chunk(self, kh0, nk, h0, Hc, c0, C, cst):
        D, L = self.D, self.L
        kq = nl.ndarray((P, nk, 2, C), dtype=nl.float32, buffer=nl.sbuf)
        va = nl.ndarray((P, Hc, C), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=kq[0:D, 0:nk, 0, 0:C], src=_heads_ap(self.k_T, kh0 * D, D, nk, L, c0, C))
        nisa.dma_copy(dst=kq[0:D, 0:nk, 1, 0:C], src=_heads_ap(self.q_T, kh0 * D, D, nk, L, c0, C))
        nisa.dma_copy(dst=va[0:D], src=_heads_ap(self.v_T, h0 * D, D, Hc, L, c0, C))
        ob = nl.ndarray((P, Hc, C), dtype=nl.float32, buffer=nl.sbuf)
        return {"kq": kq, "v": va, "ob": ob}

    def emit(self, ch, js, C, ps_o, cst):
        D = self.D
        for j in js:
            nisa.activation(dst=ch["ob"][0:D, j, 0:C], op=nl.copy, data=ps_o[j][0:D, 0:C])

    def end_chunk(self, ch, h0, Hc, c0, C):
        nisa.dma_copy(dst=_heads_ap(self.out, h0 * self.D, self.D, Hc, self.L, c0, C), src=ch["ob"][0:self.D])


class _FusedIO:
    """gdn_fused_fm: conv1d 출력(bf16)에서 q, k를 L2 정규화하고, a, b에서 g, β를 만들고, o에 gated RMSNorm × silu(z)를
    걸어 bf16으로 내린다."""

    def __init__(self, conv, z, a, b, valid, a_log, dt_bias, norm_w, out, Hk, D, L, l2_eps, eps, rstd_mode,
                 conv_w=None):
        self.conv, self.z, self.a, self.b, self.valid = conv, z, a, b, valid
        self.a_log, self.dt_bias, self.norm_w, self.out = a_log, dt_bias, norm_w, out
        self.Hk, self.D, self.L, self.l2_eps, self.eps, self.rstd_mode = Hk, D, L, l2_eps, eps, rstd_mode
        self.conv_w = conv_w
        self.K = conv_w.shape[1] if conv_w is not None else 0
        self.v_dtype = nl.float32 if conv_w is not None else nl.bfloat16
        self.w = None
        self.cw = None

    def gb_rows(self, h0, Hc, L, cst):
        fp32 = nl.float32
        a_r = nl.ndarray((Hc, L), dtype=nl.bfloat16, buffer=nl.sbuf)
        b_r = nl.ndarray((Hc, L), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=a_r, src=self.a[h0:h0 + Hc, 0:L])
        nisa.dma_copy(dst=b_r, src=self.b[h0:h0 + Hc, 0:L])
        val = nl.ndarray((Hc, L), dtype=fp32, buffer=nl.sbuf)       # valid 행을 head 수만큼 펼쳐 싣는다
        nisa.dma_copy(dst=val, src=self.valid.ap(pattern=[[0, Hc], [1, L]], offset=0))
        alog = nl.ndarray((Hc, 1), dtype=fp32, buffer=nl.sbuf)
        dtb = nl.ndarray((Hc, 1), dtype=fp32, buffer=nl.sbuf)
        nisa.dma_copy(dst=alog, src=self.a_log[h0:h0 + Hc, 0:1])
        nisa.dma_copy(dst=dtb, src=self.dt_bias[h0:h0 + Hc, 0:1])
        nea = nl.ndarray((Hc, 1), dtype=fp32, buffer=nl.sbuf)            # -exp(a_log)
        nisa.activation(dst=nea, op=nl.exp, data=alog)
        nisa.tensor_scalar(dst=nea, data=nea, op0=nl.multiply, operand0=-1.0, engine=nisa.engine.vector)
        sp = nl.ndarray((Hc, L), dtype=fp32, buffer=nl.sbuf)
        nisa.activation(dst=sp, op=nl.softplus, data=a_r, bias=dtb)
        g_all = nl.ndarray((Hc, L), dtype=fp32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=g_all, data=sp, op0=nl.multiply, operand0=nea, op1=nl.multiply, operand1=val)
        sg = nl.ndarray((Hc, L), dtype=fp32, buffer=nl.sbuf)
        nisa.activation(dst=sg, op=nl.sigmoid, data=b_r)
        b_all = nl.ndarray((Hc, L), dtype=fp32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=b_all, data1=sg, data2=val, op=nl.multiply)
        # 출력 RMSNorm 가중치(특징 = partition)
        self.w = nl.ndarray((P, 1), dtype=fp32, buffer=nl.sbuf)
        nisa.dma_copy(dst=self.w[0:self.D, 0:1], src=self.norm_w[0:self.D, 0:1])
        if self.conv_w is not None:      # conv 탭 가중치: k, q, v 행 묶음마다 [D, head, K](채널 = partition)
            D, K, Hk = self.D, self.K, self.Hk
            kh0, nk = self.kh0, self.nk
            self.cw = {}
            for name, row0, nh in (("k", (Hk + kh0) * D, nk), ("q", kh0 * D, nk), ("v", (2 * Hk + h0) * D, Hc)):
                t = nl.ndarray((P, nh, K), dtype=self.conv_w.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=t[0:D], src=self.conv_w.ap(pattern=[[K, D], [D * K, nh], [1, K]], offset=row0 * K))
                t32 = nl.ndarray((P, nh, K), dtype=fp32, buffer=nl.sbuf)     # ScalarE scale은 fp32만 받는다
                nisa.tensor_copy(dst=t32[0:D], src=t[0:D], engine=nisa.engine.vector)
                self.cw[name] = t32
        return g_all, b_all

    def _load_halo(self, row0, nh, c0, C):
        """conv 입력 행 묶음(head nh개)을 앞 K-1토큰까지 [D, nh, C + K - 1]로 싣는다(맨 앞 청크의 앞자리는 0)."""
        D, L, K = self.D, self.L, self.K
        H = K - 1
        u = nl.ndarray((P, nh, C + H), dtype=nl.bfloat16, buffer=nl.sbuf)
        if c0 == 0:
            nisa.memset(dst=u[0:D, 0:nh, 0:H], value=0.0)
            nisa.dma_copy(dst=u[0:D, 0:nh, H:H + C], src=_heads_ap(self.conv, row0, D, nh, L, 0, C))
        else:
            nisa.dma_copy(dst=u[0:D], src=_heads_ap(self.conv, row0, D, nh, L, c0 - H, C + H))
        return u

    def _conv(self, cb, u, cw, nh, C):
        """cb [D, nh, C] fp32 = Σ_j cw[:, i, j] · u[:, i, j:j+C]. 첫 탭은 ScalarE(채널별 scale), 나머지는 VectorE
        곱-더하기(fp32, 기준 구현과 같은 탭 순서). SiLU는 load_chunk가 청크마다 한 번에."""
        D, K = self.D, self.K
        for i in range(nh):
            acc = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=acc[0:D], op=nl.copy, data=u[0:D, i, 0:C], scale=cw[0:D, i, 0:1])
            for j in range(1, K):
                tgt = cb[0:D, i, 0:C] if j == K - 1 else acc[0:D]
                nisa.scalar_tensor_tensor(dst=tgt, data=u[0:D, i, j:j + C], op0=nl.multiply,
                                          operand0=cw[0:D, i, j:j + 1], op1=nl.add, operand1=acc[0:D])

    def load_chunk(self, kh0, nk, h0, Hc, c0, C, cst):
        """k, q를 싣고 head별로 L2 정규화한다(제곱 → 특징 합 행렬곱 → rstd → 곱). v, z를 싣는다."""
        D, Hk, L = self.D, self.Hk, self.L
        cdt = nl.float32 if self.conv_w is not None else nl.bfloat16     # conv까지 하면 q·k·v를 fp32로 둔다
        raw = nl.ndarray((P, nk, 2, C), dtype=cdt, buffer=nl.sbuf)
        va = nl.ndarray((P, Hc, C), dtype=cdt, buffer=nl.sbuf)
        if self.conv_w is None:
            nisa.dma_copy(dst=raw[0:D, 0:nk, 0, 0:C], src=_heads_ap(self.conv, (Hk + kh0) * D, D, nk, L, c0, C))
            nisa.dma_copy(dst=raw[0:D, 0:nk, 1, 0:C], src=_heads_ap(self.conv, kh0 * D, D, nk, L, c0, C))
            nisa.dma_copy(dst=va[0:D], src=_heads_ap(self.conv, (2 * Hk + h0) * D, D, Hc, L, c0, C))
        else:
            uk = self._load_halo((Hk + kh0) * D, nk, c0, C)
            uq = self._load_halo(kh0 * D, nk, c0, C)
            uv = self._load_halo((2 * Hk + h0) * D, Hc, c0, C)
            ckq = nl.ndarray((P, nk, 2, C), dtype=nl.float32, buffer=nl.sbuf)
            cv = nl.ndarray((P, Hc, C), dtype=nl.float32, buffer=nl.sbuf)
            self._conv(ckq[0:P, 0:nk, 0, 0:C], uk, self.cw["k"], nk, C)
            self._conv(ckq[0:P, 0:nk, 1, 0:C], uq, self.cw["q"], nk, C)
            self._conv(cv, uv, self.cw["v"], Hc, C)
        za = nl.ndarray((P, Hc, C), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=za[0:D], src=_heads_ap(self.z, h0 * D, D, Hc, L, c0, C))
        # SiLU는 ScalarE 표가 exp와 달라서 청크마다 한곳에 모아 낸다(표 바꿈 두 번)
        if self.conv_w is not None:
            nisa.activation(dst=raw[0:D], op=nl.silu, data=ckq[0:D])
            nisa.activation(dst=va[0:D], op=nl.silu, data=cv[0:D])
        zs = nl.ndarray((P, Hc, C), dtype=nl.float32, buffer=nl.sbuf)                  # silu(z)
        nisa.activation(dst=zs[0:D], op=nl.silu, data=za[0:D])
        ob = nl.ndarray((P, Hc, C), dtype=nl.bfloat16, buffer=nl.sbuf)
        ONES = _sq(cst, C_ONES)
        ncol = nk * 2 * C
        raw2 = raw[0:D].reshape((D, ncol))
        sq = nl.ndarray((P, ncol), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sq[0:D], op=nl.square, data=raw2)
        kq = nl.ndarray((P, nk, 2, C), dtype=nl.float32, buffer=nl.sbuf)
        kq2 = kq[0:D].reshape((D, ncol))
        step = 4 * C                             # PSUM bank 하나(fp32 512열)
        for s0 in range(0, ncol, step):
            w = min(step, ncol - s0)
            ps = nl.ndarray((P, step), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps[0:D, 0:w], stationary=ONES[0:D, 0:D], moving=sq[0:D, s0:s0 + w])
            rn = nl.ndarray((P, step), dtype=nl.float32, buffer=nl.sbuf)
            tmp = nl.ndarray((P, step), dtype=nl.float32, buffer=nl.sbuf)
            _rstd(rn[0:D, 0:w], ps[0:D, 0:w], 1.0, self.l2_eps, self.rstd_mode, tmp[0:D, 0:w])
            nisa.tensor_tensor(dst=kq2[0:D, s0:s0 + w], data1=raw2[0:D, s0:s0 + w], data2=rn[0:D, 0:w],
                               op=nl.multiply)
        return {"kq": kq, "v": va, "zs": zs, "ob": ob}

    def emit(self, ch, js, C, ps_o, cst):
        """묶음 전체: o² → 특징 합(행렬곱 하나) → rstd → y1 = bf16(o · rstd) → y2 = bf16(w · y1) →
        y = bf16(y2 · silu(z)). silu(z)는 load_chunk가 청크마다 만들어 둔다."""
        D = self.D
        fp32, bf16 = nl.float32, nl.bfloat16
        nh = len(js)
        j0 = js[0]
        ONES = _sq(cst, C_ONES)
        zs = ch["zs"][0:D, j0:j0 + nh, 0:C]
        sq = nl.ndarray((P, nh, C), dtype=fp32, buffer=nl.sbuf)
        for i, j in enumerate(js):
            nisa.activation(dst=sq[0:D, i, 0:C], op=nl.square, data=ps_o[j][0:D, 0:C])
        ps = nl.ndarray((P, 4 * C), dtype=fp32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps[0:D, 0:nh * C], stationary=ONES[0:D, 0:D], moving=sq[0:D].reshape((D, nh * C)))
        rs = nl.ndarray((P, nh * C), dtype=fp32, buffer=nl.sbuf)
        tmp = nl.ndarray((P, nh * C), dtype=fp32, buffer=nl.sbuf)
        _rstd(rs[0:D], ps[0:D, 0:nh * C], 1.0 / D, self.eps, self.rstd_mode, tmp[0:D])
        y1 = nl.ndarray((P, nh, C), dtype=bf16, buffer=nl.sbuf)
        for i, j in enumerate(js):
            nisa.tensor_tensor(dst=y1[0:D, i, 0:C], data1=ps_o[j][0:D, 0:C], data2=rs[0:D, i * C:(i + 1) * C],
                               op=nl.multiply)
        y2 = nl.ndarray((P, nh, C), dtype=bf16, buffer=nl.sbuf)
        nisa.activation(dst=y2[0:D], op=nl.copy, data=y1[0:D], scale=self.w[0:D, 0:1])
        nisa.tensor_tensor(dst=ch["ob"][0:D, j0:j0 + nh, 0:C], data1=y2[0:D], data2=zs, op=nl.multiply)

    def end_chunk(self, ch, h0, Hc, c0, C):
        nisa.dma_copy(dst=_heads_ap(self.out, h0 * self.D, self.D, Hc, self.L, c0, C), src=ch["ob"][0:self.D])


# --------------------------------------------------------------------------- 핵심


def _chunk_common(io, k, n, cst):
    """청크 n의 공통 일: g, β 토큰 우선 [C, Hc], e^{Γ_r}, e^{Γ_C - Γ_s}, e^{Γ_C}(partition 전체), -β e^Γ, 입력 적재."""
    fp32 = nl.float32
    C, Hc, c0 = P, k["Hc"], n * P
    UINC, LSTR, ONES = _sq(cst, C_UINC), _sq(cst, C_LSTR), _sq(cst, C_ONES)
    tp = nl.ndarray((C, 2, Hc), dtype=fp32, buffer=nl.psum)
    nisa.nc_transpose(dst=tp[0:C, 0, 0:Hc], data=k["g_all"][0:Hc, c0:c0 + C])
    nisa.nc_transpose(dst=tp[0:C, 1, 0:Hc], data=k["b_all"][0:Hc, c0:c0 + C])
    gb = nl.ndarray((C, 2, Hc), dtype=fp32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=gb, src=tp, engine=nisa.engine.vector)
    g_tm, b_tm = gb[0:C, 0, 0:Hc], gb[0:C, 1, 0:Hc]
    ps = nl.ndarray((C, 3, Hc), dtype=fp32, buffer=nl.psum)
    nisa.nc_matmul(dst=ps[0:C, 0, 0:Hc], stationary=UINC, moving=g_tm)     # Γ_r
    nisa.nc_matmul(dst=ps[0:C, 1, 0:Hc], stationary=LSTR, moving=g_tm)     # Γ_C - Γ_s
    nisa.nc_matmul(dst=ps[0:C, 2, 0:Hc], stationary=ONES, moving=g_tm)     # Γ_C (partition 전체)
    ex = nl.ndarray((C, 3, Hc), dtype=fp32, buffer=nl.sbuf)
    nisa.activation(dst=ex, op=nl.exp, data=ps)
    nbe = nl.ndarray((C, Hc), dtype=fp32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=nbe, data=ex[0:C, 0, 0:Hc], op0=nl.multiply, operand0=-1.0, op1=nl.multiply,
                              operand1=b_tm)
    ch = io.load_chunk(k["kh0"], k["nk"], k["h0"], Hc, c0, C, cst)
    ch.update(g_tm=g_tm, b_tm=b_tm, e_suf=ex[0:C, 1, 0:Hc], e_tot=ex[0:C, 2, 0:Hc], nbe=nbe, n=n)
    return ch


def _state_order(k, n, grp, what):
    """추적할 때(명령을 내지 않는다) 상태 S의 읽기·쓰기 순서를 확인한다. what "read": 청크 n이 S[n % 2]를 읽기 전에
    청크 n-1이 그것을 썼어야 한다. "write": 청크 n이 S[(n+1) % 2]를 덮어쓰기 전에 청크 n-1이 그것(자기 시작 상태)을
    다 읽었어야 한다. 엇갈림(_interleave)이 프로그램 순서를 바꾸므로 여기서 막는다."""
    if what == "read":
        miss = [j for j in grp if (n, j) not in k["s_written"]]
        assert not miss, (f"GDN interleave: chunk {n} would read the state of local heads {miss} before chunk {n - 1} "
                          "wrote it (offset too small for this hg/depth)")
    else:
        miss = [j for j in grp if n - 1 >= 1 and (n - 1, j) not in k["s_read"]]
        assert not miss, (f"GDN interleave: chunk {n} would overwrite the state of local heads {miss} before chunk "
                          f"{n - 1} read it")


def _group(io, k, ch, grp, cst, last_of_chunk):
    """head 묶음 하나의 일(청크 하나). 생성기: yield마다 한 단계."""
    fp32 = nl.float32
    C, D, h0, rep, kh0, S, Hk = P, k["D"], k["h0"], k["rep"], k["kh0"], k["S"], k["Hk"]
    scale = k["scale"]
    I_, UINC, LSTR, ONES, W0 = (_sq(cst, i) for i in (C_I, C_UINC, C_LSTR, C_ONES, C_W0))
    n = ch["n"]
    cur, nxt = n % 2, (n + 1) % 2
    first, final = n == 0, n + 1 == k["NCH"]
    kq, va, g_tm, b_tm = ch["kq"], ch["v"], ch["g_tm"], ch["b_tm"]
    ng = len(grp)
    khs = sorted(set((h0 + j) // rep for j in grp))
    kt = {kh: kq[0:P, kh - kh0, 0, 0:C] for kh in khs}
    qt = {kh: kq[0:P, kh - kh0, 1, 0:C] for kh in khs}
    khj = {j: (h0 + j) // rep for j in grp}

    # ---- k head마다 [KKᵀ | K Qᵀ] 한 행렬곱 -> ⊙ [r > s], scale ⊙ [s ≤ r]. K 토큰 우선. 묶음의 G
    kk_m, kq_m, k_tm = {}, {}, {}
    for kh in khs:
        ps = nl.ndarray((C, 2, C), dtype=fp32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps, stationary=kt[kh][0:D, 0:C], moving=kq[0:D, kh - kh0, 0:2, 0:C])
        kk_m[kh] = nl.ndarray((C, C), dtype=fp32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=kk_m[kh], data1=ps[0:C, 0, 0:C], data2=LSTR, op=nl.multiply)
        kq_m[kh] = nl.ndarray((C, C), dtype=fp32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=kq_m[kh], data=ps[0:C, 1, 0:C], op0=nl.multiply, operand0=float(scale),
                                  op1=nl.multiply, operand1=UINC)
    Gg = nl.ndarray((C, ng, C), dtype=fp32, buffer=nl.sbuf)                 # G[t, r] = g_t [t ≤ r]
    for i, j in enumerate(grp):
        nisa.activation(dst=Gg[0:C, i, 0:C], op=nl.copy, data=UINC, scale=g_tm[0:C, j:j + 1])
    yield
    ps_d = nl.ndarray((C, 4 * C), dtype=fp32, buffer=nl.psum)                # [s, r] Σ_{s<t≤r} g_t
    nisa.nc_matmul(dst=ps_d[0:C, 0:ng * C], stationary=LSTR, moving=Gg.reshape((C, ng * C)))
    ps_e = nl.ndarray((P, 4 * C), dtype=fp32, buffer=nl.psum)                # [*, r] Γ_r
    nisa.nc_matmul(dst=ps_e[0:P, 0:ng * C], stationary=ONES, moving=Gg.reshape((C, ng * C)))
    for kh in khs:
        ps3 = nl.ndarray((C, P), dtype=fp32, buffer=nl.psum)
        nisa.nc_transpose(dst=ps3[0:C, 0:D], data=kt[kh][0:D, 0:C])
        k_tm[kh] = nl.ndarray((C, P), dtype=fp32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=k_tm[kh][0:C, 0:D], src=ps3[0:C, 0:D], engine=nisa.engine.scalar)
    Dt = nl.ndarray((C, ng, C), dtype=fp32, buffer=nl.sbuf)
    nisa.activation(dst=Dt.reshape((C, ng * C)), op=nl.exp, data=ps_d[0:C, 0:ng * C])
    Ebc = nl.ndarray((P, ng, C), dtype=fp32, buffer=nl.sbuf)
    nisa.activation(dst=Ebc.reshape((P, ng * C)), op=nl.exp, data=ps_e[0:P, 0:ng * C])
    yield
    ps_dt = {}
    for i, j in enumerate(grp):
        ps_dt[j] = nl.ndarray((C, C), dtype=fp32, buffer=nl.psum)          # D[r, s] (하삼각 배치)
        nisa.nc_transpose(dst=ps_dt[j], data=Dt[0:C, i, 0:C])
    A = {}
    for j in grp:
        A[j] = nl.ndarray((C, C), dtype=fp32, buffer=nl.sbuf)              # A[r, s] = β_r D[r, s] KK[r, s] (s < r)
        nisa.scalar_tensor_tensor(dst=A[j], data=ps_dt[j], op0=nl.multiply, operand0=b_tm[0:C, j:j + 1],
                                  op1=nl.multiply, operand1=kk_m[khj[j]])
    Tl = {}
    for j in grp:                       # GpSimd: T_1 먼저(곧 쓰인다), Pᵀ는 뒤에(출력 단계에서 쓰인다)
        t1 = nl.ndarray((C, C), dtype=fp32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=t1, data1=A[j], data2=W0, op=nl.multiply, engine=nisa.engine.gpsimd)
        Tl[j] = nl.ndarray((C, C), dtype=fp32, buffer=nl.sbuf)             # T_1 = I - mask_0ᵀ ⊙ A
        nisa.tensor_tensor(dst=Tl[j], data1=t1, data2=I_, op=nl.add, engine=nisa.engine.gpsimd)
    Qe = {}
    for i, j in enumerate(grp):
        Qe[j] = nl.ndarray((P, C), dtype=fp32, buffer=nl.sbuf)             # scale · q e^{Γ_r} (특징 우선)
        nisa.scalar_tensor_tensor(dst=Qe[j][0:D, 0:C], data=qt[khj[j]][0:D, 0:C], op0=nl.multiply,
                                  operand0=float(scale), op1=nl.multiply, operand1=Ebc[0:D, i, 0:C])
    yield
    M = {}
    for j in grp:
        ps_m = nl.ndarray((C, C), dtype=fp32, buffer=nl.psum)
        nisa.nc_transpose(dst=ps_m, data=Tl[j])
        M[j] = nl.ndarray((C, C), dtype=fp32, buffer=nl.sbuf)              # M_1
        nisa.tensor_copy(dst=M[j], src=ps_m, engine=nisa.engine.scalar)
    Pt = {}
    for i, j in enumerate(grp):
        Pt[j] = nl.ndarray((C, C), dtype=fp32, buffer=nl.sbuf)             # Pᵀ[s, r]
        nisa.tensor_tensor(dst=Pt[j], data1=Dt[0:C, i, 0:C], data2=kq_m[khj[j]], op=nl.multiply,
                           engine=nisa.engine.gpsimd)
    yield
    for lvl in range(1, N_LEVELS):
        mask = _sq(cst, C_MASK + lvl - 1)
        ps_y = {}
        for j in grp:
            ps_y[j] = nl.ndarray((C, C), dtype=fp32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps_y[j], stationary=A[j], moving=M[j])                  # B M_ℓ
        Y = {}
        for j in grp:
            Y[j] = nl.ndarray((C, C), dtype=fp32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=Y[j], data1=ps_y[j], data2=mask, op=nl.multiply)
        yield
        ps_z = {}
        for j in grp:
            ps_z[j] = nl.ndarray((C, C), dtype=fp32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps_z[j], stationary=Tl[j], moving=Y[j])                 # M_ℓ Y
        for j in grp:
            Mn = nl.ndarray((C, C), dtype=fp32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=Mn, data1=M[j], data2=ps_z[j], op=nl.subtract)
            M[j] = Mn
        yield
        if lvl < N_LEVELS - 1:
            for j in grp:
                ps_t = nl.ndarray((C, C), dtype=fp32, buffer=nl.psum)
                nisa.nc_transpose(dst=ps_t, data=M[j])
                Tn = nl.ndarray((C, C), dtype=fp32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=Tn, src=ps_t, engine=nisa.engine.scalar)
                Tl[j] = Tn
            yield
    # M[j] = Tᵀ [s, r]
    bV, Kd = {}, {}
    vdt = io.v_dtype
    for j in grp:
        ps_v = nl.ndarray((C, P), dtype=vdt, buffer=nl.psum)
        nisa.nc_transpose(dst=ps_v[0:C, 0:D], data=va[0:D, j, 0:C])
        bV[j] = nl.ndarray((C, P), dtype=fp32, buffer=nl.sbuf)              # β V (토큰 우선)
        nisa.activation(dst=bV[j][0:C, 0:D], op=nl.copy, data=ps_v[0:C, 0:D], scale=b_tm[0:C, j:j + 1])
        Kd[j] = nl.ndarray((C, P), dtype=fp32, buffer=nl.sbuf)              # e^{Γ_C - Γ_s} K (토큰 우선)
        nisa.activation(dst=Kd[j][0:C, 0:D], op=nl.copy, data=k_tm[khj[j]][0:C, 0:D],
                        scale=ch["e_suf"][0:C, j:j + 1])
    # ---- 순차 부분(S₀ = S[cur])
    R = {}
    if first:
        for j in grp:
            R[j] = bV[j]
    else:
        _state_order(k, n, grp, "read")
        for kh in khs:                      # k head를 같이 쓰는 v head들의 K S₀를 한 행렬곱으로
            js = [j for j in grp if khj[j] == kh]
            jf, cnt = js[0], len(js)
            ps_ks = nl.ndarray((C, 4, P), dtype=fp32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps_ks[0:C, 0:cnt, 0:D], stationary=kt[kh][0:D, 0:C],
                           moving=S[0:D, cur, jf:jf + cnt, 0:D])                               # K S₀ [r, dv]
            for i, j in enumerate(js):
                R[j] = nl.ndarray((C, P), dtype=fp32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=R[j][0:C, 0:D], data=ps_ks[0:C, i, 0:D], op0=nl.multiply,
                                          operand0=ch["nbe"][0:C, j:j + 1], op1=nl.add, operand1=bV[j][0:C, 0:D])
    yield
    U = {}
    for j in grp:
        ps_u = nl.ndarray((C, P), dtype=fp32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps_u[0:C, 0:D], stationary=M[j], moving=R[j][0:C, 0:D])          # Ũ = T R
        U[j] = nl.ndarray((C, P), dtype=fp32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=U[j][0:C, 0:D], src=ps_u[0:C, 0:D], engine=nisa.engine.scalar)
    yield
    ps_o = {}
    for j in grp:
        ps_o[j] = nl.ndarray((P, 4 * C), dtype=fp32, buffer=nl.psum)        # 누산 그룹은 bank 하나를 혼자 쓴다
        if first:
            nisa.nc_matmul(dst=ps_o[j][0:D, 0:C], stationary=U[j][0:C, 0:D], moving=Pt[j])
        else:
            nisa.nc_matmul(dst=ps_o[j][0:D, 0:C], stationary=S[0:D, cur, j, 0:D], moving=Qe[j][0:D, 0:C])
            # 누산 플래그는 커널 전체에서 모두 두거나 모두 비워야 한다(NCC_ILMM003). 비워 두면 같은 PSUM의
            # 두 번째 쓰기가 누산이다.
            nisa.nc_matmul(dst=ps_o[j][0:D, 0:C], stationary=U[j][0:C, 0:D], moving=Pt[j])
    if not first:
        k["s_read"].update((n, j) for j in grp)
    if not final:
        _state_order(k, n, grp, "write")
        k["s_written"].update((n + 1, j) for j in grp)
        for j in grp:
            ps_s = nl.ndarray((P, P), dtype=fp32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps_s[0:D, 0:D], stationary=Kd[j][0:C, 0:D], moving=U[j][0:C, 0:D])
            if first:
                nisa.tensor_copy(dst=S[0:D, nxt, j, 0:D], src=ps_s[0:D, 0:D], engine=nisa.engine.vector)
            else:
                nisa.scalar_tensor_tensor(dst=S[0:D, nxt, j, 0:D], data=S[0:D, cur, j, 0:D], op0=nl.multiply,
                                          operand0=ch["e_tot"][0:D, j:j + 1], op1=nl.add, operand1=ps_s[0:D, 0:D])
    io.emit(ch, grp, C, ps_o, cst)
    if last_of_chunk:
        io.end_chunk(ch, h0, k["Hc"], n * C, C)


def _gdn_core(io, consts, Hk, Hv, D, L, scale, hg, depth):
    fp32 = nl.float32
    rep = Hv // Hk
    n_prog = nl.num_programs()
    pid = nl.program_id(0)
    assert Hv % n_prog == 0
    Hc = Hv // n_prog                     # 이 코어의 v head 수
    h0 = pid * Hc
    kh0 = h0 // rep                       # 이 코어의 첫 k head
    nk = (h0 + Hc - 1) // rep - kh0 + 1   # 이 코어의 k head 수
    NCH = L // P
    assert 1 <= hg <= 4, "a head group must fit one PSUM bank (hg <= 4)"

    cst = nl.ndarray((P, N_CONST_COLS), dtype=fp32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cst, src=consts)
    io.kh0, io.nk = kh0, nk
    g_all, b_all = io.gb_rows(h0, Hc, L, cst)       # [Hc, L] fp32, 이 코어의 head 행
    # 상태 S_h [D(dk), D(dv)], 청크마다 번갈아 쓴다(첫 청크는 S₀ = 0이라 읽지 않는다)
    S = nl.ndarray((P, 2, Hc, P), dtype=fp32, buffer=nl.sbuf)
    k = dict(D=D, Hc=Hc, h0=h0, kh0=kh0, nk=nk, rep=rep, Hk=Hk, S=S, scale=scale, NCH=NCH, g_all=g_all,
             b_all=b_all, s_written=set(), s_read=set())
    groups = _groups(Hc, hg)

    def work():
        for n in range(NCH):
            ch = {}
            for gi, grp in enumerate(groups):
                def gen(n=n, gi=gi, grp=grp, ch=ch):
                    if gi == 0:                # 청크 공통 일은 그 청크의 첫 묶음이 맨 앞에서 한다
                        ch.update(_chunk_common(io, k, n, cst))
                    yield from _group(io, k, ch, grp, cst, gi == len(groups) - 1)
                yield gen()

    n_steps = 4 + 2 * (N_LEVELS - 1) + (N_LEVELS - 2) + 2      # _group의 yield 수
    # 같은 묶음의 이웃한 청크는 2단계 이상 떨어져야 한다(모듈 문서). 묶음이 G개면 간격은 G·offset이다.
    min_offset = -(-2 // len(groups))
    _interleave(work(), depth, max(min_offset, n_steps // depth))
# --------------------------------------------------------------------------- 커널


@nki.jit
def gdn_chunk_fm(q_T, k_T, v_T, g, beta, consts, n_k_heads, scale=1.0, hg=2, depth=6):
    """o_T = GDN(q, k, v, g, β). 모양과 뜻은 모듈 문서. 반환 [Hv·D, L] fp32. n_k_heads: q·k head 수(Hk).
    hg: 단계마다 함께 내는 v head 수(≤ 4), depth: 엇갈려 내는 묶음 수."""
    HkD, L = q_T.shape
    HvD = v_T.shape[0]
    Hv = g.shape[0]
    Hk = int(n_k_heads)
    assert Hk >= 1 and HkD % Hk == 0 and HvD % Hv == 0, "q/k rows must be n_k_heads·d_k, v rows Hv·d_v"
    D = HvD // Hv
    assert HkD // Hk == D, f"d_k ({HkD // Hk}) != d_v ({D}) is not supported"
    assert D <= P and tuple(k_T.shape) == tuple(q_T.shape)
    assert L % P == 0, "L must be a multiple of the chunk length (128)"
    assert Hv % Hk == 0 and tuple(beta.shape) == tuple(g.shape)
    assert tuple(consts.shape) == (P, N_CONST_COLS), "consts must come from gdn_consts()"
    out = nl.ndarray((HvD, L), dtype=nl.float32, buffer=nl.shared_hbm)
    _gdn_core(_PlainIO(q_T, k_T, v_T, g, beta, out, D, L), consts, Hk, Hv, D, L, scale, hg, depth)
    return out


@nki.jit
def gdn_fused_fm(conv, z, a, b, valid, a_log, dt_bias, norm_w, consts, n_k_heads, conv_w=None, scale=1.0, l2_eps=1e-6,
                 eps=1e-6, hg=2, depth=6, rstd_mode="lnexp"):
    """y = gated RMSNorm(GDN(...)) × silu(z). 모양과 뜻은 모듈 문서. 반환 [Hv·D, L] bf16. n_k_heads: q·k head 수(Hk)."""
    HvD, L = z.shape
    Hv = a.shape[0]
    Hk = int(n_k_heads)
    assert Hk >= 1 and HvD % Hv == 0, "z rows must be Hv·d_v"
    D = HvD // Hv
    qk_rows = conv.shape[0] - HvD
    assert qk_rows > 0 and qk_rows % (2 * Hk) == 0, "conv rows must be 2·n_k_heads·d_k + Hv·d_v"
    assert qk_rows // (2 * Hk) == D, f"d_k ({qk_rows // (2 * Hk)}) != d_v ({D}) is not supported"
    assert D <= P and tuple(b.shape) == tuple(a.shape)
    assert L % P == 0, "L must be a multiple of the chunk length (128)"
    assert Hv % Hk == 0 and tuple(valid.shape) == (1, L) and norm_w.shape[0] == D
    assert tuple(consts.shape) == (P, N_CONST_COLS), "consts must come from gdn_consts()"
    out = nl.ndarray((HvD, L), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    if conv_w is not None:
        assert conv_w.shape[0] == conv.shape[0] and 2 <= conv_w.shape[1] <= P, "conv_w must be [channels, K]"
    io = _FusedIO(conv, z, a, b, valid, a_log, dt_bias, norm_w, out, Hk, D, L, float(l2_eps), float(eps), rstd_mode,
                  conv_w)
    _gdn_core(io, consts, Hk, Hv, D, L, scale, hg, depth)
    return out


# --------------------------------------------------------------------------- NumPy 기준


def gdn_recurrent_np(q_T, k_T, v_T, g, beta, scale=1.0):
    """토큰별 점화식(fp64). 커널과 같은 특징 우선 입력. 반환 o_T [Hv·D, L] fp64."""
    Hv, L = g.shape
    D = v_T.shape[0] // Hv
    Hk = q_T.shape[0] // D
    rep = Hv // Hk
    q = q_T.astype(np.float64).reshape(Hk, D, L) * scale
    k = k_T.astype(np.float64).reshape(Hk, D, L)
    v = v_T.astype(np.float64).reshape(Hv, D, L)
    a = np.exp(g.astype(np.float64))
    b = beta.astype(np.float64)
    kh = np.arange(Hv) // rep
    s = np.zeros((Hv, D, D))
    out = np.empty((Hv, D, L))
    for t in range(L):
        s *= a[:, t, None, None]
        kt = k[kh, :, t]                                     # [Hv, D]
        u = b[:, t, None] * (v[:, :, t] - np.einsum("hk,hkv->hv", kt, s))
        s += kt[:, :, None] * u[:, None, :]
        out[:, :, t] = np.einsum("hk,hkv->hv", q[kh, :, t], s)
    return out.reshape(Hv * D, L)


def gdn_fused_ref(conv, z, a, b, valid, a_log, dt_bias, norm_w, conv_w=None, scale=1.0, l2_eps=1e-6, eps=1e-6,
                  core_out=False):
    """gdn_fused_fm의 기준(NumPy). 앞 단계(conv_w가 있으면 conv + SiLU 포함)와 핵심은 fp64, 뒤 단계는 기준 구현
    (glue_gdn_post)의 bf16 반올림 자리를 따른다. 입력은 커널과 같은 배열(bf16은 ml_dtypes.bfloat16 또는 그 값의 float).
    반환 y [Hv·D, L] float32(bf16 값). core_out이면 (q_T, k_T, v_T, g, β, o_T)도 돌려준다."""
    import ml_dtypes
    bf = ml_dtypes.bfloat16
    f64 = lambda x: np.asarray(x, dtype=np.float32).astype(np.float64)  # noqa: E731
    HvD, L = z.shape
    Hv = a.shape[0]
    D = HvD // Hv
    Hk = (conv.shape[0] - HvD) // (2 * D)
    if conv_w is not None:                  # causal conv + SiLU(fp64, 커널처럼 중간 반올림 없음)
        u = f64(conv)
        w = f64(conv_w)
        K = w.shape[1]
        acc = np.zeros_like(u)
        for j in range(K):
            sh = K - 1 - j
            acc[:, sh:] += u[:, :L - sh] * w[:, j:j + 1]
        c = acc / (1 + np.exp(-acc))
    else:
        c = f64(conv)
    q = c[:Hk * D].reshape(Hk, D, L)
    k = c[Hk * D:2 * Hk * D].reshape(Hk, D, L)
    q = (q / np.sqrt((q * q).sum(1, keepdims=True) + l2_eps)).reshape(Hk * D, L)
    k = (k / np.sqrt((k * k).sum(1, keepdims=True) + l2_eps)).reshape(Hk * D, L)
    v = c[2 * Hk * D:]
    va = f64(valid).reshape(1, L)
    x = f64(a) + f64(dt_bias).reshape(Hv, 1)
    sp = np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))
    g = -np.exp(f64(a_log).reshape(Hv, 1)) * sp * va
    beta = 1 / (1 + np.exp(-f64(b))) * va
    o = gdn_recurrent_np(q, k, v, g, beta, scale=scale)
    o3 = o.reshape(Hv, D, L)
    y1 = (o3 / np.sqrt((o3 * o3).mean(1, keepdims=True) + eps)).astype(np.float32).astype(bf)
    w = np.asarray(norm_w, np.float32).reshape(1, D, 1)
    y2 = (w * y1.astype(np.float32)).astype(bf)
    zf = f64(z).reshape(Hv, D, L)
    silu = (zf / (1 + np.exp(-zf))).astype(np.float32)
    y = (y2.astype(np.float32) * silu).astype(bf).astype(np.float32).reshape(HvD, L)
    if core_out:
        return y, (q, k, v, g, beta, o)
    return y


def gdn_chunk_emul(q_T, k_T, v_T, g, beta, scale=1.0, dtype=np.float32):
    """커널과 같은 계산 순서를 NumPy로(검증용). 반환 o_T [Hv·D, L]."""
    f = lambda x: np.asarray(x, dtype=dtype)  # noqa: E731
    Hv, L = g.shape
    D = v_T.shape[0] // Hv
    Hk = q_T.shape[0] // D
    rep = Hv // Hk
    C = P
    cst = gdn_consts().astype(dtype)
    I_, UINC, LSTR, ONES, W0 = (cst[:, i * P:(i + 1) * P] for i in (C_I, C_UINC, C_LSTR, C_ONES, C_W0))
    out = np.zeros((Hv * D, L), dtype=dtype)
    S = np.zeros((Hv, D, D), dtype=dtype)
    for c0 in range(0, L, C):
        gc, bc = f(g[:, c0:c0 + C]), f(beta[:, c0:c0 + C])
        e_suf = np.exp(LSTR.T @ gc.T)                                     # [C, Hv]
        e_tot = np.exp(gc.sum(1))
        for h in range(Hv):
            kh = h // rep
            qt = f(q_T[kh * D:(kh + 1) * D, c0:c0 + C])
            kt = f(k_T[kh * D:(kh + 1) * D, c0:c0 + C])
            vt = f(v_T[h * D:(h + 1) * D, c0:c0 + C])
            kk_m = (kt.T @ kt) * LSTR
            kq_m = (kt.T @ qt) * scale * UINC
            G = UINC * gc[h][:, None]
            Dt = np.exp(LSTR.T @ G)
            Ebc = np.exp(ONES.T @ G)
            Pt = Dt * kq_m
            Qe = qt * scale * Ebc[:D]
            A = Dt.T * bc[h][:, None] * kk_m
            Tl = A * W0 + I_
            M = Tl.T.copy()
            for lvl in range(1, N_LEVELS):
                Y = (A.T @ M) * cst[:, (C_MASK + lvl - 1) * P:(C_MASK + lvl) * P]
                M = M - Tl.T @ Y
                Tl = M.T.copy()
            bV = vt.T * bc[h][:, None]
            Kd = kt.T * e_suf[:, h][:, None]
            gam = np.cumsum(gc[h])
            R = bV - (bc[h] * np.exp(gam))[:, None] * (kt.T @ S[h])
            Uu = M.T @ R
            out[h * D:(h + 1) * D, c0:c0 + C] = S[h].T @ Qe + Uu.T @ Pt
            S[h] = S[h] * e_tot[h] + Kd.T @ Uu
    return out
