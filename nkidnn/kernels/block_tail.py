"""DiT 블록의 뒷부분 네 단계를 토큰 블록 단위의 커널 하나로 융합한다(특징 우선 배치).

    B  x1 = x  + sa_gate * W_o^sa o_sa                                셀프 어텐션 출력 projection
    C  x2 = x1 + ca_gate * W_o^ca softmax(q_c K^T) V,  q_c = RMS(W_q^ca LN_c(x1))   크로스 어텐션 절반
    F  x3 = x2 + ff_gate * W2 act(W1 LN_f(x2))                        FFN 절반
    N  q, k, v = 다음 블록 셀프 어텐션 앞단(LN_n(x3), q/k RMSNorm, RoPE)  (last=False일 때)

attn_back_fm -> cross_half_fm -> ffn_half_fm -> attn_front_fm(다음 블록) 네 커널과 같은 계산이고 입출력 배치도
같다: x_T, x3 [D, T](T = B*L), o_sa = attention_fm 출력 [B*F, L](샘플 우선), q, k [B*F, L], v [L, B*F].

Tensor Engine 프로그램(코어마다, 512토큰 블록 i = 0..n-1)
    프롤로그  B(0), B(1)              LN_c(0)은 B(1) 슬롯에 숨긴다(행렬곱 통계, 아직 안 쓰는 점수 bank)
    주기 p    A(p)   라운드 t마다 Cq(p) 타일 t 하나와 크로스 어텐션 타일 t-attn_lag(head 묶음)를 섞는다.
                     꼬리 라운드(t >= Ft)의 채움은 B(p+2)의 앞 타일들이다.
              Co(p)
              B(p+2) 나머지 타일(b_pull: 주기 0은 B(3)까지 여기서 하고 주기 1에는 B가 없다. 주기 0에는 N이 없어
                     LN_f(0)의 창이 짧기 때문이다)
              N(p-1) q/k 짝 사이에 v 묶음
              F1(p)  은닉 h를 채운다(활성 함수로 비운다)
              F2(p)
    끝        LN_n(n-1), N(n-1)        F2(n-1)의 비우기가 x3 타일을 LN 입력 버퍼에 바로 쓰고 LN_n(n-1)의 합과
                                       제곱합을 타일마다 쌓는다(ln_tail_fuse). 끝에는 통계 행렬곱과 정규화만 남는다.
    LN 창: LN_n(p-1)은 A(p)+Co(p), LN_f(p)는 B(p+2) 나머지+N(p-1), LN_c(p+1)는 F2(p) 슬롯에 펼친다. 세 LN이
    차례로 돌아서 LN 입력 버퍼와 통계 임시값을 같이 쓴다. 잔차 x1, x2는 HBM 임시 버퍼로 주고받는다(코어마다 자기
    토큰만 쓰고 읽으므로 코어 장벽이 필요 없다). B를 두 주기 앞서 하는 이유는 프롤로그의 LN_c(0)을 B(1) 뒤에
    숨기기 위해서다.
    LN 통계(ln_onepass): 합과 제곱합(평균을 빼지 않은 x의 fp32 제곱)을 한 번에 모아 var = E[x^2] - mean^2로
    구한다. 두 합 모두 fp32 행렬곱(1 행렬)으로 partition을 더해 fp32 정밀도를 지킨다. 평균 뺀 값을 다시 만드는
    VectorE 일(LN마다 16번)이 없어진다. 정규화는 VectorE 두 일(x - mean, * rstd) 뒤 한 단계 늦게 ScalarE 변조를
    낸다(ScalarE 큐가 VectorE를 기다리며 exp 등을 막지 않게).

엔진 균형(칩 프로파일에서 확인): TE 다음으로 붐비는 것은 VectorE(LN 세 개, RoPE, 비우기)와 ScalarE(exp, 제곱, GELU,
q/k 사본)다. 엔진 큐는 순서대로 돌므로 TE가 기다리는 일(비우기, q 쓰기, 통계 hi/lo)이 늦지 않게 단계 위치를 정한다.
DMA: 가중치는 software DGE(GpSimd), residual 재적재·q/k/v 저장·K는 Sync 하드웨어 DGE, V·o_sa·LN 입력은 ScalarE
하드웨어 DGE. 하드웨어 DGE는 dma_copy 하나마다 1.5~2 us의 고정 시간이 큐에서 줄을 서므로 작은 DMA를 늘어놓지 않는다
(변조 벡터 9개는 [B*D/128, 128] 행으로 싣고 TE 전치로 partition 배치를 만든다: 4 B 원소를 흩어 읽으면 큐가 수십 us
막혔다).

SBUF(partition당, Anima D=F=2048, H=8192, dh=128, N=512, 블록 512. block_tail_sbuf_bytes)
    FFN 은닉 h는 [128, F/128 타일, 512] 덩어리 넷(64 KiB)이다. F1~F2 밖에서는 이 덩어리들이 비므로
        덩어리 0 = 크로스 q, 1 = 크로스 o(프롤로그에서는 B(0)의 입력), 2 = B의 입력 o_sa, 3 = LN_n 출력(N의 입력)
        N 동안 덩어리 0, 1 = v 가중치 두 칸
    으로 쓴다. 나머지: LN_c/LN_f 출력 16, LN 입력 16, 가중치 링 16, 크로스 K/V 링 13, 임시값.
    크로스 K/V는 head마다 작은 링에 흘려 싣는다(통째로 두면 샘플당 34 KiB라 들어가지 않는다).

PSUM(8 bank): 0-2 projection 링(N 동안은 4, 5까지 다섯), 3 통계(LN 합, head별 제곱합: 쓰기와 그 읽기를 한 단계에
묶는다), 4-5 크로스 점수(unit마다 bank 하나), 6-7 O_aug. 프롤로그와 끝의 드러난 LN은 bank 4에 통계를 쌓는다.

측정(2026-12-07, Trn2, 논리 코어 0, nrtpy device 모드 50회, 90 s 쉰 뒤, scripts/remote/block_tail_final.sh)
    T=4096 B=1: 최소 3.448 ms / 평균 3.465 ms(피크의 91.9%, 이상값 3.169 ms). MFU 93.0%, TE 활성 98.7%, VectorE 47.3%,
        ScalarE 48.5%, GpSimd 37.4%, 스로틀 평균 한도 0.976. 네 커널 경로 0.277+0.642+1.818+0.781 = 3.518 ms.
    T=8192 B=2: 6.846 / 6.870 ms(92.6%). 네 커널 경로 0.467+1.229+3.590+1.503 = 6.789 ms(이 크기에서는 더 빠르다).
    마지막 블록 판 T=4096 B=1: 2.791 / 2.802 ms(90.0%). T=3952 B=1: 3.348 / 3.373 ms(91.3%).
    이후 기본값을 ln0_pe=False(LN_c(0)도 fold)로 바꿨다: 같은 방식 T=4096 B=1 최소 3.434 ms(92.3%).
    남은 차이(T=4096, 프로파일): 시작부 33 us, 정상 구간 TE 정지 약 100 us(N 창의 VectorE/ScalarE 혼잡이 약 60),
    통계 행렬곱(head별 제곱합 192개, LN fp32 합) 약 88 us, 행렬곱 발행 간격 216/213.3 ns 39 us, 끝 10 us.

프로그램 순서가 곧 의미다(nl.no_reorder). 미뤄 둔 읽기(PSUM 비우기, q 쓰기, 어텐션 정규화, residual 슬롯 읽기)는
그 버퍼를 다음 사용자에게 넘기기 직전에 _Prog.force로 먼저 낸다.
"""

import math

import nki
import nki.isa as nisa
import nki.language as nl

from nkidnn.kernels.attn_proj import (F_MOV, P, W_CHUNK_TILES, _cdiv, _dma_kw, _qk_pair, _segments,
                                      attn_v_group)
from nkidnn.kernels.cross_half import QU, _cross_blocks, _Prog, _rstd, _score_shape
from nkidnn.kernels.ffn import ACTIVATIONS

SBUF_BYTES_TRN2 = 212984


# ---------------------------------------------------------------------------
# 호스트 쪽 도우미
# ---------------------------------------------------------------------------

def _chunk_tiles(Ft, Ht):
    return [min(Ft, Ht - c * Ft) for c in range(_cdiv(Ht, Ft))]


def block_tail_sbuf_bytes(D, F, Hf, head_dim, n_ctx, tb, w_ring=4, last=False, out_bytes=2, n_kv=3):
    """partition당 SBUF 추정(바이트). tb = 토큰 블록(16 배수로 올림)."""
    Dt, Ft, Ht = D // P, F // P, Hf // P
    hpt = P // head_dim
    nkt = _cdiv(n_ctx, P)
    vrow = _cdiv(head_dim + 1, 16) * 16
    vg = attn_v_group(F)
    cw = max(tb, 0 if last else vg)
    ct = _chunk_tiles(Ft, Ht)
    alias = len(ct) >= 4 and ct[3] >= Dt
    total = sum(ct) * cw * 2
    if not alias:
        total += (3 * Ft + Dt) * tb * 2                    # q, o, o_sa, LN_n 출력
    if not last and not (alias and Dt * vg <= Ft * cw):
        total += 2 * Dt * vg * 2                           # v 가중치 두 칸
    total += 2 * Dt * tb * 2                               # LN_c/LN_f 출력, LN 입력
    total += w_ring * W_CHUNK_TILES * P * 2                # 가중치 링
    total += n_kv * hpt * 2 * (n_ctx * 2 + nkt * vrow * 2)  # 크로스 K/V 링
    total += 5 * 4 * tb + 4 * 2 * tb + 4 * 4 * tb          # LN 통계·임시값
    total += 4 * 4 * QU * 2 + 4 * head_dim * 2 + 2 * QU * 2 + 64   # P^T, 정규화한 o, 전치 정렬용
    total += 2 * (2 * tb + 4 * tb + 4 * tb)                # 크로스 RMS
    total += 3 * (2 + out_bytes) * tb                      # residual 재적재, 출력 스테이징
    if not last:
        total += 26 * 1024 + 2 * 4 * tb + 3 * 2 * vg       # q/k 짝 마무리 임시값, cos/sin, v 비우기
    total += 4 * P * 2 + P * 4 + 9 * 2 * (D // P) * 4 + 3 * P * 4 + 64  # 상수, 변조 벡터(+ 전치 전 행)
    return total


# ---------------------------------------------------------------------------
# 조각
# ---------------------------------------------------------------------------

# 단계별 행렬곱 호출 자리(프로파일의 소스 위치로 TE 시간을 단계에 나눠 보려고 줄을 따로 둔다)
def _mm_b(**kw):
    nisa.nc_matmul(**kw)


def _mm_cq(**kw):
    nisa.nc_matmul(**kw)


def _mm_co(**kw):
    nisa.nc_matmul(**kw)


def _mm_f1(**kw):
    nisa.nc_matmul(**kw)


def _mm_f2(**kw):
    nisa.nc_matmul(**kw)


def _mm_nqk(**kw):
    nisa.nc_matmul(**kw)


def _mm_nv(**kw):
    nisa.nc_matmul(**kw)


def _nop():
    pass


class _VecView:
    """vall[:, i, b, k] 보기: V(nm)[0:P, b, k0:k1] 꼴로 쓴다."""

    def __init__(self, t, i):
        self.t, self.i = t, i

    def __getitem__(self, idx):
        ps, b, ks = idx
        return self.t[ps, self.i, b, ks]


def _kmatch(k, key):
    if k is None:
        return False
    if isinstance(k, list):
        return key in k
    return k == key


class _Prog2(_Prog):
    """_Prog에 키 여러 개(list)를 단 미룬 일을 더한다(PSUM bank와 residual 슬롯을 같이 읽는 비우기)."""

    def force(self, key):
        hit = [x for x in self.pending if _kmatch(x[2], key)]
        if hit:
            self.pending = [x for x in self.pending if not _kmatch(x[2], key)]
            for _, fn, _ in sorted(hit, key=lambda x: x[0]):
                self.now(fn)


class _Ring:
    """가중치 링. 항목은 프로그램을 짜는 동안 TE 순서대로 item()으로 등록하고, 처음 미리 싣기는 start()로 프로그램
    맨 앞에서 낸다(그때는 항목 목록이 다 차 있다). w 배치 [n_out, 128, n_k, 128]. 덩어리(<= 16 수축 타일) 하나를
    쓰기 시작할 때 링의 다음 덩어리를 싣는다(등록 순서 = 소비 순서여야 한다)."""

    def __init__(self, ring, dma=None):
        self.ring, self.nr, self.kc = ring, ring.shape[1], ring.shape[2]
        self.dma = _dma_kw(dma)
        self.loads = []
        self.issued = 0

    def start(self):
        for _ in range(min(self.nr - 1, len(self.loads))):
            self._issue()

    def _issue(self):
        i = self.issued
        w, o, k0, ksz = self.loads[i]
        nisa.dma_copy(dst=self.ring[0:P, i % self.nr, 0:ksz, 0:P], src=w[o, 0:P, k0:k0 + ksz, 0:P], **self.dma)
        self.issued += 1

    def item(self, w, o, n_k, mov, n_tok, acc, mm=nisa.nc_matmul):
        """acc[0:P, 0:n_tok] = sum_k w[o, :, k, :]^T mov(k, n_tok). 행렬곱 하나당 함수 하나."""
        ids = []
        for c in range(_cdiv(n_k, self.kc)):
            ids.append(len(self.loads))
            self.loads.append((w, o, c * self.kc, min(self.kc, n_k - c * self.kc)))
        fns = []
        for li in ids:
            _, _, k0, ksz = self.loads[li]
            for kk in range(ksz):
                def fn(li=li, kk=kk, k=k0 + kk):
                    if kk == 0 and self.issued < len(self.loads):
                        self._issue()
                    mm(dst=acc[0:P, 0:n_tok], stationary=self.ring[0:P, li % self.nr, kk, 0:P],
                       moving=mov(k, n_tok), accumulate=(k > 0))
                fns.append(fn)
        return fns


class _LNX:
    """LayerNorm + 변조(cross_half._LN, ffn.py와 같은 산법). 입력은 LN마다 다른 HBM 텐서 [D, T]이고 LN 입력·통계
    버퍼는 모든 LN이 같이 쓴다(LN들은 차례로 돈다). 평균 뺀 값은 남기지 않고 제곱 단계와 정규화 단계에서 다시 구한다.
    mode "fold": VectorE가 특징 타일을 fp32로 먼저 더하고 hi+lo 두 조각만 행렬곱(통계당 2번).
    mode "pe":   합을 1 행렬 행렬곱으로, 제곱합은 fp32 행렬곱으로. own=True(그 LN 혼자 쓰는 bank)면 타일마다
                 단계를 나눈다(드러난 LN과 프롤로그용).
    """

    def __init__(self, D, L, eps, tbm, ones, ones32, rstd_mode, x_split=4, x_dma=None, gap=0, onepass=False, nlag=1, stat32=True):
        self.gap, self.onepass, self.nlag, self.stat32 = gap, onepass, nlag, stat32
        self.D, self.Dt, self.L, self.eps, self.tbm = D, D // P, L, eps, tbm
        self.ones, self.ones32, self.rstd_mode, self.split = ones, ones32, rstd_mode, x_split
        self.dma = _dma_kw(x_dma)
        fp32 = nl.float32
        self.x_sb = nl.ndarray((P, self.Dt, tbm), dtype=nl.bfloat16, buffer=nl.sbuf)
        self.negmu = nl.ndarray((P, tbm), dtype=fp32, buffer=nl.sbuf)
        self.acc = nl.ndarray((P, tbm), dtype=fp32, buffer=nl.sbuf)
        self.acc2 = nl.ndarray((P, tbm), dtype=fp32, buffer=nl.sbuf)
        self.rstd = nl.ndarray((P, tbm), dtype=fp32, buffer=nl.sbuf)
        self.var = nl.ndarray((P, tbm), dtype=fp32, buffer=nl.sbuf)
        self.hl = nl.ndarray((P, 4, tbm), dtype=nl.bfloat16, buffer=nl.sbuf)

    def _hi_lo(self, src, i0, tb):
        hi, lo = self.hl[0:P, i0, 0:tb], self.hl[0:P, i0 + 1, 0:tb]
        nisa.tensor_copy(dst=hi, src=src[0:P, 0:tb], engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=lo, data1=src[0:P, 0:tb], data2=hi, op=nl.subtract, engine=nisa.engine.vector)
        return [hi, lo]

    def _d(self, k, tb):
        d = nl.ndarray((P, self.tbm), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=d[0:P, 0:tb], data1=self.x_sb[0:P, k, 0:tb], data2=self.negmu[0:P, 0:tb], op=nl.add,
                           engine=nisa.engine.vector)
        return d[0:P, 0:tb]

    def steps(self, src, hn, s1p_sb, shift_sb, t0, tb, ps, mode="fold", own=False):
        """src: HBM [D, T]. hn: 출력 SBUF [P, >=Dt, >=tb]. ps: PSUM [P, tb] 보기. 반환: (적재 조각들, 단계들)."""
        Dt, fp32 = self.Dt, nl.float32
        if Dt < 2:
            mode = "pe"
        T = src.shape[1]
        ns = max(1, min(self.split, Dt))
        parts = []
        for g in range(ns):
            def part(g=g):
                k0, k1 = (Dt * g) // ns, (Dt * (g + 1)) // ns
                nisa.dma_copy(dst=self.x_sb[0:P, k0:k1, 0:tb],
                              src=src.ap(pattern=[[T, P], [P * T, k1 - k0], [1, tb]], offset=k0 * P * T + t0),
                              **self.dma)
            parts.append(part)
        steps = []

        def col_sum(parts_, ones, onezero=False):
            for k, pt in enumerate(parts_):
                nisa.nc_matmul(dst=ps, stationary=ones[0:P, 0:P], moving=pt, accumulate=(k > 0),
                               is_stationary_onezero=onezero)

        def mu():
            nisa.tensor_scalar(dst=self.negmu[0:P, 0:tb], data=ps, op0=nl.multiply, operand0=-1.0 / self.D,
                               engine=nisa.engine.vector)

        def rstd():
            if self.onepass:
                # 한 번에 모은 통계: var = E[x^2] - mean^2 (fp32. 잔차의 평균이 표준편차보다 훨씬 크지 않으면 정밀도 충분)
                var = self.var[0:P, 0:tb]
                nisa.tensor_tensor(dst=var, data1=self.negmu[0:P, 0:tb], data2=self.negmu[0:P, 0:tb], op=nl.multiply,
                                   engine=nisa.engine.vector)
                nisa.scalar_tensor_tensor(dst=var, data=ps, op0=nl.multiply, operand0=1.0 / self.D, op1=nl.subtract,
                                          operand1=var)
                nisa.tensor_scalar(dst=var, data=var, op0=nl.maximum, operand0=0.0, engine=nisa.engine.vector)
                _rstd(self.rstd[0:P, 0:tb], var, 1.0, self.eps, self.rstd_mode, self.acc[0:P, 0:tb])
                return
            _rstd(self.rstd[0:P, 0:tb], ps, 1.0 / self.D, self.eps, self.rstd_mode, self.var[0:P, 0:tb])

        def xsq(k):
            """한 번에 모으는 판의 제곱 입력: 평균을 빼지 않은 x (bf16 -> fp32 제곱은 정확하다)."""
            return self.x_sb[0:P, k, 0:tb]

        if mode == "pe":
            def s1():
                col_sum([self.x_sb[0:P, k, 0:tb] for k in range(Dt)], self.ones)
                mu()
            steps.append(s1)
            sqp = {}

            def dsq_v(k):
                d = xsq(k) if self.onepass else self._d(k, tb)
                sq = nl.ndarray((P, self.tbm), dtype=fp32, buffer=nl.sbuf)
                nisa.activation(dst=sq[0:P, 0:tb], op=nl.square, data=d)
                sqp[k] = sq

            def dsq_t(k):
                nisa.nc_matmul(dst=ps, stationary=self.ones32[0:P, 0:P], moving=sqp.pop(k)[0:P, 0:tb],
                               accumulate=(k > 0), is_stationary_onezero=True)
            if own:
                for k in range(Dt):
                    steps.append(lambda k=k: dsq_v(k))
                    if k >= 1:
                        steps.append(lambda k=k: dsq_t(k - 1))
                steps.append(lambda: dsq_t(Dt - 1))
                steps.append(rstd)
            else:
                def stats2():
                    for k in range(Dt):
                        dsq_v(k)
                        dsq_t(k)
                    rstd()
                steps.append(stats2)
        else:
            def presum(k):
                a, b_ = (self.x_sb[0:P, 0, 0:tb], self.x_sb[0:P, 1, 0:tb]) if k == 1 else \
                    (self.acc[0:P, 0:tb], self.x_sb[0:P, k, 0:tb])
                nisa.tensor_tensor(dst=self.acc[0:P, 0:tb], data1=a, data2=b_, op=nl.add, engine=nisa.engine.vector)
            if not self.onepass:
                steps += [lambda k=k: presum(k) for k in range(1, Dt)]
            hl1 = {}

            def s1_prep():
                if not self.stat32:
                    hl1["v"] = self._hi_lo(self.acc, 0, tb)

            def s1():
                if self.stat32:
                    # fp32 합을 fp32 행렬곱 하나로(hi/lo 두 bf16 행렬곱과 TE 시간이 같고 VectorE 일이 없다, 정밀도 fp32)
                    col_sum([self.acc[0:P, 0:tb]], self.ones32, True)
                else:
                    col_sum(hl1.pop("v"), self.ones)
                mu()
            if not self.onepass:
                steps += [s1_prep] + [_nop] * self.gap + [s1]
            sqs = {}

            def add(k):
                nisa.tensor_tensor(dst=self.acc2[0:P, 0:tb], data1=self.acc2[0:P, 0:tb],
                                   data2=sqs.pop(k)[0:P, 0:tb], op=nl.add, engine=nisa.engine.vector)

            def sq(k):
                d = xsq(k) if self.onepass else self._d(k, tb)
                if k == 0:
                    nisa.activation(dst=self.acc2[0:P, 0:tb], op=nl.square, data=d)
                else:
                    t_ = nl.ndarray((P, self.tbm), dtype=fp32, buffer=nl.sbuf)
                    nisa.activation(dst=t_[0:P, 0:tb], op=nl.square, data=d)
                    sqs[k] = t_
                if k >= 2:
                    add(k - 1)                    # 한 단계 늦게 더한다(VectorE가 ScalarE 제곱을 기다리지 않게)
                if k == Dt - 1:
                    add(k)
            if self.onepass:
                for k in range(Dt):
                    if k >= 1:
                        steps.append(lambda k=k: presum(k))
                    steps.append(lambda k=k: sq(k))
            else:
                steps += [lambda k=k: sq(k) for k in range(Dt)]
            hl2 = {}

            def s2_prep():
                if not self.stat32:
                    hl2["v"] = self._hi_lo(self.acc2, 2, tb)

            def s2():
                if self.stat32:
                    col_sum([self.acc2[0:P, 0:tb]], self.ones32, True)
                else:
                    col_sum(hl2.pop("v"), self.ones)
                rstd()
            if self.onepass:
                steps += [s1_prep, s2_prep] + [_nop] * self.gap + [s1, s2]
            else:
                steps += [s2_prep] + [_nop] * self.gap + [s2]
        segs = _segments(t0, tb, self.L)

        xns = {}

        def norm_v(k):
            d = self._d(k, tb)
            xn = nl.ndarray((P, self.tbm), dtype=fp32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=xn[0:P, 0:tb], data1=d, data2=self.rstd[0:P, 0:tb], op=nl.multiply,
                               engine=nisa.engine.vector)
            xns[k] = xn

        def norm_s(k):
            xn = xns.pop(k)
            for off, n, b in segs:
                nisa.activation(dst=hn[0:P, k, off:off + n], op=nl.copy, data=xn[0:P, off:off + n],
                                scale=s1p_sb[0:P, b, k:k + 1], bias=shift_sb[0:P, b, k:k + 1])
        # VectorE 두 단계 뒤에 ScalarE 단계를 둔다(ScalarE 큐가 VectorE를 기다리며 exp 등을 막지 않게)
        lag = self.nlag
        for k in range(Dt + lag):
            if k < Dt:
                steps.append(lambda k=k: norm_v(k))
            if k - lag >= 0:
                steps.append(lambda k=k - lag: norm_s(k))
        return parts, steps


class _AttnS:
    """크로스 어텐션(cross_half._Attn과 같은 계산). 프롬프트 K, [V|1]은 (샘플, head)마다 작은 링에 흘려 싣는다.

    unit = (head, 샘플, query <= 128). pair = 같은 출력 타일의 unit 둘. 단계 = (pair, key 타일 묶음 <= 4).
    load_kv(bi, bl, h)를 그 head를 쓰는 타일보다 몇 라운드 앞서 프로그램에 넣는다. 링 칸 번호는 h % hpt와 같은 값을
    갖게 고른다(head 하나가 128 partition 중 자기 구간에만 K를 두고 나머지는 0이어야 한다).
    """

    def __init__(self, k_T, v, F, dh, nkt, kr_last, scale, s_kt, q_sb, bias_sb, s_ps, oa_ps, n_slot, k_kw, v_kw,
                 b_first):
        N = k_T.shape[1]
        self.k_T, self.v, self.F, self.dh, self.N = k_T, v, F, dh, N
        self.BF = v.shape[1]
        self.nkt, self.kr_last, self.scale, self.s_kt = nkt, kr_last, float(scale), s_kt
        self.q_sb, self.bias, self.s_ps, self.oa = q_sb, bias_sb, s_ps, oa_ps
        self.k_kw, self.v_kw, self.b_first = k_kw, v_kw, b_first
        self.groups = [(kt0, min(s_kt, nkt - kt0)) for kt0 in range(0, nkt, s_kt)]
        hpt = P // dh
        self.hpt = hpt
        self.n_slot = n_slot
        self.per_j = n_slot // hpt
        self.k_ring = nl.ndarray((P, n_slot, N), dtype=k_T.dtype, buffer=nl.sbuf)
        vrow = _cdiv(dh + 1, 16) * 16
        self.v_ring = nl.ndarray((P, n_slot * nkt, vrow), dtype=v.dtype, buffer=nl.sbuf)
        if hpt > 1:
            nisa.memset(dst=self.k_ring, value=0.0)
        nisa.memset(dst=self.v_ring[0:P, 0:n_slot * nkt, dh:dh + 1], value=1.0)
        self.p_sb = nl.ndarray((P, 4, s_kt * QU), dtype=nl.bfloat16, buffer=nl.sbuf)
        self.n_on = 4
        self.o_n = nl.ndarray((P, self.n_on, dh), dtype=nl.bfloat16, buffer=nl.sbuf)
        self.n_rc = 8
        self.rc = nl.ndarray((P, self.n_rc), dtype=nl.float32, buffer=nl.sbuf)
        self.o_tmp = nl.ndarray((P, 2, QU), dtype=nl.bfloat16, buffer=nl.sbuf)
        self.i_step = self.i_on = self.i_rc = self.i_ot = 0
        self.slot_of = {}
        self.cnt = [0] * hpt

    def rows(self, kt):
        return self.kr_last if kt == self.nkt - 1 else P

    def kv_units(self, t, t0, tb, L):
        """출력 타일 t가 쓰는 (샘플 bl, head h) 목록(쓰는 순서)."""
        out = []
        for j in range(self.hpt):
            for _, _, b in _segments(t0, tb, L):
                out.append((b - self.b_first, t * self.hpt + j))
        return out

    def load_kv(self, bi, bl, h):
        dh, nkt, N = self.dh, self.nkt, self.N
        j = h % self.hpt
        slot = (self.cnt[j] % self.per_j) * self.hpt + j
        self.cnt[j] += 1
        self.slot_of[(bi, bl, h)] = slot
        b = self.b_first + bl
        r0 = b * self.F + h * dh
        nisa.dma_copy(dst=self.k_ring[j * dh:(j + 1) * dh, slot, 0:N], src=self.k_T[r0:r0 + dh, 0:N], **self.k_kw)
        nfull = N // P
        if nfull > 0:
            nisa.dma_copy(dst=self.v_ring[0:P, slot * nkt:slot * nkt + nfull, 0:dh],
                          src=self.v.ap(pattern=[[self.BF, P], [P * self.BF, nfull], [1, dh]], offset=r0),
                          **self.v_kw)
        if nfull < nkt:
            nisa.dma_copy(dst=self.v_ring[0:N - nfull * P, slot * nkt + nfull, 0:dh],
                          src=self.v[nfull * P:N, r0:r0 + dh], **self.v_kw)

    def pairs(self, bi, t, t0, tb, L, o_buf):
        units = []
        for j in range(self.hpt):
            h = t * self.hpt + j
            for off, n, b in _segments(t0, tb, L):
                for c in range(0, n, QU):
                    units.append({"bi": bi, "t": t, "j": j, "h": h, "bl": b - self.b_first, "c0": off + c,
                                  "w": min(QU, n - c), "o": o_buf})
        return [units[i:i + 2] for i in range(0, len(units), 2)]

    def steps(self, pair):
        out = []
        for kt0, nk in self.groups:
            st = {}

            def mm1(kt0=kt0, nk=nk, st=st):
                ps = self.i_step % 2
                self.i_step += 1
                st["ps"] = ps
                for s, u in enumerate(pair):
                    slot = self.slot_of[(u["bi"], u["bl"], u["h"])]
                    w = u["w"]
                    for i in range(nk):
                        kt = kt0 + i
                        kr = self.rows(kt)
                        nisa.nc_matmul(dst=self.s_ps[s][0:kr, i * QU:i * QU + w],
                                       stationary=self.k_ring[0:P, slot, kt * P:kt * P + kr],
                                       moving=self.q_sb[0:P, u["t"], u["c0"]:u["c0"] + w], accumulate=False)
                nfull = sum(1 for i in range(nk) if self.rows(kt0 + i) == P)
                for s, u in enumerate(pair):
                    w = u["w"]
                    if nfull > 0 and w == QU:
                        nisa.activation(dst=self.p_sb[0:P, 2 * ps + s, 0:nfull * QU], op=nl.exp,
                                        data=self.s_ps[s][0:P, 0:nfull * QU], scale=self.scale,
                                        bias=self.bias[0:P, 0:1])
                    else:
                        for i in range(nfull):
                            nisa.activation(dst=self.p_sb[0:P, 2 * ps + s, i * QU:i * QU + w], op=nl.exp,
                                            data=self.s_ps[s][0:P, i * QU:i * QU + w], scale=self.scale,
                                            bias=self.bias[0:P, 0:1])
                    if nfull < nk:
                        kr = self.rows(kt0 + nk - 1)
                        nisa.activation(dst=self.p_sb[0:kr, 2 * ps + s, nfull * QU:nfull * QU + w], op=nl.exp,
                                        data=self.s_ps[s][0:kr, nfull * QU:nfull * QU + w], scale=self.scale,
                                        bias=self.bias[0:kr, 0:1])

            def mm2(kt0=kt0, nk=nk, st=st):
                ps = st["ps"]
                dh = self.dh
                for s, u in enumerate(pair):
                    slot = self.slot_of[(u["bi"], u["bl"], u["h"])]
                    w = u["w"]
                    for i in range(nk):
                        kt = kt0 + i
                        kr = self.rows(kt)
                        nisa.nc_matmul(dst=self.oa[s][0:w, 0:dh + 1],
                                       stationary=self.p_sb[0:kr, 2 * ps + s, i * QU:i * QU + w],
                                       moving=self.v_ring[0:kr, slot * self.nkt + kt, 0:dh + 1], accumulate=(kt > 0))
            out.append((mm1, mm2))
        return out

    def epilogue(self, pair):
        dh = self.dh
        for s, u in enumerate(pair):
            w = u["w"]
            o_buf = u["o"]
            ocols = o_buf.shape[1] * o_buf.shape[2]
            oa = self.oa[s]
            on = self.i_on % self.n_on
            self.i_on += 1
            rc = self.i_rc % self.n_rc
            self.i_rc += 1
            nisa.reciprocal(dst=self.rc[0:w, rc:rc + 1], data=oa[0:w, dh:dh + 1])
            nisa.tensor_scalar(dst=self.o_n[0:w, on, 0:dh], data=oa[0:w, 0:dh], op0=nl.multiply,
                               operand0=self.rc[0:w, rc:rc + 1], engine=nisa.engine.vector)
            if u["c0"] % 16 == 0:
                base = (u["j"] * dh) * ocols + u["t"] * o_buf.shape[2] + u["c0"]
                nisa.dma_transpose(dst=o_buf.ap(pattern=[[ocols, dh], [1, w]], offset=base),
                                   src=self.o_n[0:w, on, 0:dh])
            else:
                # DMA 전치의 목적지는 32 B 정렬이어야 한다: 정렬된 임시 칸에 전치한 뒤 VectorE로 옮긴다
                ot = self.i_ot % 2
                self.i_ot += 1
                tcols = self.o_tmp.shape[1] * self.o_tmp.shape[2]
                nisa.dma_transpose(dst=self.o_tmp.ap(pattern=[[tcols, dh], [1, w]],
                                                     offset=u["j"] * dh * tcols + ot * QU),
                                   src=self.o_n[0:w, on, 0:dh])
                r0 = u["j"] * dh
                nisa.tensor_copy(dst=o_buf[r0:r0 + dh, u["t"], u["c0"]:u["c0"] + w],
                                 src=self.o_tmp[r0:r0 + dh, ot, 0:w], engine=nisa.engine.vector)


# ---------------------------------------------------------------------------
# block_tail_fm
# ---------------------------------------------------------------------------

@nki.jit
def block_tail_fm(x_T, o_sa, sa_gate, sa_wo,
                  ca_s1p, ca_shift, ca_gate, ca_wq, ca_qn, ca_wo, k_T, v, ca_bias,
                  ff_s1p, ff_shift, ff_gate, ff_w1, ff_w2,
                  nx_s1p=None, nx_shift=None, nx_wq=None, nx_wk=None, nx_wv=None, nx_qn=None, nx_kn=None,
                  rope_T=None, ff_b1=None, ff_b2=None, act="gelu",
                  head_dim=128, eps=1e-6, norm_eps=1e-6, softmax_scale=None, out_dtype=None,
                  tok_block=512, first_block=None, w_ring=4, n_kv=3, attn_lag=2, kv_ahead=1,
                  rms_rstd="lnexp", ln_rstd="lnexp", qk_rsqrt="scalar", qk_stat="pe", qk_defer=6,
                  rms_lag=2, apply_lag=7, epi_lag=1, evac_lag=1, xr_ahead=2,
                  ln_ld=(0.02, 0.10), ln_st=(0.12, 0.90), no_reorder=True,
                  w_dma=None, io_dma="sync", x_dma="act", kv_dma=("sync", "act"), osa_dma="act",
                  osa0_dma=("act", "sync", None), osa1_dma=("sync",), vec_dma="sync", small_dma="act", osa0_parts=6, qk_dma="sync", ln_gap=2, ln_onepass=True, ln_tail_fuse=True, ln_nlag=1, ln_stat32=True, b_pull=True, st_dma=None, vst_dma="sync", ln0_pe=False):
    """블록 뒷부분(B, C, F, 그리고 last가 아니면 다음 블록 앞단 N). 반환: last면 x3, 아니면 (x3, q, k, v).

    x_T [D, T] bf16, o_sa [B*F, L] bf16(attention_fm 출력). 게이트·변조 벡터는 [B, D] fp32.
    sa_wo, ca_wo: attn_tile_weight(output_proj.weight) [D/128, 128, F/128, 128]
    ca_wq: cross_tile_weight(q_proj.weight) [F/128, 128, D/128, 128](행 순서 그대로). ca_qn [dh].
    k_T [B*F, N], v [N, B*F], ca_bias = cross_score_bias(C) [1] fp32 (cross_half_fm과 같다).
    ff_w1 [H/128, 128, D/128, 128], ff_w2 [D/128, 128, H/128, 128] (ffn_tile_weight). ff_b1 [H], ff_b2 [D] 또는 None.
    nx_wq, nx_wk: attn_tile_qk_weight(다음 블록 q/k_proj.weight, dh), nx_wv: attn_tile_v_weight_tm,
        nx_qn, nx_kn [dh], rope_T [2, dh/2, L] (attn_rope_table_fm). nx_wq가 None이면 마지막 블록 판(N 없음).
    out_dtype: 마지막 블록 판에서만(검증용 fp32 출력). 다음 LN이 x3를 bf16으로 다시 읽기 때문이다.
    """
    D, T = x_T.shape
    B = sa_gate.shape[0]
    Dt = D // P
    Ft = ca_wq.shape[0]
    F = Ft * P
    Ht = ff_w1.shape[0]
    dh = head_dim
    last = nx_wq is None
    assert D % P == 0 and T % B == 0
    L = T // B
    assert 0 < dh <= P and P % dh == 0, "head_dim must divide 128"
    hpt = P // dh
    assert tuple(sa_wo.shape) == (Dt, P, Ft, P) and tuple(ca_wo.shape) == (Dt, P, Ft, P)
    assert tuple(ca_wq.shape) == (Ft, P, Dt, P)
    assert tuple(ff_w1.shape) == (Ht, P, Dt, P) and tuple(ff_w2.shape) == (Dt, P, Ht, P)
    assert tuple(o_sa.shape) == (B * F, L), "o_sa must be attention_fm output [B*F, L]"
    BF_, N = k_T.shape
    assert BF_ == B * F and tuple(v.shape) == (N, B * F)
    assert act in ACTIVATIONS
    act_op = ACTIVATIONS[act]
    vg = attn_v_group(F)
    if not last:
        assert out_dtype is None, "out_dtype only for the last-block variant"
        assert tuple(nx_wq.shape) == (Ft, P, Dt, P) and tuple(nx_wk.shape) == (Ft, P, Dt, P)
        assert tuple(nx_wv.shape) == (F // vg, P, Dt, vg)
        half = dh // 2
        assert P % half == 0 and Ft % 2 == 0, "head_dim/2 must divide 128 and F/128 must be even"
        assert rope_T is not None and tuple(rope_T.shape) == (2, half, L)
        n_hp = P // half
    scale = 1.0 / math.sqrt(dh) if softmax_scale is None else float(softmax_scale)
    nkt = _cdiv(N, P)
    kr_last = N - (nkt - 1) * P
    _, s_kt = _score_shape(N)
    bf16, fp32 = x_T.dtype, nl.float32
    o_dt = x_T.dtype if out_dtype is None else out_dtype

    x3 = nl.ndarray((D, T), dtype=o_dt, buffer=nl.shared_hbm)
    if not last:
        q_out = nl.ndarray((B * F, L), dtype=bf16, buffer=nl.shared_hbm)
        k_out = nl.ndarray((B * F, L), dtype=bf16, buffer=nl.shared_hbm)
        v_out = nl.ndarray((L, B * F), dtype=bf16, buffer=nl.shared_hbm)
    x1s = nl.ndarray((D, T), dtype=bf16, buffer=nl.shared_hbm)     # 코어 안 임시(잔차 x1, x2)
    x2s = nl.ndarray((D, T), dtype=bf16, buffer=nl.shared_hbm)

    def ret():
        return x3 if last else (x3, q_out, k_out, v_out)

    blocks = _cross_blocks(T, tok_block, first_block)
    n = len(blocks)
    if n == 0:
        return ret()
    b_first = blocks[0][0] // L
    tbm = _cdiv(max(sz for _, sz in blocks), 16) * 16
    cw = max(tbm, 0 if last else vg)
    ct = _chunk_tiles(Ft, Ht)
    need = block_tail_sbuf_bytes(D, F, Ht * P, dh, N, tbm, w_ring, last, 4 if out_dtype is not None else 2, n_kv)
    assert need <= nl.tile_size.sbuf_fmax_bytes, (
        f"SBUF per partition: need ~{need} B > {nl.tile_size.sbuf_fmax_bytes} B (block_tail_sbuf_bytes)")

    # ---- PSUM
    bank = nl.tile_size.psum_fmax * 4
    assert nl.tile_size.psum_num_banks >= 8
    proj_ps = [nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.psum, address=(0, b * bank)) for b in range(3)]
    misc_ps = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.psum, address=(0, 3 * bank))
    s_ps = [nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.psum, address=(0, b * bank)) for b in (4, 5)]
    oa_ps = [nl.ndarray((P, dh + 1), dtype=fp32, buffer=nl.psum, address=(0, b * bank)) for b in (6, 7)]
    nring = proj_ps + s_ps                                   # N 단계의 projection 링(점수 bank는 그때 빈다)

    # ---- 상수, 변조 벡터
    ones = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    ones32 = nl.ndarray((P, P), dtype=fp32, buffer=nl.sbuf)
    nisa.memset(dst=ones32, value=1.0)
    blk_c = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)          # 크로스 q: head별 평균 제곱(1/dh 블록 대각)
    if hpt > 1:
        nisa.memset(dst=blk_c, value=0.0)
    for j in range(hpt):
        nisa.memset(dst=blk_c[j * dh:(j + 1) * dh, j * dh:(j + 1) * dh], value=1.0 / dh)
    # 변조 벡터(쓰이는 순서): 한 텐서 [P, 벡터, B, Dt]에 둔다. 싣기는 [B*Dt 행, 128] 연속 행(512 B)으로 하고
    # TE 전치(NeuronCore-v3에서 비트 정확)로 partition 배치를 만든다(4 B 원소를 흩어 읽으면 큐가 수십 us 막힌다).
    vec_src = [(nm, src) for nm, src in (("sa_gate", sa_gate), ("ca_s1p", ca_s1p), ("ca_shift", ca_shift),
                                         ("ff_s1p", ff_s1p), ("ff_shift", ff_shift), ("ca_gate", ca_gate),
                                         ("ff_gate", ff_gate), ("nx_s1p", nx_s1p), ("nx_shift", nx_shift))
               if src is not None and not (last and nm.startswith("nx"))]
    vall = nl.ndarray((P, len(vec_src), B, Dt), dtype=fp32, buffer=nl.sbuf)
    vecs = {nm: _VecView(vall, i) for i, (nm, _) in enumerate(vec_src)}
    per_grp = max(1, P // Dt)                                # 전치 한 번에 들어가는 (벡터, 샘플) 묶음 수
    chunks_vs = [(i, b) for i in range(len(vec_src)) for b in range(B)]
    vgroups = [chunks_vs[g:g + per_grp] for g in range(0, len(chunks_vs), per_grp)]
    vstage = nl.ndarray((P, len(vgroups), P), dtype=fp32, buffer=nl.sbuf)
    b1_sb = None if ff_b1 is None else nl.ndarray((P, Ht), dtype=fp32, buffer=nl.sbuf)
    b2_sb = None if ff_b2 is None else nl.ndarray((P, Dt), dtype=fp32, buffer=nl.sbuf)
    wcol = nl.ndarray((P, 1), dtype=fp32, buffer=nl.sbuf)
    bias_sb = nl.ndarray((P, 1), dtype=fp32, buffer=nl.sbuf)
    if not last:
        blk_s = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)      # 셀프 q/k 짝 배치: head 절반 구간마다 합
        nisa.memset(dst=blk_s, value=0.0)
        for j in range(n_hp):
            nisa.memset(dst=blk_s[j * half:(j + 1) * half, j * half:(j + 1) * half], value=1.0)
        ncols = {nm: nl.ndarray((P, 2), dtype=fp32, buffer=nl.sbuf) for nm in ("q", "k")}

    # ---- 큰 버퍼
    hch = [nl.ndarray((P, c, cw), dtype=bf16, buffer=nl.sbuf) for c in ct]
    alias = len(ct) >= 4 and ct[3] >= Dt
    if alias:
        q_sb, o_sb, osa_sb, hn_n = hch[0], hch[1], hch[2], hch[3]
    else:
        q_sb = nl.ndarray((P, Ft, tbm), dtype=bf16, buffer=nl.sbuf)
        o_sb = nl.ndarray((P, Ft, tbm), dtype=bf16, buffer=nl.sbuf)
        osa_sb = nl.ndarray((P, Ft, tbm), dtype=bf16, buffer=nl.sbuf)
        hn_n = nl.ndarray((P, Dt, tbm), dtype=bf16, buffer=nl.sbuf) if not last else None
    hn_cf = nl.ndarray((P, Dt, tbm), dtype=bf16, buffer=nl.sbuf)
    ring = nl.ndarray((P, w_ring, W_CHUNK_TILES, P), dtype=ca_wq.dtype, buffer=nl.sbuf)
    sq_q = nl.ndarray((P, 2, tbm), dtype=bf16, buffer=nl.sbuf)
    rq = nl.ndarray((P, 2, tbm), dtype=fp32, buffer=nl.sbuf)
    rq_tmp = nl.ndarray((P, 2, tbm), dtype=fp32, buffer=nl.sbuf)
    n_io = 3
    xr = nl.ndarray((P, n_io, tbm), dtype=bf16, buffer=nl.sbuf)
    res = nl.ndarray((P, n_io, tbm), dtype=o_dt, buffer=nl.sbuf)
    res2 = nl.ndarray((P, n_io, tbm), dtype=bf16, buffer=nl.sbuf) if o_dt != bf16 else res
    io_kw, st_kw = _dma_kw(io_dma), _dma_kw(st_dma)
    v_alias = False
    if not last:
        cs_sb = nl.ndarray((P, 2, tbm), dtype=fp32, buffer=nl.sbuf)
        n_vst = 3
        vst = nl.ndarray((P, n_vst, vg), dtype=bf16, buffer=nl.sbuf)
        v_alias = alias and Dt * vg <= Ft * cw
        if v_alias:
            v_slots = [hch[0], hch[1]]                           # N 동안 비어 있는 덩어리
        else:
            v_slots = [nl.ndarray((P, Dt, vg), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]

    stream = _Ring(ring, w_dma)
    ln = _LNX(D, L, eps, tbm, ones, ones32, ln_rstd, x_dma=x_dma, gap=ln_gap, onepass=ln_onepass, nlag=ln_nlag, stat32=ln_stat32)
    kvq = kv_dma if isinstance(kv_dma, (tuple, list)) else (kv_dma, kv_dma)
    att = _AttnS(k_T, v, F, dh, nkt, kr_last, scale, s_kt, q_sb, bias_sb, s_ps, oa_ps, n_kv * hpt * 2,
                 _dma_kw(kvq[0]), _dma_kw(kvq[1]), b_first)
    prog = _Prog2()
    ctr = {"proj": 0, "q": 0, "io": 0, "nproj": 0, "vst": 0}

    def proj_acc(n_stage=False):
        """projection bank. 그 bank를 읽는 미뤄 둔 일을 먼저 낸다. N 단계는 다섯 bank 링(0-2는 보통 링과 같다)."""
        if n_stage:
            b = ctr["nproj"] % len(nring)
            ctr["nproj"] += 1
            prog.force(("ps", b))
            return nring[b], ("ps", b)
        b = ctr["proj"] % len(proj_ps)
        ctr["proj"] += 1
        prog.force(("ps", b))
        return proj_ps[b], ("ps", b)

    def chunks(fns, k):
        k = max(1, min(k, len(fns)))
        return [fns[(i * len(fns)) // k:((i + 1) * len(fns)) // k] for i in range(k)]

    def mov_of(buf):
        return lambda k, n_: buf[0:P, k, 0:n_]

    def mov_h(k, n_):
        return hch[k // Ft][0:P, k % Ft, 0:n_]

    V = lambda nm: vecs[nm]  # noqa: E731

    def load_vecs(kw):
        """변조 벡터를 행 단위로 싣고(DMA (벡터, 샘플)마다 하나) TE로 전치해 vall에 옮긴다."""
        assert Dt <= P
        for g, grp in enumerate(vgroups):
            for c, (i, b) in enumerate(grp):
                nisa.dma_copy(dst=vstage[c * Dt:(c + 1) * Dt, g, 0:P],
                              src=vec_src[i][1].ap(pattern=[[P, Dt], [1, P]], offset=b * D), **kw)
        flat = len(vec_src) * B * Dt
        for g, grp in enumerate(vgroups):
            nr = len(grp) * Dt
            nisa.nc_transpose(dst=misc_ps[0:P, 0:nr], data=vstage[0:nr, g, 0:P], engine=nisa.engine.tensor)
            c0 = g * per_grp * Dt
            nisa.tensor_copy(dst=vall.ap(pattern=[[flat, P], [1, nr]], offset=c0), src=misc_ps[0:P, 0:nr],
                             engine=nisa.engine.vector)

    def osa_loads(bi, buf, modes, n_parts=4):
        """B(bi)의 입력: o_sa의 이 블록 토큰 [P, Ft, tb]. 조각 n_parts개를 modes 큐에 돌아가며 싣는다."""
        t0, tb = blocks[bi]
        fns = []
        ns = max(1, min(n_parts, Ft))
        for g in range(ns):
            def f(g=g):
                k0, k1 = (Ft * g) // ns, (Ft * (g + 1)) // ns
                for off, n_, b in _segments(t0, tb, L):
                    tl = t0 + off - b * L
                    nisa.dma_copy(dst=buf[0:P, k0:k1, off:off + n_],
                                  src=o_sa.ap(pattern=[[L, P], [P * L, k1 - k0], [1, n_]],
                                              offset=(b * F + k0 * P) * L + tl),
                                  **_dma_kw(modes[g % len(modes)]))
            fns.append(f)
        return fns

    # ---- 잔차 갱신 타일(B, Co, F2): 행렬곱, 비우기(gate * acc + residual -> 저장)
    def out_tiles(bi, w, n_k, mov, gate, res_src, dst, bias2=None, runs=(0,), mm=nisa.nc_matmul, into=None,
                  after=None):
        """출력 타일 Dt개의 maker 목록. maker() -> (행렬곱 함수 목록, 끝 일). residual 재적재는 같은 run 안에서
        xr_ahead 타일 앞서 내고(run은 프로그램에서 붙어 나오는 타일 묶음), 슬롯을 다시 쓰기 전에 그 슬롯을 읽는
        비우기를 먼저 낸다."""
        t0, tb = blocks[bi]
        dname = _hbm_name(dst)
        xs_of = {}
        bounds = sorted(set(runs)) + [Dt]
        run_end = {}
        for a, b_ in zip(bounds[:-1], bounds[1:]):
            for j in range(a, b_):
                run_end[j] = b_

        def sched(j):
            if j in xs_of or j >= Dt:
                return
            xs = ctr["io"] % n_io
            ctr["io"] += 1
            prog.force(("io", xs))
            xs_of[j] = xs
            prog.now(lambda: nisa.dma_copy(dst=xr[0:P, xs, 0:tb], src=res_src[j * P:(j + 1) * P, t0:t0 + tb],
                                           **io_kw))
        makers = []
        for j in range(Dt):
            def make(j=j):
                for jj in range(j, min(j + xr_ahead, run_end[j])):
                    sched(jj)
                xs = xs_of[j]
                acc, key = proj_acc()
                mms = stream.item(w, j, n_k, mov, tb, acc, mm)
                rbuf = res if dst is x3 else res2
                # into(j): 결과를 그 SBUF 칸(다음 LN의 입력 버퍼)에 바로 쓰고 거기서 저장한다
                ob = into(j) if into is not None else (lambda o0, o1: rbuf[0:P, xs, o0:o1])

                def evac():
                    for off, n_, b in _segments(t0, tb, L):
                        g = V(gate)[0:P, b, j:j + 1]
                        if bias2 is None:
                            nisa.scalar_tensor_tensor(dst=ob(off, off + n_), data=acc[0:P, off:off + n_],
                                                      op0=nl.multiply, operand0=g, op1=nl.add,
                                                      operand1=xr[0:P, xs, off:off + n_])
                        else:
                            tmp = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.sbuf)
                            nisa.tensor_scalar(dst=tmp[0:P, 0:n_], data=acc[0:P, off:off + n_], op0=nl.add,
                                               operand0=bias2[0:P, j:j + 1], op1=nl.multiply, operand1=g)
                            nisa.tensor_tensor(dst=ob(off, off + n_), data1=tmp[0:P, 0:n_],
                                               data2=xr[0:P, xs, off:off + n_], op=nl.add)
                    nisa.dma_copy(dst=dst[j * P:(j + 1) * P, t0:t0 + tb], src=ob(0, tb), **st_kw)

                def end():
                    prog.later(evac, evac_lag, [key, ("io", xs), ("st", dname)])
                    if after is not None:
                        for f in after(j):
                            prog.later(f, evac_lag + 1, [("lnt",)])
                    if j + xr_ahead < run_end[j]:
                        sched(j + xr_ahead)
                return mms, end
            makers.append(make)
        return makers

    def b_tiles(bi, buf, runs=(0,)):
        return out_tiles(bi, sa_wo, Ft, mov_of(buf), "sa_gate", x_T, x1s, runs=runs, mm=_mm_b)

    def co_tiles(bi):
        return out_tiles(bi, ca_wo, Ft, mov_of(o_sb), "ca_gate", x1s, x2s, mm=_mm_co)

    def f2_tiles(bi, into=None, after=None):
        return out_tiles(bi, ff_w2, Ht, mov_h, "ff_gate", x2s, x3, b2_sb, mm=_mm_f2, into=into, after=after)

    # ---- 크로스 q 타일(RMS 마무리 포함). q 쓰기는 그 타일의 어텐션 앞에서 force(("q", bi, t))로 반드시 나간다.
    def cq_tile(bi, t):
        _, tb = blocks[bi]
        acc, key = proj_acc()
        mms = stream.item(ca_wq, t, Dt, mov_of(hn_cf), tb, acc, _mm_cq)
        r = ctr["q"] % 2
        ctr["q"] += 1

        def square():
            nisa.activation(dst=sq_q[0:P, r, 0:tb], op=nl.square, data=acc[0:P, 0:tb])

        def rms_mm():
            nisa.nc_matmul(dst=misc_ps[0:P, 0:tb], stationary=blk_c[0:P, 0:P], moving=sq_q[0:P, r, 0:tb],
                           accumulate=False)
            _rstd(rq[0:P, r, 0:tb], misc_ps[0:P, 0:tb], 1.0, norm_eps, rms_rstd, rq_tmp[0:P, r, 0:tb])

        def apply():
            nisa.scalar_tensor_tensor(dst=q_sb[0:P, t, 0:tb], data=acc[0:P, 0:tb], op0=nl.multiply,
                                      operand0=wcol[0:P, 0:1], op1=nl.multiply, operand1=rq[0:P, r, 0:tb])

        def end():
            prog.now(square)
            prog.later(rms_mm, rms_lag, [("q", bi, t)])
            prog.later(apply, max(apply_lag, rms_lag + 1), [key, ("q", bi, t)])
        return mms, end

    # ---- FFN 첫 행렬곱 타일(활성 함수로 비운다)
    def f1_tiles(bi):
        _, tb = blocks[bi]
        makers = []
        for m in range(Ht):
            def make(m=m):
                acc, key = proj_acc()
                mms = stream.item(ff_w1, m, Dt, mov_of(hn_cf), tb, acc, _mm_f1)

                def evac():
                    nisa.activation(dst=hch[m // Ft][0:P, m % Ft, 0:tb], op=act_op, data=acc[0:P, 0:tb],
                                    bias=None if b1_sb is None else b1_sb[0:P, m:m + 1])

                def end():
                    prog.later(evac, evac_lag, [key])
                return mms, end
            makers.append(make)
        return makers

    # ---- 다음 블록 앞단(N): q/k 짝(RMSNorm, RoPE), v(토큰 우선)
    if not last:
        inv_hd = 1.0 / dh

        qk_kw = _dma_kw(qk_dma)

        def store_half(nm, sb, part, g, t0, n_):
            """짝 배치 반쪽 타일 sb [P, >=n_]의 head n_hp개 구간을 q/k [B*F, L]의 제 행에 쓴다. 하드웨어 DGE면 DMA
            하나(SBUF partition을 (head, 행) 두 축으로 본다), 아니면 head마다 하나."""
            dst = q_out if nm == "q" else k_out
            fsb = sb.shape[1]
            for off, nn, b in _segments(t0, n_, L):
                c0 = t0 + off - b * L
                f0 = g * n_hp * dh + part * half
                if qk_dma in ("sync", "act") and n_hp > 1:
                    nisa.dma_copy(dst=dst.ap(pattern=[[dh * L, n_hp], [L, half], [1, nn]], offset=(b * F + f0) * L + c0),
                                  src=sb.ap(pattern=[[half * fsb, n_hp], [fsb, half], [1, nn]], offset=off,
                                            partition_axes=[0, 1]), **qk_kw)
                    continue
                for j in range(n_hp):
                    fj = f0 + j * dh
                    nisa.dma_copy(dst=dst[b * F + fj:b * F + fj + half, c0:c0 + nn],
                                  src=sb[j * half:(j + 1) * half, off:off + nn], **qk_kw)

        def load_cs(bi):
            t0, tb = blocks[bi]
            for w_i in (0, 1):
                for j in range(n_hp):
                    for off, nn, b in _segments(t0, tb, L):
                        pos = t0 + off - b * L
                        nisa.dma_copy(dst=cs_sb[j * half:(j + 1) * half, w_i, off:off + nn],
                                      src=rope_T[w_i, 0:half, pos:pos + nn], **io_kw)

        class _Misc:
            def take(self):
                return misc_ps

        def v_load(g):
            slot = v_slots[g % 2]
            if v_alias:
                sc = slot.shape[1] * slot.shape[2]
                nisa.dma_copy(dst=slot.ap(pattern=[[sc, P], [vg, Dt], [1, vg]], offset=0),
                              src=nx_wv[g, 0:P, 0:Dt, 0:vg], **_dma_kw(w_dma))
            else:
                nisa.dma_copy(dst=slot[0:P, 0:Dt, 0:vg], src=nx_wv[g, 0:P, 0:Dt, 0:vg], **_dma_kw(w_dma))

        def v_mov(g, k):
            slot = v_slots[g % 2]
            if v_alias:
                sc = slot.shape[1] * slot.shape[2]
                return slot.ap(pattern=[[sc, P], [1, vg]], offset=k * vg)
            return slot[0:P, k, 0:vg]

        def n_order():
            qk = [("qk", nm, g) for g in range(Ft // 2) for nm in ("q", "k")]
            vu = [("v", None, g) for g in range(F // vg)]
            merged, nq, nv = [], len(qk), len(vu)
            for i, u in enumerate(qk):
                merged.append(u)
                kk = ((i + 1) * nv) // nq
                while len(merged) - (i + 1) < kk:
                    merged.append(vu[len(merged) - (i + 1)])
            return merged

        def emit_n(bi):
            t0, tb = blocks[bi]
            prog.now(lambda: load_cs(bi))
            nv = F // vg
            prog.now(lambda: v_load(0))
            for kind, nm, g in n_order():
                if kind == "qk":
                    w = nx_wq if nm == "q" else nx_wk
                    acc_a, _ = proj_acc(True)
                    acc_b, _ = proj_acc(True)
                    mms = stream.item(w, 2 * g, Dt, mov_of(hn_n), tb, acc_a, _mm_nqk) + \
                        stream.item(w, 2 * g + 1, Dt, mov_of(hn_n), tb, acc_b, _mm_nqk)
                    for ch in chunks(mms, 4):
                        prog.te(ch)
                    st = {}

                    def imm(nm=nm, g=g, acc_a=acc_a, acc_b=acc_b, st=st):
                        st["fin"] = _qk_pair(nm, g, [acc_a], [acc_b], [(0, tb)], True, True, ncols[nm], cs_sb,
                                             blk_s, inv_hd, norm_eps, None, store_half, t0, tb, tbm, bf16,
                                             qk_rsqrt, qk_stat, _Misc())
                    prog.now(imm)
                    prog.later(lambda st=st: st.pop("fin")(), qk_defer)
                    continue
                if g + 1 < nv:
                    prog.now(lambda gg=g + 1: v_load(gg))
                for s0 in range(0, tb, P):
                    ssz = min(P, tb - s0)
                    acc, key = proj_acc(True)
                    fns = []
                    for k in range(Dt):
                        def fn(k=k, s0=s0, ssz=ssz, acc=acc, g=g):
                            _mm_nv(dst=acc[0:ssz, 0:vg], stationary=hn_n[0:P, k, s0:s0 + ssz],
                                   moving=v_mov(g, k), accumulate=(k > 0))
                        fns.append(fn)
                    for ch in chunks(fns, 2):
                        prog.te(ch)
                    vs = ctr["vst"] % n_vst
                    ctr["vst"] += 1

                    def ev(s0=s0, ssz=ssz, acc=acc, vs=vs, g=g):
                        nisa.activation(dst=vst[0:ssz, vs, 0:vg], op=nl.copy, data=acc[0:ssz, 0:vg])
                        for off, nn, b in _segments(t0 + s0, ssz, L):
                            tl = t0 + s0 + off - b * L
                            nisa.dma_copy(dst=v_out[tl:tl + nn, b * F + g * vg:b * F + (g + 1) * vg],
                                          src=vst[off:off + nn, vs, 0:vg], **_dma_kw(vst_dma))
                    prog.later(ev, evac_lag, [key])

    # ---- 프로그램 조각 내기
    def emit_tiles(makers):
        for mk in makers:
            mms, end = mk()
            for ch in chunks(mms, 2):
                prog.te(ch)
            end()

    def _hbm_name(t):
        return "x1" if t is x1s else ("x2" if t is x2s else "x3")

    def ln_place(src, hn, s1p, shift, bi, lo, hi, mode="fold", own=False, ps=None):
        """LN(블록 bi)을 슬롯 [lo, hi)에 펼친다: 적재 조각은 창의 ln_ld 비율 구간, 단계는 ln_st 구간.
        lo가 None이면(숨길 창이 없으면) 지금 바로 낸다."""
        t0, tb = blocks[bi]
        parts, steps = ln.steps(src, hn, V(s1p), V(shift), t0, tb,
                                ps if ps is not None else misc_ps[0:P, 0:tb], mode, own)
        if lo is None or hi - lo < 4:
            prog.force(("st", _hbm_name(src)))      # 입력 블록의 마지막 저장을 이 LN의 적재보다 먼저 낸다
            for f in parts + steps:
                prog.tail(f)
            return
        w_ = hi - lo
        # 적재는 입력 블록의 마지막 저장(창 앞 타일의 비우기, evac_lag 슬롯 뒤에 나간다)보다 뒤여야 한다
        a0 = lo + max(int(w_ * ln_ld[0]), evac_lag)
        a1 = max(a0 + 1, lo + int(w_ * ln_ld[1]))
        prog.spread(parts, a0, a1)
        s0_ = max(a1, lo + int(w_ * ln_st[0]))
        prog.spread(steps, s0_, max(s0_ + 1, lo + int(w_ * ln_st[1])))

    def ln_exposed(src, hn, s1p, shift, bi):
        """숨길 창이 없는 LN: 행렬곱 통계(아직/이미 안 쓰는 점수 bank 4)로 짧게."""
        prog.force(("ps", 3))                       # N 링의 bank 4, 5를 읽는 미룬 비우기
        prog.force(("ps", 4))
        ln_place(src, hn, s1p, shift, bi, None, None, "pe", True, s_ps[0][0:P, 0:blocks[bi][1]])

    # ---- 프롤로그: 첫 블록의 o_sa(두 큐), sa_gate, 가중치 미리 싣기, 나머지 변조 벡터
    def prologue():
        load_vecs(_dma_kw(vec_dma))
        stream.start()
        for f in osa_loads(0, o_sb, osa0_dma, osa0_parts):
            f()
        vkw = _dma_kw(small_dma)
        if b1_sb is not None:
            nisa.dma_copy(dst=b1_sb[0:P, 0:Ht], src=ff_b1.ap(pattern=[[1, P], [P, Ht]], offset=0), **vkw)
        if b2_sb is not None:
            nisa.dma_copy(dst=b2_sb[0:P, 0:Dt], src=ff_b2.ap(pattern=[[1, P], [P, Dt]], offset=0), **vkw)
        for j in range(hpt):
            nisa.dma_copy(dst=wcol[j * dh:(j + 1) * dh, 0:1], src=ca_qn.ap(pattern=[[1, dh], [1, 1]], offset=0),
                          **vkw)
        nisa.dma_copy(dst=bias_sb[0:P, 0:1], src=ca_bias.ap(pattern=[[0, P], [1, 1]], offset=0), **vkw)
        if not last:
            for nm, nw in (("q", nx_qn), ("k", nx_kn)):
                for part in (0, 1):
                    for j in range(n_hp):
                        nisa.dma_copy(dst=ncols[nm][j * half:(j + 1) * half, part:part + 1],
                                      src=nw.ap(pattern=[[1, half], [1, 1]], offset=part * half), **vkw)
    prog.te([prologue])

    # B(0)은 o_sb(A(0) 전까지 빈다)에서, B(1)은 osa_sb에서 읽는다. LN_c(0)은 B(1) 슬롯에.
    b0_lo = len(prog.slots)
    emit_tiles(b_tiles(0, o_sb))
    b0_hi = len(prog.slots)
    if n > 1:
        prog.spread(osa_loads(1, osa_sb, osa1_dma), b0_lo + min(4, b0_hi - b0_lo - 1), b0_hi)
        lo = len(prog.slots)
        emit_tiles(b_tiles(1, osa_sb))
        hi = len(prog.slots)
        if ln0_pe:
            ln_place(x1s, hn_cf, "ca_s1p", "ca_shift", 0, lo, hi, "pe", True, s_ps[0][0:P, 0:blocks[0][1]])
        else:
            ln_place(x1s, hn_cf, "ca_s1p", "ca_shift", 0, lo, hi)
    else:
        ln_exposed(x1s, hn_cf, "ca_s1p", "ca_shift", 0)

    pull = b_pull and n >= 4
    for p in range(n):
        t0, tb = blocks[p]
        has_b = p + 2 < n and not (pull and p == 1)
        # ---- A(p). 점수 bank(4, 5)는 N 링이기도 하다: 그 bank를 읽는 미룬 비우기를 먼저 낸다.
        prog.force(("ps", 3))
        prog.force(("ps", 4))
        a_lo = len(prog.slots)
        kv_list = [att.kv_units(t, t0, tb, L) for t in range(Ft)]

        def kv_now(t, p=p, kv_list=kv_list):
            for bl, h in kv_list[t]:
                prog.now(lambda bl=bl, h=h: att.load_kv(p, bl, h))
        for t in range(min(kv_ahead + 1, Ft)):
            kv_now(t)
        fills = [lambda t=t: cq_tile(p, t) for t in range(Ft)]
        b_rest = []
        osa_parts = []
        if has_b:
            bm = b_tiles(p + 2, osa_sb, runs=(0, attn_lag))
            fills += bm[:attn_lag]
            b_rest = bm[attn_lag:]
            osa_parts = osa_loads(p + 2, osa_sb, (osa_dma,))
        part_round = {}
        for i in range(len(osa_parts)):
            part_round.setdefault(Ft // 4 + (i * max(1, Ft // 2)) // len(osa_parts), []).append(osa_parts[i])
        n_rounds = max(len(fills), Ft + attn_lag)
        for r in range(n_rounds):
            for f in part_round.get(r, []):
                prog.now(f)
            ta = r - attn_lag
            steps = []
            if 0 <= ta < Ft:
                if ta + kv_ahead + 1 < Ft:
                    kv_now(ta + kv_ahead + 1)
                prog.force(("q", p, ta))
                for pr in att.pairs(p, ta, t0, tb, L, o_sb):
                    ss = att.steps(pr)
                    for si, (m1, m2) in enumerate(ss):
                        steps.append((m1, m2, si == 0, pr if si == len(ss) - 1 else None))
            fill = fills[r]() if r < len(fills) else None
            if not steps:
                if fill is not None:
                    for ch in chunks(fill[0], 4):
                        prog.te(ch)
            else:
                fch = chunks(fill[0], len(steps)) if fill is not None else []
                fch = fch + [[] for _ in range(len(steps) - len(fch))]
                for (m1, m2, first, lst), ch in zip(steps, fch):
                    prog.te([m1])
                    if ch:
                        prog.te(ch)
                    if first:
                        prog.force(("oa",))
                    prog.te([m2])
                    if lst is not None:
                        prog.later(lambda pr=lst: att.epilogue(pr), epi_lag, [("oa",)])
            if fill is not None:
                fill[1]()
        # ---- Co(p)
        emit_tiles(co_tiles(p))
        co_hi = len(prog.slots)
        if not last and p >= 1:
            ln_place(x3, hn_n, "nx_s1p", "nx_shift", p - 1, a_lo, co_hi)
        # ---- B(p+2) 나머지, N(p-1): LN_f(p)의 창
        f_lo = len(prog.slots)
        emit_tiles(b_rest)
        if pull and p == 0:
            # 주기 0에는 N이 없어 LN_f(0)의 창이 B(2) 나머지뿐이다: B(3)도 여기서(Co(0)이 다 읽은 o_sb에 o_sa를 실어) 한다
            lo3 = len(prog.slots)
            emit_tiles(b_tiles(3, o_sb))
            prog.spread(osa_loads(3, o_sb, osa1_dma), f_lo, max(f_lo + 1, lo3 - 6))
        if not last and p >= 1:
            emit_n(p - 1)
        f_hi = len(prog.slots)
        if f_hi - f_lo >= 4:
            ln_place(x2s, hn_cf, "ff_s1p", "ff_shift", p, f_lo, f_hi)
        else:
            ln_exposed(x2s, hn_cf, "ff_s1p", "ff_shift", p)
        # ---- F1(p), F2(p). LN_c(p+1)은 F2(p) 슬롯에.
        emit_tiles(f1_tiles(p))
        f2_lo = len(prog.slots)
        tail_fuse = (not last) and p == n - 1 and ln_tail_fuse and Dt >= 2
        if tail_fuse:
            # 마지막 주기에는 LN_c가 없어 LN 입력 버퍼가 빈다: F2 비우기가 x3 타일을 그 버퍼에 바로 쓰고, LN_n(n-1)의
            # 합·제곱합(한 번에 모으는 판)을 타일마다 바로 쌓는다. F2가 끝나면 통계 행렬곱과 정규화만 남는다.
            ln_steps = ln.steps(x3, hn_n, V("nx_s1p"), V("nx_shift"), t0, tb, misc_ps[0:P, 0:tb], "fold")[1]
            per_tile = {0: ln_steps[0:1]}
            for j in range(1, Dt):
                per_tile[j] = ln_steps[2 * j - 1:2 * j + 1]
            rest = ln_steps[2 * Dt - 1:]
            assert ln.onepass
            emit_tiles(f2_tiles(p, into=lambda j: (lambda o0, o1: ln.x_sb[0:P, j, o0:o1]),
                                after=lambda j: per_tile[j]))
        else:
            emit_tiles(f2_tiles(p))
        f2_hi = len(prog.slots)
        if p + 1 < n:
            ln_place(x1s, hn_cf, "ca_s1p", "ca_shift", p + 1, f2_lo, f2_hi)
    if not last:
        if tail_fuse:
            prog.force(("st", "x3"))
            prog.force(("lnt",))
            for f in rest:
                if f is not _nop:
                    prog.tail(f)
        else:
            ln_exposed(x3, hn_n, "nx_s1p", "nx_shift", n - 1)
        emit_n(n - 1)
    prog.flush()

    if no_reorder:
        with nl.no_reorder():
            prog.emit()
    else:
        prog.emit()
    return ret()
