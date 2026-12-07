"""특징 우선 배치의 정규화 조각: LayerNorm(평균 빼기) / RMSNorm(평균 빼기 없음) + 특징별 변조.

    h = norm(x) * (1 + scale) + shift          norm = LayerNorm(affine 없음) 또는 RMSNorm(가중치는 호출자가 (1+scale)에 접는다)
    LayerNorm: d = x - mean(x),  rstd = 1/sqrt(mean(d^2) + eps),  xn = d * rstd
    RMSNorm:   d = x,            rstd = 1/sqrt(mean(x^2) + eps),  xn = x * rstd

x는 [D, T](특징이 partition 축, 토큰이 free 축), 통계는 토큰마다 128 partition x D/128 타일에 걸친 합이다. 합은 1 행렬과의
행렬곱으로 구한다(128행 모두에 열 합이 나와 브로드캐스트가 공짜다). 커널마다 다른 일정에 끼워 넣을 수 있게 단계 함수로
쪼개서 돌려준다.

기존 LayerNorm 변종을 인자로 그대로 재현한다(알고리즘을 하나로 합치지 않는다. 같은 인자면 고치기 전과 같은 명령열이다).
변종 셋과 쓰는 커널:

PhaseNorm  단계 [load, stats1, stats2, normalize](LN 덩어리 512토큰마다). 두 번 읽기(평균을 뺀 값을 제곱), 첫 블록은
           fp32 제곱을 fp32 행렬곱으로(first), 둘째 블록부터 VectorE가 특징 타일을 fp32로 미리 더해 bf16 hi+lo 두 조각만
           행렬곱(fold). 커널별 차이는 인자다.
    ffn_half_fm(ffn.py):            onezero_bf16=False, acc2_engine=None, rstd_mode="var_gpsimd", ones를 커널이 넘긴다
    attn_front_fm(attn_proj.py):    onezero_bf16=True, acc2_engine=vector(또는 gpsimd), rstd_mode="scalar"(기본) 또는
                                    "gpsimd", sum_on_pe, PSUM 링(_PsumAlloc), ones를 생성자가 만든다
    ffn_glu_fm(K3 ffn_glu.py, _norm_phases를 옮길 자리): ffn 변종 + x_bufs(x 덩어리 버퍼를 돌려 쓰기) + shift_sb=None
                                    (VectorE 한 명령 정규화 (d * s1p) * rstd). 옮긴 사본이 K3 묶음 전체에서 IR이 같다(K1-T7)
StageNorm  같은 산법을 더 잘게(load, presum, s1, sq, s2, rstd, norm) 쪼갠 판. x 버퍼가 블록 전체([P, D/128, tok_block])라
           LN 덩어리는 버퍼 안 오프셋으로 찾는다. 타일마다의 출력(변조와 쓰기)은 호출자 함수(emit)가 한다.
    ffn_half_fp8_fm(ffn_fp8.py):    FP8 쓰기와 보호 특징(hi/lo), 토큰 합(reduce)이 emit 안에 있다
StepNorm   단계 [("a"|"b", fn)]. 평균은 PSUM에서 SBUF(-mean, fp32)로 한 번 옮겨 bank를 곧바로 비우고, 평균 빼기는 VectorE
           덧셈이다. mode "pe"(합·제곱합 행렬곱) / "fold"(미리 더하기). rstd는 rstd()의 세 경로(lnexp, gpsimd, gpsimd_s).
    cross_half_fm(cross_half.py, 예전 _LN)

RMSNorm(kind="rms")은 세 변종 모두에 있다: 평균 합과 평균 빼기를 하지 않고 x 자체를 제곱해 더한다. 평균 뺀 값 보관
(keep_d)은 뜻이 없어 버퍼를 잡지 않는다(x가 곧 d다). 나머지(제곱합 경로, rstd 경로, 변조)는 같은 변종의 LayerNorm과 같다.

한 번에 E[x^2] - mean^2로 통계를 내는 변종(block_tail.py의 ln_onepass)은 block_tail_fm을 동결했으므로 여기 없다.
"""

import nki.isa as nisa
import nki.language as nl

P = 128            # partition 수
F_MOV = 512        # PSUM bank 하나의 fp32 원소 수 = LN 덩어리 최대 토큰 수

KINDS = ("layer", "rms")


def _eng(engine):
    """엔진 인자: None이면 넘기지 않는다(컴파일러가 고른다. 엔진을 명시하면 다른 명령이 된다)."""
    return {} if engine is None else {"engine": engine}


def segments(t_abs, n, tok_per_sample):
    """토큰 구간 [t_abs, t_abs+n)을 샘플 경계에서 자른다 -> [(구간 내 오프셋, 길이, 샘플)]."""
    segs = []
    off = 0
    while off < n:
        b = (t_abs + off) // tok_per_sample
        end = min(n, (b + 1) * tok_per_sample - t_abs)
        segs.append((off, end - off, b))
        off = end
    return segs


def col_sum(dst, parts, ones, onezero=False):
    """parts([P, n] 타일들)의 partition 방향 합을 dst(PSUM [P, n])의 128행 모두에 쓴다: 1 행렬과의 행렬곱 누산."""
    for k, part in enumerate(parts):
        nisa.nc_matmul(dst=dst, stationary=ones[0:P, 0:P], moving=part, accumulate=(k > 0),
                       is_stationary_onezero=onezero)


def rstd(dst, src, scale, eps, mode, tmp):
    """dst = (src * scale + eps)^(-1/2). src는 PSUM [P, n] fp32. ScalarE rsqrt는 쓰지 않는다(표 바꿈, cross_half.py 설명).

    mode "gpsimd":   VectorE가 src*scale+eps를 SBUF로 꺼내고 GpSimd rsqrt(1 ULP, [128, 512]에 약 2.2 us).
         "gpsimd_s": 같은데 꺼내기를 ScalarE copy(scale, bias)로(copy는 모든 표에 있다).
         "lnexp":    ScalarE ln, exp 두 명령(exp와 같은 표, 칩 최대 상대 오차 3.9e-6).
    VectorE에는 power가 없다: tensor_tensor(op=power)는 GpSimd로 내려가 [128, 512]에 68 us가 걸렸다.
    """
    if mode == "gpsimd":
        nisa.tensor_scalar(dst=tmp, data=src, op0=nl.multiply, operand0=scale, op1=nl.add, operand1=eps,
                           engine=nisa.engine.vector)
        nisa.tensor_scalar(dst=dst, data=tmp, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
    elif mode == "gpsimd_s":
        nisa.activation(dst=tmp, op=nl.copy, data=src, scale=scale, bias=eps)
        nisa.tensor_scalar(dst=dst, data=tmp, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
    else:
        assert mode == "lnexp", f"unknown rstd mode {mode}"
        nisa.activation(dst=tmp, op=nl.log, data=src, scale=scale, bias=eps)
        nisa.activation(dst=dst, op=nl.exp, data=tmp, scale=-0.5)


class AutoPsum:
    """PSUM bank 하나([P, 512] fp32)를 컴파일러 자동 할당으로 준다(take). attn_proj._PsumAlloc(banks=None)과 같다."""

    def take(self):
        return nl.ndarray((P, F_MOV), dtype=nl.float32, buffer=nl.psum)


# ---------------------------------------------------------------------------
# PhaseNorm: ffn_half_fm, attn_front_fm
# ---------------------------------------------------------------------------

class PhaseNorm:
    """특징 우선 정규화 + 변조. phases(hn, t0, tb, fold, first)는 블록 [t0, t0+tb)의 hn을 쓰는 단계 함수 목록이다(LN 덩어리
    마다 load, stats1, stats2, normalize). 다른 일 사이에 하나씩 끼워 넣을 수 있다.

    x_T [D, T] HBM bf16 또는 fp32. s1p_sb, shift_sb: SBUF [P, B, D/128] fp32(샘플별 (1+scale), shift).
        shift_sb가 None이면(shift 없음) 정규화를 VectorE 한 명령 (d * s1p) * rstd로 hn에 쓴다(ScalarE를 쓰지 않는다.
        샘플 구간마다 한 명령. LayerNorm이고 평균 뺀 값을 남기지 않으면 그 구간의 d를 다시 계산한다).
    ln_chunk: LN 덩어리 토큰 수(<= 512). keep_d: 평균 뺀 값(fp32)을 SBUF에 남긴다(fp32 x면 x 버퍼에 제자리로).
    x_bufs: x 덩어리(와 평균 뺀 값) 버퍼 수. 덩어리 ci가 버퍼 ci % x_bufs를 쓴다(둘이면 다음 덩어리 적재가 이번 덩어리
        처리와 겹친다. 블록 하나에 덩어리가 여럿일 때). 1이면 예전과 같은 명령열이다.
    x_split: x 덩어리를 DMA 몇 개로 나눠 싣는지. x_kw: x DMA의 발행 인자(dict).
    kind: "layer" | "rms".
    ones, ones32: bf16 / fp32 1 행렬. None이면 생성자가 만든다(x 버퍼보다 먼저 잡고 1로 채운다).
    onezero_bf16: bf16 1 행렬의 통계 행렬곱에 is_stationary_onezero를 켠다(fp32 1 행렬은 늘 켠다).
    acc2_engine: 미리 더하기에서 제곱 누적(tensor_tensor)을 낼 엔진(None이면 넘기지 않는다).
    rstd_mode: "var_gpsimd"(ffn: 분산을 VectorE로 꺼내고 GpSimd rsqrt) / "scalar"(attn_proj: ScalarE rsqrt 한 명령) /
        "gpsimd"(attn_proj: 분산 [P, n]을 꺼낸 뒤 GpSimd rsqrt).
    psum: take()로 통계 PSUM bank를 주는 객체(None이면 AutoPsum). sum_on_pe: fold에서도 x 합은 1 행렬곱 D/128번.
    """

    def __init__(self, x_T, D, T, tok_per_sample, eps, s1p_sb, shift_sb, ln_chunk, keep_d, x_split, x_kw=None,
                 kind="layer", ones=None, ones32=None, onezero_bf16=False, acc2_engine=None, rstd_mode="var_gpsimd",
                 psum=None, sum_on_pe=False, x_bufs=1):
        assert kind in KINDS, f"norm kind must be one of {KINDS}"
        assert x_bufs >= 1, "x_bufs must be >= 1"
        assert rstd_mode in ("var_gpsimd", "scalar", "gpsimd"), f"unknown rstd_mode {rstd_mode}"
        Dt = D // P
        self.x_T, self.D, self.T, self.Dt = x_T, D, T, Dt
        self.tps, self.eps = tok_per_sample, eps
        self.s1p_sb, self.shift_sb = s1p_sb, shift_sb
        self.c, self.split = ln_chunk, x_split
        self.kw = {} if x_kw is None else x_kw
        self.rms = kind == "rms"
        self.keep_d = keep_d and not self.rms
        self.onezero_bf16, self.acc2_engine, self.rstd_mode = onezero_bf16, acc2_engine, rstd_mode
        self.psum = psum if psum is not None else AutoPsum()
        self.sum_on_pe = sum_on_pe
        # 잔차는 bf16 또는 fp32. 통계 조각(hi/lo, bf16 제곱)과 1 행렬은 bf16이다. fp32 잔차를 바로 행렬곱할 때는
        # fp32 1 행렬을 쓴다(통계 행렬곱의 두 피연산자 dtype을 섞지 않는다).
        self.xdt, self.bf16, self.fp32 = x_T.dtype, nl.bfloat16, nl.float32
        assert self.xdt in (self.bf16, self.fp32), "x_T must be bf16 or fp32"
        self.x32 = self.xdt == self.fp32
        if ones is None:
            ones = nl.ndarray((P, P), dtype=self.bf16, buffer=nl.sbuf)
            nisa.memset(dst=ones, value=1.0)
        if ones32 is None:
            ones32 = nl.ndarray((P, P), dtype=self.fp32, buffer=nl.sbuf)
            nisa.memset(dst=ones32, value=1.0)
        self.ones, self.ones32 = ones, ones32
        # x 덩어리 버퍼를 모두 잡은 뒤 평균 뺀 값 버퍼를 잡는다(x_bufs=1이면 예전 순서 그대로).
        self.x_bufs = [nl.ndarray((P, Dt, ln_chunk), dtype=self.xdt, buffer=nl.sbuf) for _ in range(x_bufs)]
        if self.keep_d and self.x32:
            # fp32 잔차: 평균을 뺀 값을 x 덩어리에 제자리로 쓴다(x는 합을 낸 뒤 타일마다 한 번만 읽힌다)
            self.d_bufs = self.x_bufs
        elif self.keep_d:
            self.d_bufs = [nl.ndarray((P, Dt, ln_chunk), dtype=self.fp32, buffer=nl.sbuf) for _ in range(x_bufs)]
        else:
            self.d_bufs = None
        self.x_sb = self.x_bufs[0]
        self.d_sb = None if self.d_bufs is None else self.d_bufs[0]

    @staticmethod
    def sbuf_bytes(D, ln_chunk, keep_d, presum, x_bytes=2, kind="layer", x_bufs=1):
        """x 덩어리, 평균 뺀 값(둘 다 x_bufs벌), bf16 제곱(미리 더하기를 안 쓸 때), LN 임시값(fp32 8벌)의 partition당 바이트."""
        Dt = D // P
        keep_sep = keep_d and x_bytes != 4 and kind != "rms"
        return (x_bytes * Dt * ln_chunk + (4 * Dt * ln_chunk if keep_sep else 0)) * x_bufs \
            + (0 if presum else 2 * Dt * ln_chunk) + 8 * 4 * ln_chunk

    def _bf_onezero(self):
        return {"is_stationary_onezero": True} if self.onezero_bf16 else {}

    def _col_sum_bf16(self, dst_psum, parts, csz):
        for k, part in enumerate(parts):
            nisa.nc_matmul(dst=dst_psum[0:P, 0:csz], stationary=self.ones[0:P, 0:P], moving=part, accumulate=(k > 0),
                           **self._bf_onezero())

    def _col_sum_x(self, dst_psum, csz, x_sb):
        """x 타일 D/128개의 열 합(bf16 x: bf16 1 행렬, fp32 x: fp32 1 행렬과 fp32 행렬곱)."""
        if self.x32:
            for k in range(self.Dt):
                nisa.nc_matmul(dst=dst_psum[0:P, 0:csz], stationary=self.ones32[0:P, 0:P],
                               moving=x_sb[0:P, k, 0:csz], accumulate=(k > 0), is_stationary_onezero=True)
        else:
            self._col_sum_bf16(dst_psum, [x_sb[0:P, k, 0:csz] for k in range(self.Dt)], csz)

    def _d(self, k, s1, csz, x_sb, d_sb):
        """평균을 뺀 값 d_k = x_k - sum/D (fp32). RMSNorm이면 x 타일 그대로. x_sb, d_sb: 이 덩어리의 버퍼."""
        if self.rms:
            return x_sb[0:P, k, 0:self.c]
        c = self.c
        d = d_sb[0:P, k, 0:c] if self.keep_d else nl.ndarray((P, c), dtype=self.fp32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=d[0:P, 0:csz], data=s1[0:P, 0:csz], op0=nl.multiply, operand0=-1.0 / self.D,
                                  op1=nl.add, operand1=x_sb[0:P, k, 0:csz])
        return d

    def _d_span(self, k, s1, lo, hi, x_sb, d_sb):
        """토큰 [lo, hi)의 d_k AP(shift 없는 정규화가 샘플 구간마다 쓴다). 보관한 d나 x는 그 구간을 자르고, 보관하지
        않은 LayerNorm은 그 구간만 새 버퍼에 다시 계산한다."""
        if self.rms:
            return x_sb[0:P, k, lo:hi]
        if self.keep_d:
            return d_sb[0:P, k, lo:hi]
        d = nl.ndarray((P, self.c), dtype=self.fp32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=d[0:P, lo:hi], data=s1[0:P, lo:hi], op0=nl.multiply, operand0=-1.0 / self.D,
                                  op1=nl.add, operand1=x_sb[0:P, k, lo:hi])
        return d[0:P, lo:hi]

    def _hi_lo(self, acc, csz):
        """fp32 partition별 부분합을 bf16 hi + lo로 나눈다. 둘의 합은 fp32 값의 상위 약 16비트를 보존한다."""
        hi = nl.ndarray((P, self.c), dtype=self.bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=hi[0:P, 0:csz], src=acc[0:P, 0:csz])
        lo = nl.ndarray((P, self.c), dtype=self.bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=lo[0:P, 0:csz], data1=acc[0:P, 0:csz], data2=hi[0:P, 0:csz], op=nl.subtract)
        return [hi[0:P, 0:csz], lo[0:P, 0:csz]]

    def _rstd(self, s2, csz):
        c = self.c
        if self.rstd_mode == "var_gpsimd":
            var = nl.ndarray((P, c), dtype=self.fp32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=var[0:P, 0:csz], data=s2[0:P, 0:csz], op0=nl.multiply, operand0=1.0 / self.D,
                               op1=nl.add, operand1=self.eps)
            # ScalarE rsqrt는 오차가 4e4 ULP(약 0.5%)라 쓰지 않는다. GpSimd rsqrt는 1 ULP.
            r = nl.ndarray((P, c), dtype=self.fp32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=r[0:P, 0:csz], data=var[0:P, 0:csz], op0=nl.rsqrt, operand0=0.0,
                               engine=nisa.engine.gpsimd)
            return r
        r = nl.ndarray((P, c), dtype=self.fp32, buffer=nl.sbuf)
        dst = r[0:P, 0:csz]
        if self.rstd_mode == "scalar":
            # ScalarE rsqrt: 문서의 오차(4e4 ULP)는 전 범위 최악값이고 1e-4..1e7 입력에서 칩 최대 상대 오차는 4.6e-7이다.
            nisa.activation(dst=dst, op=nl.rsqrt, data=s2[0:P, 0:csz], scale=1.0 / self.D, bias=self.eps)
        else:
            var = nl.ndarray(tuple(dst.shape), dtype=self.fp32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=var, data=s2[0:P, 0:csz], op0=nl.multiply, operand0=1.0 / self.D, op1=nl.add,
                               operand1=self.eps)
            nisa.tensor_scalar(dst=dst, data=var, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
        return r

    def phases(self, hn_sb, t0, tb, fold=False, first=False):
        """블록 [t0, t0+tb)의 정규화+변조를 hn_sb([P, D/128, >=tb] bf16)에 쓰는 단계 함수 목록.

        fold: 둘째 블록부터의 미리 더하기(통계 행렬곱 2번). first: 첫 블록(제곱합을 fp32 행렬곱으로). 둘 다 아니면 bf16
        제곱을 bf16 행렬곱으로 더한다.
        """
        Dt, c, fp32 = self.Dt, self.c, self.fp32
        out = []
        for ci, c0 in enumerate(range(0, tb, c)):
            csz = min(c, tb - c0)
            st = {}
            # 이 덩어리의 x(와 평균 뺀 값) 버퍼. 닫힘 함수에는 기본 인자로 묶는다(덩어리마다 다른 버퍼).
            xb = self.x_bufs[ci % len(self.x_bufs)]
            db = None if self.d_bufs is None else self.d_bufs[ci % len(self.d_bufs)]

            def load(c0=c0, csz=csz, xb=xb):
                ns = max(1, min(self.split, Dt))
                for g in range(ns):
                    k0, k1 = (Dt * g) // ns, (Dt * (g + 1)) // ns
                    nisa.dma_copy(dst=xb[0:P, k0:k1, 0:csz],
                                  src=self.x_T.ap(pattern=[[self.T, P], [P * self.T, k1 - k0], [1, csz]],
                                                  offset=k0 * P * self.T + t0 + c0), **self.kw)

            def stats1(c0=c0, csz=csz, st=st, xb=xb, db=db):
                s1 = None
                if not self.rms:
                    # 열 합: 1 행렬과 곱하면 128개 행 모두에 sum_d x[d, t]가 나온다(브로드캐스트 포함).
                    s1 = self.psum.take()
                    if fold and Dt > 1 and not self.sum_on_pe:
                        acc = nl.ndarray((P, c), dtype=fp32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=acc[0:P, 0:csz], data1=xb[0:P, 0, 0:csz],
                                           data2=xb[0:P, 1, 0:csz], op=nl.add)
                        for k in range(2, Dt):
                            nisa.tensor_tensor(dst=acc[0:P, 0:csz], data1=acc[0:P, 0:csz],
                                               data2=xb[0:P, k, 0:csz], op=nl.add)
                        self._col_sum_bf16(s1, self._hi_lo(acc, csz), csz)
                    else:
                        self._col_sum_x(s1, csz, xb)
                st["s1"] = s1
                if fold and Dt > 1:
                    # 제곱합도 VectorE에서 fp32로 먼저 더한다. 제곱은 ScalarE가 fp32로 낸다.
                    acc2 = nl.ndarray((P, c), dtype=fp32, buffer=nl.sbuf)
                    for k in range(Dt):
                        d = self._d(k, s1, csz, xb, db)
                        if k == 0:
                            nisa.activation(dst=acc2[0:P, 0:csz], op=nl.square, data=d[0:P, 0:csz])
                        else:
                            sq = nl.ndarray((P, c), dtype=fp32, buffer=nl.sbuf)
                            nisa.activation(dst=sq[0:P, 0:csz], op=nl.square, data=d[0:P, 0:csz])
                            nisa.tensor_tensor(dst=acc2[0:P, 0:csz], data1=acc2[0:P, 0:csz], data2=sq[0:P, 0:csz],
                                               op=nl.add, **_eng(self.acc2_engine))
                    st["sq"] = self._hi_lo(acc2, csz)
                    return
                if first:
                    # 분산은 큰 채널 몇 개가 거의 다 정한다. 그 제곱을 bf16으로 반올림하면 토큰별 분산이 최대 0.27%
                    # 틀린다(실제 활성값). 첫 블록은 Tensor Engine이 놀고 있으므로 fp32 제곱을 fp32 행렬곱으로 더한다.
                    s2 = self.psum.take()
                    for k in range(Dt):
                        d = self._d(k, s1, csz, xb, db)
                        sq = nl.ndarray((P, c), dtype=fp32, buffer=nl.sbuf)
                        nisa.activation(dst=sq[0:P, 0:csz], op=nl.square, data=d[0:P, 0:csz])
                        nisa.nc_matmul(dst=s2[0:P, 0:csz], stationary=self.ones32[0:P, 0:P], moving=sq[0:P, 0:csz],
                                       accumulate=(k > 0), is_stationary_onezero=True)
                    st["s2"] = s2
                    return
                sq_all = nl.ndarray((P, Dt, c), dtype=self.bf16, buffer=nl.sbuf)
                for k in range(Dt):
                    d = self._d(k, s1, csz, xb, db)
                    nisa.activation(dst=sq_all[0:P, k, 0:csz], op=nl.square, data=d[0:P, 0:csz])
                st["sq"] = [sq_all[0:P, k, 0:csz] for k in range(Dt)]

            def stats2(c0=c0, csz=csz, st=st):
                if "s2" in st:
                    return
                s2 = self.psum.take()
                self._col_sum_bf16(s2, st["sq"], csz)
                st["s2"] = s2

            def normalize(c0=c0, csz=csz, st=st, xb=xb, db=db):
                s1, s2 = st["s1"], st["s2"]
                r = self._rstd(s2, csz)
                segs = segments(t0 + c0, csz, self.tps)
                for k in range(Dt):
                    if self.shift_sb is None:
                        # shift가 없으면 VectorE 한 명령: hn = (d * s1p) * rstd (ScalarE를 쓰지 않는다)
                        for off, n, b in segs:
                            nisa.scalar_tensor_tensor(dst=hn_sb[0:P, k, c0 + off:c0 + off + n],
                                                      data=self._d_span(k, s1, off, off + n, xb, db),
                                                      op0=nl.multiply, operand0=self.s1p_sb[0:P, b, k:k + 1],
                                                      op1=nl.multiply, operand1=r[0:P, off:off + n])
                        continue
                    # 평균을 뺀 값은 fp32로 쓴다. bf16으로 저장하면 반올림이 한 번 더 생긴다.
                    d = db[0:P, k, 0:c] if self.keep_d else self._d(k, s1, csz, xb, db)
                    xn = nl.ndarray((P, c), dtype=fp32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=xn[0:P, 0:csz], data1=d[0:P, 0:csz], data2=r[0:P, 0:csz], op=nl.multiply)
                    for off, n, b in segs:
                        nisa.activation(dst=hn_sb[0:P, k, c0 + off:c0 + off + n], op=nl.copy, data=xn[0:P, off:off + n],
                                        scale=self.s1p_sb[0:P, b, k:k + 1], bias=self.shift_sb[0:P, b, k:k + 1])

            out += [load, stats1, stats2, normalize]
        return out


# ---------------------------------------------------------------------------
# StageNorm: ffn_half_fp8_fm
# ---------------------------------------------------------------------------

STAGES = ("load", "presum", "s1", "sq", "s2", "rstd", "norm")


class StageNorm:
    """PhaseNorm(ffn 변종)과 같은 산법을 더 잘게 쪼갠 판. x 버퍼가 블록 전체 [P, D/128, tb_max]다.

    steps(t0, tb, emit, fold, first, n_load, dma) -> LN 덩어리마다 {단계: [일, ...]}. 단계는 STAGES.
    emit(k, xn, c0, csz): 특징 타일 k의 정규화 값 xn(SBUF [P, >=csz] fp32, 덩어리 시작 c0)을 받아 변조와 쓰기를 한다.
    ones, ones32: 커널이 만든 1 행렬. kind: "layer" | "rms". keep_d: 평균 뺀 값 보관 [P, D/128, ln_chunk] fp32.
    """

    def __init__(self, x_T, D, T, eps, ln_chunk, keep_d, tb_max, ones, ones32, kind="layer"):
        assert kind in KINDS, f"norm kind must be one of {KINDS}"
        Dt = D // P
        self.x_T, self.D, self.T, self.Dt, self.eps = x_T, D, T, Dt, eps
        self.c = ln_chunk
        self.rms = kind == "rms"
        self.keep_d = keep_d and not self.rms
        self.ones, self.ones32 = ones, ones32
        self.xdt, self.bf16, self.fp32 = x_T.dtype, nl.bfloat16, nl.float32
        self.x32 = self.xdt == self.fp32
        self.inv_d = 1.0 / D
        self.x_sb = nl.ndarray((P, Dt, tb_max), dtype=self.xdt, buffer=nl.sbuf)  # 블록 전체(다음 블록 것을 미리 싣는다)
        self.d_sb = nl.ndarray((P, Dt, ln_chunk), dtype=self.fp32, buffer=nl.sbuf) if self.keep_d else None

    def _col_sum(self, dst_psum, parts, csz):
        for k, part in enumerate(parts):
            nisa.nc_matmul(dst=dst_psum[0:P, 0:csz], stationary=self.ones[0:P, 0:P], moving=part, accumulate=(k > 0))

    def _hi_lo(self, acc, csz):
        hi = nl.ndarray((P, self.c), dtype=self.bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=hi[0:P, 0:csz], src=acc[0:P, 0:csz])
        lo = nl.ndarray((P, self.c), dtype=self.bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=lo[0:P, 0:csz], data1=acc[0:P, 0:csz], data2=hi[0:P, 0:csz], op=nl.subtract)
        return [hi[0:P, 0:csz], lo[0:P, 0:csz]]

    def _d(self, k, s1, csz, c0):
        """특징 타일 k에서 토큰 평균을 뺀 값(fp32). RMSNorm이면 x 타일 그대로([P, csz]: 이 LN 덩어리의 토큰만. x 버퍼는
        블록 전체라 덩어리 끝을 ln_chunk로 자르면 블록이 512의 배수가 아닐 때 버퍼 밖으로 나간다)."""
        if self.rms:
            return self.x_sb[0:P, k, c0:c0 + csz]
        if self.keep_d:
            d = self.d_sb[0:P, k, 0:self.c]
        else:
            d = nl.ndarray((P, self.c), dtype=self.fp32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=d[0:P, 0:csz], data=s1[0:P, 0:csz], op0=nl.multiply,
                                  operand0=-self.inv_d, op1=nl.add, operand1=self.x_sb[0:P, k, c0:c0 + csz])
        return d

    def steps(self, t0, tb, emit, fold=False, first=False, n_load=4, dma_kw=None):
        """블록 [t0, t0+tb)의 정규화를 단계별 작은 일로 나눈다. 같은 단계 안의 일은 프로그램 순서대로 낸다. 덩어리는
        차례대로만 쓴다(d_sb를 같이 쓰므로 덩어리 사이에 단계를 섞으면 안 된다)."""
        Dt, fp32, bf16 = self.Dt, self.fp32, self.bf16
        kw = {} if dma_kw is None else dma_kw
        x_sb, x_T, T = self.x_sb, self.x_T, self.T
        chunks = []
        for c0 in range(0, tb, self.c):
            csz = min(self.c, tb - c0)
            st = {}
            S = {k: [] for k in STAGES}
            ns = max(1, min(n_load, Dt))
            for g in range(ns):
                k0, k1 = (Dt * g) // ns, (Dt * (g + 1)) // ns

                def load(k0=k0, k1=k1, c0=c0, csz=csz):
                    nisa.dma_copy(dst=x_sb[0:P, k0:k1, c0:c0 + csz],
                                  src=x_T.ap(pattern=[[T, P], [P * T, k1 - k0], [1, csz]],
                                             offset=k0 * P * T + t0 + c0), **kw)
                S["load"].append(load)

            def xk(k, c0=c0, csz=csz):
                return x_sb[0:P, k, c0:c0 + csz]

            use_fold = fold and Dt > 1
            if use_fold and not self.rms:
                # VectorE가 특징 타일을 fp32로 먼저 더하고 bf16 hi + lo 두 조각만 행렬곱한다(통계당 행렬곱 2번).
                for k in range(1, Dt):
                    def presum(k=k, csz=csz, st=st, xk=xk):
                        if k == 1:
                            st["acc"] = nl.ndarray((P, self.c), dtype=fp32, buffer=nl.sbuf)
                            nisa.tensor_tensor(dst=st["acc"][0:P, 0:csz], data1=xk(0), data2=xk(1), op=nl.add)
                        else:
                            nisa.tensor_tensor(dst=st["acc"][0:P, 0:csz], data1=st["acc"][0:P, 0:csz],
                                               data2=xk(k), op=nl.add)
                        if k == Dt - 1:
                            st["s1_parts"] = self._hi_lo(st["acc"], csz)
                    S["presum"].append(presum)

            def s1_mm(csz=csz, st=st, xk=xk, use_fold=use_fold):
                if self.rms:
                    st["s1"] = None
                    return
                s1 = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.psum)
                if use_fold or not self.x32:
                    self._col_sum(s1, st["s1_parts"] if use_fold else [xk(k) for k in range(Dt)], csz)
                else:
                    # fp32 잔차를 접지 않고 바로 더한다(첫 블록): fp32 행렬곱, stationary는 1 행렬
                    for k in range(Dt):
                        nisa.nc_matmul(dst=s1[0:P, 0:csz], stationary=self.ones32[0:P, 0:P], moving=xk(k),
                                       accumulate=(k > 0), is_stationary_onezero=True)
                st["s1"] = s1
            S["s1"].append(s1_mm)

            for k in range(Dt):
                def sq(k=k, csz=csz, st=st, c0=c0, use_fold=use_fold):
                    d = self._d(k, st["s1"], csz, c0)
                    if use_fold:
                        if k == 0:
                            st["acc2"] = nl.ndarray((P, self.c), dtype=fp32, buffer=nl.sbuf)
                            nisa.activation(dst=st["acc2"][0:P, 0:csz], op=nl.square, data=d[0:P, 0:csz])
                        else:
                            t = nl.ndarray((P, self.c), dtype=fp32, buffer=nl.sbuf)
                            nisa.activation(dst=t[0:P, 0:csz], op=nl.square, data=d[0:P, 0:csz])
                            nisa.tensor_tensor(dst=st["acc2"][0:P, 0:csz], data1=st["acc2"][0:P, 0:csz],
                                               data2=t[0:P, 0:csz], op=nl.add)
                        if k == Dt - 1:
                            st["sq_parts"] = self._hi_lo(st["acc2"], csz)
                    elif first:
                        # 첫 블록은 Tensor Engine이 놀고 있으므로 fp32 제곱을 fp32 행렬곱으로 바로 더한다(ffn.py 참고).
                        if k == 0:
                            st["s2"] = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.psum)
                        t = nl.ndarray((P, self.c), dtype=fp32, buffer=nl.sbuf)
                        nisa.activation(dst=t[0:P, 0:csz], op=nl.square, data=d[0:P, 0:csz])
                        nisa.nc_matmul(dst=st["s2"][0:P, 0:csz], stationary=self.ones32[0:P, 0:P], moving=t[0:P, 0:csz],
                                       accumulate=(k > 0), is_stationary_onezero=True)
                    else:
                        if k == 0:
                            st["sq_all"] = nl.ndarray((P, Dt, self.c), dtype=bf16, buffer=nl.sbuf)
                        nisa.activation(dst=st["sq_all"][0:P, k, 0:csz], op=nl.square, data=d[0:P, 0:csz])
                        if k == Dt - 1:
                            st["sq_parts"] = [st["sq_all"][0:P, kk, 0:csz] for kk in range(Dt)]
                S["sq"].append(sq)

            def s2_mm(csz=csz, st=st):
                if "s2" in st:
                    return
                st["s2"] = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.psum)
                self._col_sum(st["s2"], st["sq_parts"], csz)
            S["s2"].append(s2_mm)

            def rstd_f(csz=csz, st=st):
                var = nl.ndarray((P, self.c), dtype=fp32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=var[0:P, 0:csz], data=st["s2"][0:P, 0:csz], op0=nl.multiply,
                                   operand0=self.inv_d, op1=nl.add, operand1=self.eps)
                # ScalarE rsqrt는 오차가 4e4 ULP라 쓰지 않는다. GpSimd rsqrt는 1 ULP.
                st["rstd"] = nl.ndarray((P, self.c), dtype=fp32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=st["rstd"][0:P, 0:csz], data=var[0:P, 0:csz], op0=nl.rsqrt, operand0=0.0,
                                   engine=nisa.engine.gpsimd)
            S["rstd"].append(rstd_f)

            for k in range(Dt):
                def norm(k=k, c0=c0, csz=csz, st=st):
                    d = self.d_sb[0:P, k, 0:self.c] if self.keep_d else self._d(k, st["s1"], csz, c0)
                    xn = nl.ndarray((P, self.c), dtype=fp32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=xn[0:P, 0:csz], data1=d[0:P, 0:csz], data2=st["rstd"][0:P, 0:csz],
                                       op=nl.multiply)
                    emit(k, xn, c0, csz)
                S["norm"].append(norm)
            chunks.append(S)
        return chunks


# ---------------------------------------------------------------------------
# StepNorm: cross_half_fm
# ---------------------------------------------------------------------------

class StepNorm:
    """특징 우선 정규화 + 변조, cross_half_fm의 단계 함수 판.

    평균은 PSUM에서 SBUF(-mean, fp32)로 한 번 옮겨 PSUM bank를 곧바로 비운다. 분산은 평균을 뺀 값의 제곱합(fp32)이다.
    mode "pe": 합을 1 행렬 행렬곱으로(제곱합은 fp32 행렬곱). Tensor Engine이 노는 첫 블록용.
    mode "fold": VectorE가 특징 타일을 fp32로 먼저 더하고 hi+lo 두 조각만 행렬곱한다(통계당 2번).
        sum_pe=True면 x 합만 1 행렬 행렬곱(D/128번, bf16 x라 정확하다)으로 해 VectorE 일을 줄인다.
    steps()는 [(종류, fn)]을 돌려준다. "a"는 x 합과 평균 뺀 값(ScalarE를 안 쓴다), "b"는 제곱합부터 정규화까지다.
    kind "rms": x 합, -mean, 평균 빼기를 하지 않고 x를 제곱해 더한다(나머지 단계 구성은 같다).
    """

    def __init__(self, x_T, L, eps, s1p_sb, shift_sb, tbm, keep_d, x_split, ones, ones32, ln_ps,
                 rstd_mode, x_dma=None, sum_pe=False, dma_kw=None, kind="layer"):
        """ln_ps(n) -> PSUM [P, n] fp32 보기(통계를 쌓을 bank). steps()에서 블록마다 바꿀 수 있다.
        dma_kw(mode) -> DMA 발행 인자(dict). 커널의 _dma_kw를 넘긴다."""
        assert kind in KINDS, f"norm kind must be one of {KINDS}"
        D, T = x_T.shape
        self.x_T, self.D, self.T, self.Dt, self.L, self.eps = x_T, D, T, D // P, L, eps
        self.s1p_sb, self.shift_sb = s1p_sb, shift_sb
        self.rms = kind == "rms"
        self.keep_d, self.split = keep_d and not self.rms, x_split
        self.ones, self.ones32, self.ps = ones, ones32, ln_ps
        self.rstd_mode, self.sum_pe = rstd_mode, sum_pe
        self.dma_kw = dma_kw
        self.dma = dma_kw(x_dma)
        # 잔차 x는 bf16 또는 fp32. 통계 조각(hi/lo)과 1 행렬은 bf16이다. fp32 x를 바로 행렬곱하는 합(mode "pe",
        # sum_pe)은 fp32 1 행렬로 한다(통계 행렬곱의 두 피연산자 dtype을 섞지 않는다).
        bf16, fp32 = nl.bfloat16, nl.float32
        self.xdt = x_T.dtype
        assert self.xdt in (bf16, fp32), "x_T must be bf16 or fp32"
        self.x32 = self.xdt == fp32
        self.bf16, self.fp32, self.tbm = bf16, fp32, tbm
        self.x_sb = nl.ndarray((P, self.Dt, tbm), dtype=self.xdt, buffer=nl.sbuf)
        # fp32 x면 평균 뺀 값(fp32)을 x 버퍼에 제자리로 쓴다(inplace). x는 합과 평균 빼기에서 타일마다 한 번만
        # 읽히므로 값은 같고 SBUF는 bf16 x + fp32 d보다 16 KiB 적다. 대신 다음 블록의 x는 이 블록의 정규화가
        # 그 타일을 읽은 뒤에야 실을 수 있다(커널의 일정이 맞춘다). RMSNorm은 정규화 단계까지 x를 읽으므로 호출자는
        # 평균 뺀 값 보관을 끈 LayerNorm처럼 다룬다(keep_d=False: 다음 블록의 x를 "a" 단계 뒤에 앞당겨 싣지 않는다).
        self.inplace = self.keep_d and self.x32
        if self.inplace:
            self.d_sb = self.x_sb
        else:
            self.d_sb = nl.ndarray((P, self.Dt, tbm), dtype=fp32, buffer=nl.sbuf) if self.keep_d else None
        self.negmu = nl.ndarray((P, tbm), dtype=fp32, buffer=nl.sbuf)
        self.acc = nl.ndarray((P, tbm), dtype=fp32, buffer=nl.sbuf)
        self.acc2 = nl.ndarray((P, tbm), dtype=fp32, buffer=nl.sbuf)
        self.rstd = nl.ndarray((P, tbm), dtype=fp32, buffer=nl.sbuf)
        self.var = nl.ndarray((P, tbm), dtype=fp32, buffer=nl.sbuf)
        self.hl = nl.ndarray((P, 4, tbm), dtype=bf16, buffer=nl.sbuf)

    def _hi_lo(self, src, i0, tb):
        """fp32 [P, tb] -> bf16 hi, lo (hi + lo가 fp32 값의 상위 약 16비트를 보존한다)."""
        hi, lo = self.hl[0:P, i0, 0:tb], self.hl[0:P, i0 + 1, 0:tb]
        nisa.tensor_copy(dst=hi, src=src[0:P, 0:tb], engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=lo, data1=src[0:P, 0:tb], data2=hi, op=nl.subtract, engine=nisa.engine.vector)
        return [hi, lo]

    def _col_sum(self, ps, parts, tb, ones, onezero=False):
        for k, part in enumerate(parts):
            nisa.nc_matmul(dst=ps, stationary=ones[0:P, 0:P], moving=part, accumulate=(k > 0),
                           is_stationary_onezero=onezero)

    def _x_sum(self, ps, tb):
        """x 타일 D/128개의 열 합을 1 행렬 행렬곱으로(bf16 x: bf16 행렬곱, fp32 x: fp32 행렬곱, bf16의 1/4 속도)."""
        parts = [self.x_sb[0:P, k, 0:tb] for k in range(self.Dt)]
        if self.x32:
            self._col_sum(ps, parts, tb, self.ones32, onezero=True)
        else:
            self._col_sum(ps, parts, tb, self.ones)

    def _d(self, k, tb, keep):
        """d_k = x_k - mean (fp32). keep이면 d_sb에 남긴다. RMSNorm이면 x 타일 그대로."""
        if self.rms:
            return self.x_sb[0:P, k, 0:tb]
        d = self.d_sb[0:P, k, 0:tb] if keep else nl.ndarray((P, self.tbm), dtype=self.fp32,
                                                            buffer=nl.sbuf)[0:P, 0:tb]
        nisa.tensor_tensor(dst=d, data1=self.x_sb[0:P, k, 0:tb], data2=self.negmu[0:P, 0:tb], op=nl.add,
                           engine=nisa.engine.vector)
        return d

    def steps(self, hn, t0, tb, mode, ps=None, load_dma=None, affine="scalar"):
        """ps: 통계 PSUM 보기 함수(None이면 생성자의 것). 다른 사용자와 같이 쓰는 bank면 쓰기와 읽기를 한 단계에
        묶어 내므로 사이에 다른 사용자가 끼지 않는다. "pe"의 제곱합 누산은 여러 단계에 걸치므로, 같이 쓰는 bank에서는
        한 단계(stats2)로 묶고, 혼자 쓰는 bank(ps를 준 경우)에서는 타일마다 나눈다."""
        Dt, fp32 = self.Dt, self.fp32
        if Dt < 2:
            mode = "pe"
        own = ps is not None
        # load_dma: x 적재 DMA들이 돌아가며 쓸 경로 목록(None이면 생성자의 것 하나). affine: 변조(scale, shift)를
        # 할 엔진. "scalar"는 ScalarE activation 한 명령, "alt"는 타일마다 ScalarE와 VectorE를 번갈아(첫 블록처럼
        # 두 엔진이 다 이 LN만 기다릴 때 사슬을 줄인다).
        load_kw = [self.dma] if load_dma is None else [self.dma_kw(m) for m in load_dma]
        ps = (ps or self.ps)(tb)
        out = []

        ns = max(1, min(self.split, Dt))
        parts = []
        for g in range(ns):
            def part(g=g):
                k0, k1 = (Dt * g) // ns, (Dt * (g + 1)) // ns
                nisa.dma_copy(dst=self.x_sb[0:P, k0:k1, 0:tb],
                              src=self.x_T.ap(pattern=[[self.T, P], [P * self.T, k1 - k0], [1, tb]],
                                              offset=k0 * P * self.T + t0), **load_kw[g % len(load_kw)])
            parts.append(part)

        def load():
            for f in parts:
                f()
        load.parts = parts                   # 조각별로 다른 슬롯에 펼칠 수 있게(가중치 DMA 사이에 끼운다)
        out.append(("a", load))

        def mu():
            nisa.tensor_scalar(dst=self.negmu[0:P, 0:tb], data=ps, op0=nl.multiply,
                               operand0=-1.0 / self.D, engine=nisa.engine.vector)

        def rstd_():
            rstd(self.rstd[0:P, 0:tb], ps, 1.0 / self.D, self.eps, self.rstd_mode, self.var[0:P, 0:tb])

        if mode == "pe":
            if not self.rms:
                def s1():
                    self._x_sum(ps, tb)
                    mu()
                out.append(("a", s1))

            sqp = {}

            def dsq_v(k):
                d = self._d(k, tb, self.keep_d)
                sq = nl.ndarray((P, self.tbm), dtype=fp32, buffer=nl.sbuf)
                nisa.activation(dst=sq[0:P, 0:tb], op=nl.square, data=d)
                sqp[k] = sq

            def dsq_t(k):
                # 분산은 큰 채널 몇 개가 정한다. fp32 제곱을 fp32 행렬곱으로 더한다(bf16이면 0.27%까지 틀린다).
                nisa.nc_matmul(dst=ps, stationary=self.ones32[0:P, 0:P], moving=sqp.pop(k)[0:P, 0:tb],
                               accumulate=(k > 0), is_stationary_onezero=True)

            def dsq(k):
                dsq_v(k)
                dsq_t(k)
            if own:
                # 행렬곱 k는 VectorE/ScalarE의 타일 k+1 일 뒤에 둔다(Tensor Engine이 제곱을 기다리지 않게)
                seq = []
                for k in range(Dt):
                    seq.append(("a", lambda k=k: dsq_v(k)))
                    if k >= 1:
                        seq.append(("a", lambda k=k: dsq_t(k - 1)))
                seq.append(("a", lambda: dsq_t(Dt - 1)))
                out += seq
            else:
                def stats2():
                    for k in range(Dt):
                        dsq(k)
                    rstd_()
                out.append(("b", stats2))
        else:
            if self.rms:
                pass
            elif self.sum_pe:
                def s1():
                    self._x_sum(ps, tb)
                    mu()
                out.append(("a", s1))
            else:
                def presum(k):
                    if k == 1:
                        nisa.tensor_tensor(dst=self.acc[0:P, 0:tb], data1=self.x_sb[0:P, 0, 0:tb],
                                           data2=self.x_sb[0:P, 1, 0:tb], op=nl.add, engine=nisa.engine.vector)
                    else:
                        nisa.tensor_tensor(dst=self.acc[0:P, 0:tb], data1=self.acc[0:P, 0:tb],
                                           data2=self.x_sb[0:P, k, 0:tb], op=nl.add, engine=nisa.engine.vector)
                out += [("a", lambda k=k: presum(k)) for k in range(1, Dt)]

                hl1 = {}

                def s1_prep():
                    hl1["v"] = self._hi_lo(self.acc, 0, tb)

                def s1():
                    self._col_sum(ps, hl1.pop("v"), tb, self.ones)
                    mu()
                out += [("a", s1_prep), ("a", s1)]
            if self.keep_d:
                out += [("a", lambda k=k: self._d(k, tb, True)) for k in range(Dt)]
            sqs = {}

            def add(k):
                if k == 0:
                    return
                nisa.tensor_tensor(dst=self.acc2[0:P, 0:tb], data1=self.acc2[0:P, 0:tb], data2=sqs.pop(k)[0:P, 0:tb],
                                   op=nl.add, engine=nisa.engine.vector)

            def sq(k):
                # ScalarE 제곱 k, VectorE는 한 타일 늦게 누적한다(제곱을 기다리는 일이 VectorE 큐 앞을 막지 않게).
                d = self.d_sb[0:P, k, 0:tb] if self.keep_d else self._d(k, tb, False)
                if k == 0:
                    nisa.activation(dst=self.acc2[0:P, 0:tb], op=nl.square, data=d)
                else:
                    t_ = nl.ndarray((P, self.tbm), dtype=fp32, buffer=nl.sbuf)
                    nisa.activation(dst=t_[0:P, 0:tb], op=nl.square, data=d)
                    sqs[k] = t_
                if k >= 2:
                    add(k - 1)
                if k == Dt - 1 and k >= 1:
                    add(k)
            out += [("b", lambda k=k: sq(k)) for k in range(Dt)]

            hl2 = {}

            def s2_prep():
                hl2["v"] = self._hi_lo(self.acc2, 2, tb)

            def s2():
                # 제곱합 행렬곱과 그 rstd를 한 단계로: misc bank는 RMS 제곱합과 같이 쓰므로 쓰기와 읽기 사이에 다른
                # 사용자가 끼면 안 된다. (hi/lo는 앞 단계에서 미리 만든다: Tensor Engine이 VectorE를 기다리지 않게.)
                self._col_sum(ps, hl2.pop("v"), tb, self.ones)
                rstd_()
            out += [("b", s2_prep), ("b", s2)]
        if mode == "pe" and own:
            out.append(("b", rstd_))
        segs = segments(t0, tb, self.L)

        def norm(k):
            d = self.d_sb[0:P, k, 0:tb] if self.keep_d else self._d(k, tb, False)
            xn = nl.ndarray((P, self.tbm), dtype=fp32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=xn[0:P, 0:tb], data1=d, data2=self.rstd[0:P, 0:tb], op=nl.multiply,
                               engine=nisa.engine.vector)
            for off, n, b in segs:
                if affine == "alt" and k % 2 == 1:
                    nisa.tensor_scalar(dst=hn[0:P, k, off:off + n], data=xn[0:P, off:off + n], op0=nl.multiply,
                                       operand0=self.s1p_sb[0:P, b, k:k + 1], op1=nl.add,
                                       operand1=self.shift_sb[0:P, b, k:k + 1], engine=nisa.engine.vector)
                else:
                    nisa.activation(dst=hn[0:P, k, off:off + n], op=nl.copy, data=xn[0:P, off:off + n],
                                    scale=self.s1p_sb[0:P, b, k:k + 1], bias=self.shift_sb[0:P, b, k:k + 1])
        out += [("b", lambda k=k: norm(k)) for k in range(Dt)]
        return out
