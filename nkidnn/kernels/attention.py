"""특징 우선(feature-major) 배치의 scaled-dot-product 어텐션 커널.

    o_T[h*dh + d, q] = sum_k softmax_k(scale * q_h[:, q] . k_h[:, k]) v_h[k, d]

입출력 배치(HBM, bf16):
    q_T [G*dh, Tq]   head g의 query가 행 [g*dh, (g+1)*dh)에 있다(gemm_fm 출력 그대로).
    k_T [G*dh, Tk]   key도 같은 배치.
    v   [Tk, G*dh]   value만 토큰 우선이다(v_layout="token"). key가 partition에 와야
                     두 번째 행렬곱의 수축축이 되기 때문이다. gemm으로 같은 비용에 만들 수 있다.
                     v_layout="feature"면 [G*dh, Tk]를 받아 DMA 전치로 들여온다.
    o_T [G*dh, Tq]   출력은 다시 특징 우선이라 출력 projection(gemm_fm)이 그대로 읽는다.
G는 head 수다. 배치 B는 head 축에 접어 G = B*H로 넘긴다([B, H*dh, T]가 연속이면 메모리가 같다).
dh <= 128, Tq, Tk >= 1 아무 값.

계산 순서(head 하나, query 블록 512개, key 타일 128개씩):
    MM1  S^T[k, q] = K^T Q       stationary=k_T 타일[dh, 128 key], moving=q_T[dh, 512 query]
                                 -> key가 partition, query가 free인 점수 타일(PSUM fp32)
    exp  P^T = exp(scale*S^T - C) Scalar Engine이 PSUM에서 바로 읽어 bf16 SBUF로 쓴다.
                                 key 타일 둘을 한 명령으로 처리해 명령당 고정 비용을 나눈다.
    MM2  O_aug[q, :] += P^T[k, q]^T [V | 1][k, :]
                                 stationary=P^T[128 key, 128 query], moving=[V|1][128 key, dh+1]
                                 마지막 열이 분모 sum_k P다. P 전치도, 별도의 합 계산도 필요 없다.
    끝   O_aug를 SBUF로 비우고(Vector) O = O_aug[:, :dh] * (1/O_aug[:, dh]) -> 전치(DMA, 꼬리는
         Tensor Engine) -> o_T

Scalar Engine(exp, 1.2 GHz x 128 lane)과 Tensor Engine(두 행렬곱)의 일이 거의 같아서 둘 다 거의
쉬지 않게 하는 것이 목표다. Vector Engine은 unit 경계의 정리만 한다.

최대값 빼기 대신 상수 C(score_max)를 뺀다. query별 최대값은 이 배치에서 partition 방향 축소라
비싸기 때문이다. 결과는 C와 무관하고, 모든 query에서 max_k(scale*s) - C 가 fp32/bf16 지수
범위 안(대략 [-75, 75])이면 정확도도 변하지 않는다. QK 정규화가 있는 모델은 가중치로 상한을
구한다(qk_norm_score_bound). 상한이 너무 커서 이 창을 보장하지 못하면 score_max=None으로
일반 경로를 쓴다(query마다 코시-슈바르츠 상한을 커널 안에서 구해 뺀다).

LNC=2면 (head, query 블록) 단위를 두 물리 코어가 반씩 나눈다.
"""

import math

import nki
import nki.isa as nisa
import nki.language as nl


def _cdiv(a, b):
    return (a + b - 1) // b


class AttentionShape:
    """커널 전체가 공유하는 타일 크기. 숫자는 하드웨어 상수에서 읽는다."""

    def __init__(self, dh, tk, q_block, kgroup=2):
        self.P = nl.tile_size.pmax                       # partition 수, key 타일 크기
        self.MOV = nl.tile_size.gemm_moving_fmax         # moving free 한도 = PSUM bank의 fp32 수
        self.STAT = nl.tile_size.gemm_stationary_fmax    # stationary free 한도 = query 부분 타일
        self.dh = dh
        self.tk = tk
        self.nkt = _cdiv(tk, self.P)
        self.kr_last = tk - (self.nkt - 1) * self.P      # 마지막 key 타일의 key 수
        self.qb = q_block
        self.nsub = _cdiv(q_block, self.STAT)            # query 블록 안의 128 query 부분 타일 수
        assert q_block <= self.MOV, "q_block > 512 does not fit the PSUM plan (one O_aug bank per 128 queries)"
        # exp 한 명령이 처리할 key 타일 묶음. 꽉 찬 타일만 묶고 마지막 부분 타일은 따로 둔다.
        self.kgroup = kgroup
        nfull = self.nkt if self.kr_last == self.P else self.nkt - 1
        self.groups = []
        kt = 0
        while kt < nfull:
            n = min(kgroup, nfull - kt)
            self.groups.append((kt, n))
            kt += n
        if nfull < self.nkt:
            self.groups.append((nfull, 1))
        self.ng = len(self.groups)

    def key_rows(self, kt):
        return self.kr_last if kt == self.nkt - 1 else self.P


class AttentionUnit:
    """(head, query 블록) 하나. q, k, v, 출력 SBUF 타일과 이 블록의 query 수를 담는다.

    q[:, q_off:q_off+qbu]가 이 블록의 query, o[:, o_off:o_off+qbu]에 출력이 온다.
    """

    def __init__(self, q, k, v, o, qbu, tag, q_off=0, o_off=0):
        self.q = q          # [dh, >=q_off+qbu] bf16 SBUF
        self.k = k          # [dh, >=tk] bf16 SBUF
        self.v = v          # [P, nkt, >=dh+1] bf16 SBUF, 열 dh는 1
        self.o = o          # [dh, >=o_off+qbu] bf16 SBUF, 정규화·전치된 출력이 여기에 온다
        self.qbu = qbu
        self.tag = tag      # 호출자가 쓰는 표식(HBM 위치 등)
        self.q_off = q_off
        self.o_off = o_off


def unit_steps(units, shape):
    """unit i가 차지하는 전역 반복 [첫, 끝]. 반복 하나가 key 타일 묶음 하나다."""
    return [(i * shape.ng, i * shape.ng + shape.ng - 1) for i in range(len(units))]


class AttentionBuffers:
    """핵심부가 쓰는 PSUM·SBUF 작업 공간. 호출자가 만들어 넘긴다.

    PSUM 주소는 직접 정한다(바이트, partition당 bank 2 KiB x 8). 컴파일러는 누산 그룹을
    nl.ndarray 단위로 추론하고, 한 bank 안에서 누산 그룹이 번갈아 열리면 거부한다
    (NCC_ISCH713). key 타일마다 모든 query 부분 타일에 MM2를 번갈아 하므로 O_aug 누산기는
    bank마다 하나씩 둔다. qb=512, dh=128: O_aug 4 bank + 점수 묶음 2개 x 2 bank = 8 bank.
    출력 전치는 DMA로 하므로 PSUM을 쓰지 않는다.
    """

    def __init__(self, shape, n_prob=3, spare_bank=False):
        s = shape
        P, dh = s.P, s.dh
        bank = nl.tile_size.psum_fmax * 4                 # bank 하나의 partition당 바이트
        n_banks = nl.tile_size.psum_num_banks
        assert (dh + 1) * 4 <= bank, "O_aug row must fit one PSUM bank"
        self.n_prob = n_prob
        s_banks = s.kgroup * _cdiv(s.qb * 4, bank)
        self.n_s = min(3, (n_banks - s.nsub - int(spare_bank)) // s_banks)
        assert self.n_s >= 2, f"PSUM too small for q_block={s.qb}, kgroup={s.kgroup}"
        addr = 0
        self.o_acc = []
        for i in range(s.nsub):
            self.o_acc.append(nl.ndarray((P, dh + 1), dtype=nl.float32, buffer=nl.psum, address=(0, addr)))
            addr += bank
        # 점수 묶음: [P, kgroup, qb], 묶음 안의 key 타일마다 bank 하나.
        self.s_ps = []
        for _ in range(self.n_s):
            self.s_ps.append(nl.ndarray((P, s.kgroup, bank // 4), dtype=nl.float32, buffer=nl.psum,
                                        address=(0, addr)))
            addr += s_banks * bank
        # 일반 경로에서 query·key 노름을 구하는 작은 행렬곱용 bank(partition 0만 쓴다).
        self.n_ps = None
        if spare_bank:
            self.n_ps = nl.ndarray((P, bank // 4), dtype=nl.float32, buffer=nl.psum, address=(0, addr))
            addr += bank
        assert addr <= n_banks * bank
        self.p_sb = nl.ndarray((P, n_prob, s.kgroup, s.qb), dtype=nl.bfloat16, buffer=nl.sbuf)
        # unit 끝에서 O_aug를 PSUM에서 빨리 비워 둘 곳. 정규화는 나중에 여기서 한다. unit마다 돌려
        # 쓰는데, unit이 짧으면(key 타일이 적으면) 정규화가 두 unit 뒤 비우기와 겹치지 않게 3벌을 둔다.
        self.n_raw = 2 if s.ng > 4 else 3
        self.o_raw = nl.ndarray((P, self.n_raw, s.nsub, dh + 1), dtype=nl.float32, buffer=nl.sbuf)
        self.recip = nl.ndarray((P, self.n_raw, s.nsub), dtype=nl.float32, buffer=nl.sbuf)
        self.o_n = nl.ndarray((P, self.n_raw, s.nsub, dh), dtype=nl.bfloat16, buffer=nl.sbuf)
        # 부분 타일의 남는 행도 유한한 값이 되게 한 번 채운다(역수를 한 명령으로 하기 위해).
        nisa.memset(dst=self.o_raw, value=1.0)
        # 꼬리 unit의 출력 전치(Tensor Engine)에 쓰는 단위 행렬: iota(p - f) == 0.
        idx = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=idx, pattern=[[-1, P]], offset=0, channel_multiplier=1)
        self.ident = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=self.ident, data=idx, op0=nl.equal, operand0=0.0, engine=nisa.engine.vector)


def attention_pipeline(units, shape, bufs, scale, score_max, hooks=None, after_unit=None,
                       depth=2, defer=3, bias=None, q_offset=None, evac_scalar=True):
    """SBUF에 올라 있는 단위들을 차례로 계산한다. 융합 커널이 직접 부를 수 있는 핵심부다.

    융합 커널에서 쓰는 법: shape = AttentionShape(dh, Tk, q_block, kgroup), bufs = AttentionBuffers(
    shape, n_prob=depth+1)를 만들고, unit마다 SBUF의 q [dh, >=q_off+qbu], k [dh, >=Tk],
    v [128, nkt, >=dh+1](열 dh는 1로 채운다), o [dh, >=o_off+qbu]를 AttentionUnit으로 넘긴다.
    결과는 unit.o에 bf16으로 남고, after_unit(i)에서 이어 쓸 수 있다(HBM을 거치지 않는다).
    PSUM 8 bank를 모두 쓰므로 호출하는 동안 다른 PSUM 텐서를 두면 안 된다.

    units: AttentionUnit 목록. 각 unit.o에 정규화·전치된 bf16 출력 [dh, qbu]를 쓴다.
    hooks: {반복 번호: [함수]}. 그 반복의 MM1 앞에 프로그램 순서로 넣을 일(적재 등).
        반복 g에서는 MM1(g), exp(g), MM2(g - depth) 순으로 명령이 나간다. unit i의 반복 범위는
        unit_steps()로 구한다. 버퍼를 다시 쓰는 적재는 이전 사용자의 마지막 MM2 뒤 반복에 넣어야 한다.
    after_unit(i): unit i의 출력 타일이 다 쓰인 뒤에 넣을 일(HBM 저장 등).
    depth: MM2가 MM1보다 몇 반복 늦게 도는지. Scalar Engine의 exp가 끝날 틈을 준다.
    bufs: AttentionBuffers. P^T 버퍼 수(bufs.n_prob)는 depth+1 이상이어야 한다.
    defer: unit이 끝난 뒤 정규화·출력 전치를 몇 반복 미룰지.
    bias: None이면 -score_max를 명령 상수로 쓴다. [P, 1] fp32 SBUF 텐서면 그것을 exp 앞 bias로 읽는다
        (실행 중에 정한 오프셋. unit마다 다르면 함수 bias(u)를 넘긴다).
    q_offset: 일반 경로. (neg_row, off_rows) — neg_row는 -1로 채운 [1, P] bf16, off_rows(u)는
        unit u의 query별 오프셋 c_q 행 [1, >=q_off+qbu] bf16(SBUF partition 0)을 돌려준다.
        MM1 뒤에 K=1 행렬곱 (-1)^T c 를 같은 PSUM에 누산해 점수에서 c_q를 뺀다(query마다 다른
        상수라 softmax는 그대로다). Tensor Engine 비용은 MM1 한 번 더(512열/key 타일).
    """
    s = shape
    P, MOV, STAT, dh = s.P, s.MOV, s.STAT, s.dh
    n_prob = bufs.n_prob
    assert n_prob >= depth + 1
    neg_c = -float(score_max)
    s_ps, o_acc, p_sb = bufs.s_ps, bufs.o_acc, bufs.p_sb
    o_raw, recip, o_n = bufs.o_raw, bufs.recip, bufs.o_n

    steps = [(u, grp) for u in range(len(units)) for grp in s.groups]
    n_steps = len(steps)
    epilogue_at = {}   # 반복 -> 정규화·출력 전치를 넣을 unit
    defer = min(defer, bufs.n_raw * s.ng - 1)   # o_raw가 n_raw벌이므로 n_raw unit 뒤 evacuate보다 앞서야 한다
    evac_split = evac_scalar and s.ng <= 4

    def mm1_exp(g):
        u, (kt0, nk) = steps[g]
        un = units[u]
        kr = s.key_rows(kt0 + nk - 1)       # 묶음 안의 부분 타일은 혼자 있을 때뿐이다
        ps = s_ps[g % bufs.n_s]
        for j in range(nk):
            kt = kt0 + j
            for c in range(_cdiv(un.qbu, MOV)):
                w = min(MOV, un.qbu - c * MOV)
                # 기본값(None)은 같은 PSUM을 다시 쓰면 누산으로 추론하므로 명시한다
                nisa.nc_matmul(dst=ps[0:kr, j, c * MOV:c * MOV + w],
                               stationary=un.k[0:dh, kt * P:kt * P + kr],
                               moving=un.q[0:dh, un.q_off + c * MOV:un.q_off + c * MOV + w],
                               accumulate=False)
                if q_offset is not None:
                    neg_row, off_rows = q_offset
                    nisa.nc_matmul(dst=ps[0:kr, j, c * MOV:c * MOV + w],
                                   stationary=neg_row[0:1, 0:kr],
                                   moving=off_rows(u)[0:1, un.q_off + c * MOV:un.q_off + c * MOV + w],
                                   accumulate=True)
        if bias is None:
            b = neg_c
        else:
            b = (bias(u) if callable(bias) else bias)[0:kr, 0:1]
        nisa.activation(dst=p_sb[0:kr, g % n_prob, 0:nk, 0:un.qbu], op=nl.exp,
                        data=ps[0:kr, 0:nk, 0:un.qbu], scale=float(scale), bias=b)

    def mm2(g):
        u, (kt0, nk) = steps[g]
        un = units[u]
        for j in range(nk):
            kt = kt0 + j
            kr = s.key_rows(kt)
            for i in range(_cdiv(un.qbu, STAT)):
                w = min(STAT, un.qbu - i * STAT)
                nisa.nc_matmul(dst=o_acc[i][0:w, 0:dh + 1],
                               stationary=p_sb[0:kr, g % n_prob, j, i * STAT:i * STAT + w],
                               moving=un.v[0:kr, kt, 0:dh + 1],
                               accumulate=(kt > 0))

    def evacuate(u):
        # 다음 unit의 MM2가 기다리지 않도록 누산기를 SBUF로 바로 옮긴다(unit 경계의 임계 경로).
        un = units[u]
        for i in range(_cdiv(un.qbu, STAT)):
            w = min(STAT, un.qbu - i * STAT)
            # key 타일이 적으면 Scalar Engine에 여유가 있어 절반을 맡긴다(경계 대기 시간이 반으로 준다).
            eng = nisa.engine.scalar if (evac_split and i % 2 == 1) else nisa.engine.vector
            nisa.tensor_copy(dst=o_raw[0:w, u % bufs.n_raw, i, :], src=o_acc[i][0:w, 0:dh + 1], engine=eng)

    def finish(u, tail=False):
        # 분모 역수(한 명령) -> 곱해서 bf16 -> 전치해 [dh, query] 출력 타일.
        # 파이프라인 중에는 PSUM이 모두 차 있어 DMA로 전치한다. 마지막 MM1 뒤(tail)에는 점수 bank가
        # 비므로 Tensor Engine(단위 행렬과의 행렬곱)으로 전치한다. DMA 전치는 지연이 길어 꼬리를 늘린다.
        un = units[u]
        par = u % bufs.n_raw
        ns = _cdiv(un.qbu, STAT)
        nisa.reciprocal(dst=recip[:, par, 0:ns], data=o_raw[:, par, 0:ns, dh])
        for i in range(ns):
            w = min(STAT, un.qbu - i * STAT)
            nisa.tensor_scalar(dst=o_n[0:w, par, i, :], data=o_raw[0:w, par, i, 0:dh],
                               op0=nl.multiply, operand0=recip[0:w, par, i:i + 1], engine=nisa.engine.vector)
        if tail:
            tp = s_ps[u % bufs.n_s]
            for i in range(ns):
                w = min(STAT, un.qbu - i * STAT)
                nisa.nc_matmul(dst=tp[0:dh, 0, i * STAT:i * STAT + w], stationary=o_n[0:w, par, i, 0:dh],
                               moving=bufs.ident[0:w, 0:w], accumulate=False)
            nisa.tensor_copy(dst=un.o[0:dh, un.o_off:un.o_off + un.qbu], src=tp[0:dh, 0, 0:un.qbu],
                             engine=nisa.engine.vector)
        else:
            # 꽉 찬 128-query 블록은 3차원 DMA 전치 한 번으로: dst[d, i, q] = o_n[q, i, d].
            nb = un.qbu // STAT
            if nb > 0:
                ocols = un.o.shape[1]
                nisa.dma_transpose(dst=un.o.ap(pattern=[[ocols, dh], [STAT, nb], [1, STAT]], offset=un.o_off),
                                   src=o_n[0:STAT, par, 0:nb, 0:dh])
            if un.qbu > nb * STAT:
                w = un.qbu - nb * STAT
                nisa.dma_transpose(dst=un.o[0:dh, un.o_off + nb * STAT:un.o_off + un.qbu],
                                   src=o_n[0:w, par, nb, 0:dh])
        if after_unit is not None:
            after_unit(u)

    with nl.no_reorder():
        for g in range(n_steps + depth + defer + 1):
            for fn in (hooks or {}).get(g, ()):
                fn()
            if g < n_steps:
                mm1_exp(g)
            gm = g - depth
            if 0 <= gm < n_steps:
                mm2(gm)
                u, (kt0, nk) = steps[gm]
                if kt0 + nk == s.nkt:
                    evacuate(u)
                    epilogue_at[gm + defer] = u
            if (g - depth) in epilogue_at:
                finish(epilogue_at.pop(g - depth), tail=(g >= n_steps))


@nki.jit
def attention_fm(q_T, k_T, v, heads, score_max=None, softmax_scale=None, v_layout="token", q_block=512,
                 kgroup=2, kv_chunk=8, hwdge=True, depth=2, bias_ap=False):
    """특징 우선 어텐션. 모듈 설명 참고.

    q_T [G*dh, Tq], k_T [G*dh, Tk] bf16. v는 v_layout에 따라 [Tk, G*dh] 또는 [G*dh, Tk].
    heads: G(배치를 접은 head 수). softmax_scale 기본값 1/sqrt(dh).
    score_max: 빠른 경로의 상수 C. 모든 query의 max_k(scale*s)가 [C-75, C+75] 안에 있어야 한다.
        None이면 일반 경로: query마다 c_q = scale*||q||*max_k||k||(코시-슈바르츠 상한)를 커널 안에서
        구해 뺀다. 넘침은 없고, max_k(scale*s) >= c_q - 75 인 query에서 정확하다. Tensor Engine 일이
        MM1 한 번만큼 늘고(약 +25%), 이 경로는 key 타일을 묶지 않는다(PSUM 한 bank를 노름 계산에 쓴다).
    반환 o_T [G*dh, Tq] bf16.
    """
    GD, Tq = q_T.shape
    GD_k, Tk = k_T.shape
    G = heads
    assert GD % G == 0 and GD_k == GD, "q_T/k_T rows must be heads*head_dim"
    dh = GD // G
    assert dh <= nl.tile_size.pmax, "head_dim > 128 needs a split contraction (not implemented)"
    if v_layout == "token":
        assert tuple(v.shape) == (Tk, GD), "v must be [Tk, heads*head_dim] for v_layout='token'"
    else:
        assert tuple(v.shape) == (GD, Tk), "v must be [heads*head_dim, Tk] for v_layout='feature'"
    general = score_max is None
    scale = 1.0 / math.sqrt(dh) if softmax_scale is None else float(softmax_scale)
    if not general:
        # C를 ln2의 배수로 올린다. 점수가 정확히 0인 key(0으로 채운 텍스트 토큰 등)의 확률
        # exp(-C)가 2의 거듭제곱이 되어 bf16 반올림 오차가 없어진다. 같은 값이 수백 개 더해지는
        # 분모에서는 이 오차가 평균으로 지워지지 않고 그대로 출력 오차가 된다.
        score_max = math.ceil(float(score_max) / math.log(2.0)) * math.log(2.0)

    qb = min(q_block, _cdiv(Tq, 128) * 128)
    s = AttentionShape(dh, Tk, qb, 1 if general else kgroup)
    P, nkt = s.P, s.nkt

    o_T = nl.ndarray((GD, Tq), dtype=q_T.dtype, buffer=nl.shared_hbm)
    dma_kw = dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync) if hwdge else {}

    # (head, query 블록) 작업을 코어끼리 연속 구간으로 나눈다. 같은 head가 이어지면 K/V를 다시 읽지 않는다.
    nqb = _cdiv(Tq, qb)
    work = [(h, b) for h in range(G) for b in range(nqb)]
    n_prog = nl.num_programs()
    pid = nl.program_id(0)
    lo = (len(work) * pid) // n_prog
    hi = (len(work) * (pid + 1)) // n_prog
    work = work[lo:hi]

    # K/V 버퍼 수: head 하나가 depth 반복 이상이면 2벌로 충분하다. 아니면 두 head 전 사용자의
    # 마지막 MM2가 끝나기 전에 덮어쓰게 되므로 depth+1벌을 둔다.
    n_kv = 2 if s.ng >= depth else depth + 1

    # 이 코어가 맡은 head별 query 구간. q와 출력은 head 구간 단위로 한 번에 옮긴다(DMA 명령 수를
    # 줄인다. key가 짧은 크로스 어텐션에서는 unit마다 DMA를 내면 DMA 발행이 병목이 된다).
    seg = {}
    for h, b in work:
        q0 = b * qb
        seg.setdefault(h, [q0, q0])
        seg[h][1] = min(Tq, q0 + qb)
    head_order = list(seg)
    lmax = max([hi_ - lo_ for lo_, hi_ in seg.values()] or [qb])

    # SBUF 버퍼: q·K·V·출력 모두 head마다 n_kv벌 돌려 쓴다.
    q_sb = [nl.ndarray((dh, lmax), dtype=q_T.dtype, buffer=nl.sbuf) for _ in range(n_kv)]
    o_sb = [nl.ndarray((dh, lmax), dtype=q_T.dtype, buffer=nl.sbuf) for _ in range(n_kv)]
    k_sb = [nl.ndarray((dh, nkt * P), dtype=k_T.dtype, buffer=nl.sbuf) for _ in range(n_kv)]
    # [V | 1] 행 간격을 32 B 배수로 둔다(DMA 전치의 목적지 주소 조건, 정렬된 행렬곱 입력).
    v_row = _cdiv(dh + 1, 16) * 16
    v_sb = [nl.ndarray((P, nkt, v_row), dtype=k_T.dtype, buffer=nl.sbuf) for _ in range(n_kv)]
    for b in range(n_kv):
        nisa.memset(dst=v_sb[b][:, :, dh:dh + 1], value=1.0)
    bufs = AttentionBuffers(s, n_prob=depth + 1, spare_bank=general)
    if general:
        # 일반 경로 작업 공간: query별 오프셋 행(head 버퍼마다), 제곱 임시, -1 행, 1 열.
        c_rows = nl.ndarray((1, n_kv, lmax), dtype=nl.bfloat16, buffer=nl.sbuf)
        sqk = nl.ndarray((dh, nkt * P), dtype=nl.bfloat16, buffer=nl.sbuf)
        sqq = nl.ndarray((dh, lmax), dtype=nl.bfloat16, buffer=nl.sbuf)
        qn2 = nl.ndarray((1, lmax), dtype=nl.float32, buffer=nl.sbuf)
        neg_row = nl.ndarray((1, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        ones_col = nl.ndarray((dh, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
        kmax = nl.ndarray((1, _cdiv(nkt * P, s.MOV) + 1), dtype=nl.float32, buffer=nl.sbuf)
        m2 = nl.ndarray((1, n_kv), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=neg_row, value=-1.0)
        nisa.memset(dst=ones_col, value=1.0)

    units = []
    for i, (h, b) in enumerate(work):
        slot = head_order.index(h) % n_kv
        q0 = b * qb
        qbu = min(qb, Tq - q0)
        off = q0 - seg[h][0]
        units.append(AttentionUnit(q_sb[slot], k_sb[slot], v_sb[slot], o_sb[slot], qbu, (h, q0), q_off=off, o_off=off))

    def dma(dst, src):
        nisa.dma_copy(dst=dst, src=src, **dma_kw)

    chunk_starts = list(range(0, nkt, kv_chunk))

    def load_kv(h, slot, chunks=None):
        # key 타일 kv_chunk개씩 나눠 올린다. 첫 MM1이 head 전체를 기다리지 않게 한다.
        r0 = h * dh
        nfull = Tk // P
        for c0 in (chunk_starts if chunks is None else chunks):
            c1 = min(nkt, c0 + kv_chunk)
            k1 = min(Tk, c1 * P)
            dma(k_sb[slot][0:dh, c0 * P:k1], k_T[r0:r0 + dh, c0 * P:k1])
            if v_layout == "token":
                f1 = min(c1, nfull)
                if f1 > c0:
                    dma(v_sb[slot][0:P, c0:f1, 0:dh],
                        v.ap(pattern=[[GD, P], [P * GD, f1 - c0], [1, dh]], offset=c0 * P * GD + r0))
                if c1 > nfull:
                    kr = Tk - nfull * P
                    dma(v_sb[slot][0:kr, nfull, 0:dh], v[nfull * P:Tk, r0:r0 + dh])
            else:
                # v_T[dh, key 타일] -> [key, dh]: HBM에서 SBUF로 들일 때 DMA가 전치한다.
                for kt in range(c0, c1):
                    kr = s.key_rows(kt)
                    nisa.dma_transpose(dst=v_sb[slot][0:kr, kt, 0:dh], src=v[r0:r0 + dh, kt * P:kt * P + kr])

    def load_q(h, slot, a, b):
        lo_ = seg[h][0]
        dma(q_sb[slot][0:dh, a - lo_:b - lo_], q_T[h * dh:(h + 1) * dh, a:b])

    MOV = s.MOV

    def offset_steps(h, slot):
        """head h의 query별 오프셋 c_q = sqrt(max_k||k||^2 * ||q||^2) (스케일 전 점수 단위)를 만드는 일을
        작은 조각 목록으로 돌려준다. 조각마다 다른 반복에 넣어, 노름 행렬곱이 Vector/Scalar Engine의
        뒤처리를 제자리에서 기다리지 않게 한다(기다리면 Tensor Engine에 빈틈이 생기고, 빈틈 뒤에는
        칩이 Tensor Engine을 한동안 절반 속도로 묶는다(activity throttle)."""
        lo_, hi_ = seg[h]
        segl = hi_ - lo_
        nkc = _cdiv(Tk, MOV)
        steps_ = []

        def squares():
            nisa.tensor_tensor(dst=sqk[0:dh, 0:Tk], data1=k_sb[slot][0:dh, 0:Tk], data2=k_sb[slot][0:dh, 0:Tk],
                               op=nl.multiply, engine=nisa.engine.vector)
            nisa.tensor_tensor(dst=sqq[0:dh, 0:segl], data1=q_sb[slot][0:dh, 0:segl],
                               data2=q_sb[slot][0:dh, 0:segl], op=nl.multiply, engine=nisa.engine.vector)
        steps_.append(squares)
        for c in range(nkc):
            def kchunk(c=c):
                w = min(MOV, Tk - c * MOV)
                nisa.nc_matmul(dst=bufs.n_ps[0:1, 0:w], stationary=ones_col[0:dh, 0:1],
                               moving=sqk[0:dh, c * MOV:c * MOV + w], accumulate=False)
                nisa.tensor_reduce(dst=kmax[0:1, c:c + 1], op=nl.maximum, data=bufs.n_ps[0:1, 0:w], axis=1)
            steps_.append(kchunk)
        steps_.append(lambda: nisa.tensor_reduce(dst=m2[0:1, slot:slot + 1], op=nl.maximum,
                                                 data=kmax[0:1, 0:nkc], axis=1))
        for c0 in range(0, segl, MOV):
            def qchunk(c0=c0):
                w = min(MOV, segl - c0)
                nisa.nc_matmul(dst=bufs.n_ps[0:1, 0:w], stationary=ones_col[0:dh, 0:1],
                               moving=sqq[0:dh, c0:c0 + w], accumulate=False)
                nisa.tensor_copy(dst=qn2[0:1, c0:c0 + w], src=bufs.n_ps[0:1, 0:w], engine=nisa.engine.vector)
            steps_.append(qchunk)
        # sqrt는 head마다 한 명령(Scalar Engine 활성화 표 전환이 head마다 두 번으로 그친다).
        # +1: 0인 query에서도 sqrt 입력이 유효 범위 안에 있게 한다(오프셋이 1 커질 뿐이다).
        steps_.append(lambda: nisa.activation(dst=c_rows[0:1, slot, 0:segl], op=nl.sqrt, data=qn2[0:1, 0:segl],
                                              scale=m2[0:1, slot:slot + 1], bias=1.0))
        return steps_

    # 적재 시점: head j의 q·K·V는 같은 버퍼를 쓰던 head j-n_kv의 마지막 MM2(반복 끝+depth)
    # 다음 반복에 넣는다. 첫 head는 첫 unit에 필요한 것만 첫 MM1 앞에 두고 나머지는 미룬다.
    span = unit_steps(units, s)
    first = {}
    last = {}
    last_unit = {}
    for i, (h, _) in enumerate(work):
        first.setdefault(h, span[i][0])
        last[h] = span[i][1]
        last_unit[h] = i
    hooks = {}

    def at(g, fn):
        hooks.setdefault(g, []).append(fn)

    def head_inputs(h, slot):
        load_q(h, slot, seg[h][0], seg[h][1])
        load_kv(h, slot)

    def schedule_offsets(h, slot, g0):
        # 적재가 끝나기를 기다리지 않게 g0(적재 반복 + norm_lag)부터 반복마다 한 조각씩 넣는다.
        for i, fn in enumerate(offset_steps(h, slot)):
            at(min(first[h], g0 + i), fn)

    norm_lag = 8

    if len(units) > 0:
        h0 = head_order[0]
        lo0, hi0 = seg[h0]
        if general:
            # 오프셋에 key 전체의 최대 노름이 필요하므로 첫 head도 한꺼번에 올린다.
            at(0, lambda: head_inputs(h0, 0))
            schedule_offsets(h0, 0, 0)
        else:
            at(0, lambda: load_kv(h0, 0, chunks=chunk_starts[:1]))
            at(0, lambda: load_q(h0, 0, lo0, min(hi0, lo0 + qb)))
            if hi0 > lo0 + qb:
                at(min(1, last[h0]), lambda: load_q(h0, 0, lo0 + qb, hi0))
            for c, c0 in enumerate(chunk_starts[1:], start=1):
                at(min(c, first[h0] + c0 // s.kgroup), lambda c0=c0: load_kv(h0, 0, chunks=[c0]))
    for j, h in enumerate(head_order[1:], start=1):
        if j < n_kv:
            g = min(len(chunk_starts), first[h])
        else:
            g = last[head_order[j - n_kv]] + depth + 1
        assert g <= first[h], "K/V buffer reuse would overwrite live data"
        at(g, lambda h=h, slot=j % n_kv: head_inputs(h, slot))
        if general:
            schedule_offsets(h, j % n_kv, g + norm_lag)

    def after_unit(i):
        # 마지막 head는 꼬리를 줄이려고 unit마다, 나머지는 head 구간을 한 번에 내보낸다.
        h, q0 = units[i].tag
        un = units[i]
        lo_, hi_ = seg[h]
        if h == head_order[-1]:
            dma(o_T[h * dh:(h + 1) * dh, q0:q0 + un.qbu], un.o[0:dh, un.o_off:un.o_off + un.qbu])
        elif i == last_unit[h]:
            dma(o_T[h * dh:(h + 1) * dh, lo_:hi_], un.o[0:dh, 0:hi_ - lo_])

    bias = None
    if bias_ap:
        # 측정용: 같은 상수를 SBUF [P, 1]에 두고 읽게 해 실행 중 오프셋의 비용을 본다.
        bias = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=bias, value=-float(score_max))
    q_offset = None
    if general:
        slot_of = {i: head_order.index(units[i].tag[0]) % n_kv for i in range(len(units))}
        q_offset = (neg_row, lambda u: c_rows[0:1, slot_of[u], 0:lmax])
    if len(units) > 0:
        attention_pipeline(units, s, bufs, scale, 0.0 if general else score_max, hooks=hooks,
                           after_unit=after_unit, depth=depth, bias=bias, q_offset=q_offset)
    return o_T


# ----------------------------------------------------------------------------- 호출 쪽 도우미(호스트)


def qk_norm_score_bound(w_q, w_k, head_dim, rope_split_half=False, softmax_scale=None):
    """q, k에 head별 RMSNorm(가중치 w_q, w_k)을 건 모델의 점수 상한 max|scale * q.k|.

    RMSNorm 뒤 ||x/rms(x)||^2 <= dh 이므로 성분별로 묶으면 |q.k| <= dh * max_d |w_q[d] w_k[d]|.
    split-half RoPE는 평면 (d, d+dh/2)마다 회전만 하므로 평면별 최대 가중치로 묶는다.
    bf16 반올림 몫(상대 2^-8씩)을 여유로 곱한다. w_q, w_k는 길이 dh의 실수 목록/배열.
    """
    wq = [abs(float(x)) for x in w_q]
    wk = [abs(float(x)) for x in w_k]
    dh = head_dim
    scale = 1.0 / math.sqrt(dh) if softmax_scale is None else float(softmax_scale)
    if rope_split_half:
        half = dh // 2
        mq = [max(wq[i], wq[i + half]) for i in range(half)]
        mk = [max(wk[i], wk[i + half]) for i in range(half)]
        m = max(a * b for a, b in zip(mq, mk))
    else:
        m = max(a * b for a, b in zip(wq, wk))
    return scale * dh * m * (1 + 2.0 ** -8) ** 2


def choose_score_max(bound, window=64.0):
    """상한으로 빠른 경로의 C를 고른다. 상한이 window보다 크면 None(일반 경로).

    C = 상한이면 넘침이 없고, 행 최대값이 0 이상인 query(자기 자신이나 0 패딩 key가 있으면 거의
    언제나)는 C - 행 최대값 <= C 라서 C <= window면 지수가 -window 아래로 내려가지 않는다.
    """
    return float(bound) if bound <= window else None
