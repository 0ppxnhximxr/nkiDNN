"""특징 우선(feature-major) 배치의 선형층 행렬곱 커널.

    out_T[d_out, T] = w_T[d_in, d_out].T @ x_T[d_in, T] (+ bias[d_out])

활성값을 [특징, 토큰]으로 둔다. 특징 축이 partition, 토큰 축이 free 차원이다.
한 선형층의 출력이 그대로 다음 선형층의 입력 배치가 되어 층 사이 transpose가 없다.
Tensor Engine 기준으로 가중치 타일이 stationary(128x128), 활성값 타일이 moving(128x512)이다.

구성
- gemm_fm_block (+ mm_group, WView, XView, BankRing, evac_copy): SBUF에 있는 활성값과
  가중치로 행렬곱을 돌리고, PSUM 타일마다 호출자가 준 evac 함수로 내보낸다. HBM에 닿지
  않으므로 융합 커널이 층 사이 HBM 왕복 없이 쓴다(사용 예: gemm_chain.py).
- gemm_fm: HBM 입출력 단독 커널. 블록과 같은 mm_group 위에 적재·저장 파이프라인을 얹는다.
- arrange_weight: 가중치를 타일 우선 배치로 HBM에 미리 바꿔 두는 NumPy 함수(선택).
- block_sbuf_bytes: 블록 한 번에 필요한 SBUF 크기 계산.

d_in, d_out이 128의 배수가 아니어도 된다(마지막 K 타일은 partition을 덜 쓰는 행렬곱, 마지막
출력 타일은 stationary 열을 덜 쓰는 행렬곱). T는 1 이상 아무 값이나 된다. arrange_weight 배치만
128의 배수를 요구한다.
"""

import nki
import nki.isa as nisa
import nki.language as nl

P = 128            # partition 수이자 수축(K) 타일 크기
MT = 128           # stationary free 한도 = 출력 특징 타일 크기
NT = 512           # moving free 한도 = PSUM bank 하나의 fp32 원소 수
N_BANKS = 8        # partition당 PSUM bank 수
BANK_BYTES = 2048  # PSUM bank 하나의 partition당 바이트


def _cdiv(a, b):
    return (a + b - 1) // b


# ---------------------------------------------------------------------------
# 호스트 쪽 도우미
# ---------------------------------------------------------------------------

def arrange_weight(w_T):
    """[d_in, d_out] 가중치를 타일 우선 배치 [m_tiles, 128, k_tiles, 128]로 바꾼다(NumPy).

    w_arr[m, p, k, c] = w_T[k*128 + p, m*128 + c]. 출력 타일 하나의 가중치가 partition마다
    k_tiles*256 바이트 연속이 된다. d_in, d_out은 128의 배수여야 한다. 모델 적재 때 한 번 돌린다.
    """
    d_in, d_out = w_T.shape
    assert d_in % P == 0 and d_out % MT == 0, "arrange_weight needs d_in, d_out multiples of 128"
    k_tiles, m_tiles = d_in // P, d_out // MT
    return w_T.reshape(k_tiles, P, m_tiles, MT).transpose(2, 1, 0, 3).copy()


def block_sbuf_bytes(d_in, n_mtiles, n_tok, act_bytes=2, w_bytes=2, out_bytes=2):
    """gemm_fm_block 한 번이 읽고 쓰는 SBUF(partition당 바이트). 모두 호출자가 잡는 버퍼다.

    블록 자체는 SBUF를 할당하지 않는다. 읽는 것은 활성값 [d_in, n_tok]과 가중치
    [d_in, n_mtiles*128], 쓰는 것은 evac이 정한 곳(보통 출력 [n_mtiles*128, n_tok])이다.
    PSUM은 BankRing이 8 bank(partition당 16 KiB) 전부를 돌려 쓴다.
    예: d_in=2048, 출력 타일 8개, 토큰 1024 -> 활성값 32 KiB + 가중치 32 KiB + 출력 16 KiB.
    """
    k_tiles = _cdiv(d_in, P)
    act = k_tiles * n_tok * act_bytes
    w = k_tiles * n_mtiles * MT * w_bytes
    out = n_mtiles * n_tok * out_bytes
    return {"activations": act, "weights": w, "output": out, "total": act + w + out,
            "psum": N_BANKS * BANK_BYTES}


# ---------------------------------------------------------------------------
# 커널 안에서 쓰는 빌딩 블록
# ---------------------------------------------------------------------------

def _dma(dst, src, mode, engine=None):
    """dma_copy를 지정한 descriptor 생성 방식으로 낸다."""
    if mode == "hw":
        if engine is None:
            nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge)
        else:
            nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=engine)
    elif mode == "sw":
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.swdge)
    elif mode == "static":
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.none)
    else:
        nisa.dma_copy(dst=dst, src=src)


def _engine(name):
    if name == "sync":
        return nisa.engine.sync
    if name == "scalar":
        return nisa.engine.scalar
    return None


class BankRing:
    """PSUM bank를 돌려 쓴다. 한 그룹이 누산하는 동안 직전 그룹을 내보낼 수 있게 한다.

    bank마다 따로 할당한다. 한 PSUM 타일을 잘라 여러 누산 그룹을 넣으면 칩에서 값이 틀어진다.
    """

    def __init__(self, n_banks=N_BANKS, first=0):
        self.n = n_banks
        self.next = first

    def take(self, count):
        banks = []
        for _ in range(count):
            b = self.next
            self.next = (self.next + 1) % self.n
            banks.append(nl.ndarray((P, NT), dtype=nl.float32, buffer=nl.psum, address=(0, b * BANK_BYTES)))
        return banks


class WView:
    """SBUF 가중치에서 stationary 타일 [kp, msz]를 꺼낸다.

    layout "kc":    t[p, k, col]   출력 타일 j의 열은 (j0 + j)*128 부터
    layout "tiles": t[p, j, k, c]  출력 타일 j0 + j 하나가 partition마다 연속
    """

    def __init__(self, t, layout="kc", j0=0):
        self.t = t
        self.layout = layout
        self.j0 = j0

    def tile(self, k, kp, j, msz):
        if self.layout == "kc":
            c0 = (self.j0 + j) * MT
            return self.t[0:kp, k, c0:c0 + msz]
        return self.t[0:kp, self.j0 + j, k, 0:msz]


class XView:
    """SBUF 활성값 [P, k, cols]에서 moving 타일 [kp, nt]를 꺼낸다(열 col0부터)."""

    def __init__(self, t, col0=0):
        self.t = t
        self.col0 = col0

    def tile(self, k, kp, c0, nt):
        a = self.col0 + c0
        return self.t[0:kp, k, a:a + nt]


class XRingView:
    """K 조각 링 버퍼 [P, n_slots*kc, 512]에 올라간 토큰 타일 t를 moving 타일로 꺼낸다."""

    def __init__(self, t, kc, n_chunks, n_slots, tile):
        self.t = t
        self.kc = kc
        self.base = tile * n_chunks
        self.n_slots = n_slots

    def tile(self, k, kp, c0, nt):
        slot = (self.base + k // self.kc) % self.n_slots
        r = slot * self.kc + k % self.kc
        return self.t[0:kp, r, c0:c0 + nt]


def evac_copy(dst, src, slot, bias_col=None):
    """PSUM -> SBUF 기본 내보내기(+bias). ACT와 DVE를 번갈아 써서 두 엔진이 반씩 맡는다."""
    if slot % 2 == 0:
        if bias_col is None:
            nisa.activation(dst=dst, op=nl.copy, data=src)
        else:
            nisa.activation(dst=dst, op=nl.copy, data=src, bias=bias_col)
    else:
        if bias_col is None:
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.engine.vector)
        else:
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.add, operand0=bias_col, engine=nisa.engine.vector)


def mm_group(banks, w, x, ms, ts, k_sizes, skip_k=-1, after_k=None, order="bank", bank_done=None, pre_init=()):
    """PSUM 누산 그룹 하나: 출력 타일 ms x 토큰 타일 ts를 K 전체에 대해 누산한다.

    banks[i*len(ts)+jt]: 출력 타일 ms[i]=(j, msz), 토큰 타일 ts[jt]=(c0, nt)의 PSUM bank.
    w: WView, x: XView/XRingView.
    order="bank": bank 하나의 K 누산을 끝내고 다음 bank로 간다. 연속 행렬곱이 같은 bank에
        쌓이면 행렬곱 간격이 512열 기준 215 ns, bank를 돌아가며 쓰면 218 ns다(Trn2 실측).
        bank가 하나씩 끝나므로 내보내기도 하나씩 일찍 시작한다. 피연산자가 SBUF에 다 있을 때 쓴다.
    order="k": K를 바깥에 둔다. 가중치 타일 하나와 토큰 타일 하나를 여러 행렬곱이 함께 쓰므로
        적재가 계산을 따라가야 하는 시작 구간에 쓴다(DMA 요구량이 bank 순서의 몇 분의 일).
    after_k(k): K 단계 k에서 이 그룹이 활성값을 마지막으로 읽은 직후에 부른다
        (그 단계가 비운 링 슬롯에 다음 적재를 프로그램 순서상 바로 거기 넣기 위해서다).
    bank_done(i, jt): bank 하나의 누산이 끝난 직후에 부른다(내보내기를 넣는 자리).
    pre_init: 이미 행렬곱으로 0을 써 둔 bank 번호들. 이 bank는 첫 K 단계부터 누산한다.
    """
    first_k = 1 if skip_k == 0 else 0
    nb = len(ms) * len(ts)
    if order == "k":
        for k in range(len(k_sizes)):
            if k != skip_k:
                kp = k_sizes[k]
                for i in range(len(ms)):
                    j, msz = ms[i]
                    st = w.tile(k, kp, j, msz)
                    for jt in range(len(ts)):
                        c0, nt = ts[jt]
                        b = i * len(ts) + jt
                        nisa.nc_matmul(dst=banks[b][0:msz, 0:nt], stationary=st,
                                       moving=x.tile(k, kp, c0, nt), accumulate=(k != first_k or b in pre_init))
            if after_k is not None:
                after_k(k)
        if bank_done is not None:
            for i in range(len(ms)):
                for jt in range(len(ts)):
                    bank_done(i, jt)
        return
    for i in range(len(ms)):
        j, msz = ms[i]
        for jt in range(len(ts)):
            c0, nt = ts[jt]
            last_bank = (i * len(ts) + jt) == nb - 1
            for k in range(len(k_sizes)):
                if k != skip_k:
                    kp = k_sizes[k]
                    b = i * len(ts) + jt
                    nisa.nc_matmul(dst=banks[b][0:msz, 0:nt], stationary=w.tile(k, kp, j, msz),
                                   moving=x.tile(k, kp, c0, nt), accumulate=(k != first_k or b in pre_init))
                if last_bank and after_k is not None:
                    after_k(k)
            if bank_done is not None:
                bank_done(i, jt)


def gemm_fm_block(x, n_tok, w, m_list, k_sizes, evac, ring, gm=4, gn=2, order="bank"):
    """SBUF에 있는 활성값과 가중치로 출력 타일 목록을 계산한다. HBM 접근이 없다.

    x:      XView. 활성값 [d_in, n_tok] (moving 피연산자, 특징 우선, bf16).
    w:      WView. 가중치 (stationary 피연산자).
    m_list: [(m_id, j, msz)]. j는 w 안의 출력 타일 번호, m_id는 evac에 넘기는 호출자 쪽 번호.
    k_sizes: K 타일 크기 목록(마지막만 128보다 작을 수 있다).
    evac(psum_ap, m_id, t0, nt, slot): PSUM 타일 [msz, nt] 하나가 끝날 때마다 부른다.
            t0는 블록 안 토큰 오프셋, slot은 내보내기 순번(엔진 분배용). psum_ap를 읽어
            SBUF에 쓰는 일(bias, GELU 같은 활성 함수, 토큰별 스케일)을 여기서 한다.
    ring:   BankRing. 그룹 하나가 gm*gn개 bank를 쓴다. order="bank"면 bank가 하나씩 끝나므로
            8개까지 써도 내보내기가 다음 누산과 겹친다. order="k"면 4개 이하로 둔다.
    """
    n_t = _cdiv(n_tok, NT)
    slot = [0]
    for mg0 in range(0, len(m_list), gm):
        mg = m_list[mg0:mg0 + gm]
        for tg0 in range(0, n_t, gn):
            ts = []
            for t in range(tg0, min(tg0 + gn, n_t)):
                ts.append((t * NT, min(NT, n_tok - t * NT)))
            banks = ring.take(len(mg) * len(ts))

            def done(i, jt, banks=banks, mg=mg, ts=ts):
                c0, nt = ts[jt]
                evac(banks[i * len(ts) + jt][0:mg[i][2], 0:nt], mg[i][0], c0, nt, slot[0])
                slot[0] += 1

            mm_group(banks, w, x, [(j, msz) for (_, j, msz) in mg], ts, k_sizes, order=order, bank_done=done)


# ---------------------------------------------------------------------------
# 단독 커널
# ---------------------------------------------------------------------------

def gemm_fm_kernel(x_T, w, bias=None, w_layout="plain", gm=2, gn=2, gm0=8, xkc=2, x_slots=0, ramp=(1, 1, 2),
            order="bank", strict=-1, warm=0, evac="alt", w_mode="auto", sb_tiles=0, depth=2, sbuf_slack=4096,
            ld="hw", ld_eng="sync", w_eng="sync", st="hw", st_eng="scalar", st_bank=False, skip_k=-1,
            out_dtype=None):
    """out_T = W.T @ x_T (+ bias).

    x_T:  [d_in, T] HBM, 입력 활성값(특징 우선). bf16.
    w:    w_layout="plain"이면 [d_in, d_out] (nn.Linear weight의 전치),
          "tiles"면 arrange_weight(w_T)의 [d_out/128, 128, d_in/128, 128].
    bias: [d_out] HBM 또는 None.
    out_dtype: 출력 dtype. None이면 x_T와 같다. nl.float32면 PSUM(fp32) 값을 반올림 없이 쓴다(패치 임베딩이
          fp32 잔차의 첫 값을 만들 때).
    반환: [d_out, T] HBM. 누산은 PSUM fp32.

    일정(가중치가 SBUF에 다 들어갈 때): 코어 몫 가중치를 상주시키고, 토큰 타일(512) gn개
    묶음마다 출력 타일 gm개씩 PSUM 그룹(gm*gn bank)을 돈다. 그룹 안은 order 순서로 돈다
    (mm_group 참고: "bank"가 행렬곱 간격이 짧다). 활성값은 K 조각(xkc 타일) 링 버퍼로 흘리고,
    링 슬롯을 마지막으로 읽는 행렬곱 바로 뒤에 다음 조각 DMA를 넣는다.
    첫 그룹은 출력 타일 gm0개(최대 8 bank)를 K 바깥 순서로 함께 돌려 시작 구간의 적재 대역폭
    요구를 낮추고, 첫 적재는 ramp의 K 타일 수만큼 잘게 끊어 첫 행렬곱을 앞당긴다.
    가중치가 안 들어가면 _gemm_fm_wstream 일정(활성값 슈퍼블록 상주, 가중치 패널 재적재)을 쓴다.
    warm: 첫 데이터가 오기 전에 0 타일로 행렬곱을 warm번 돌린다(실험용, 기본 0). Trn2 PE는 쉬다가
          일을 시작하면 수 us 동안 처리율을 반으로 묶는다(di/dt 스로틀). 그 구간을 DMA 대기 시간에
          쓰려던 것인데, 0 데이터 행렬곱은 50%로 돌면서도 스로틀을 풀지 못했다(칩 프로파일 확인).
          결과는 첫 bank에 0으로 누산되므로 값에는 영향이 없다.
    evac: PSUM 내보내기 엔진. "alt"는 ACT/DVE 번갈아, "dve"/"act"는 한 엔진만.
    sbuf_slack: SBUF 예산에서 남겨 두는 partition당 바이트.
    strict: 0이면 스케줄러가 명령 순서를 바꿀 수 있다. 1이면 첫 그룹(적재와 계산)을,
            2면 전체를 nl.no_reorder()로 감싸 프로그램 순서대로 낸다. -1이면 일정에 맞춰 고른다.
    skip_k: 검증용. 0 이상이면 그 K 타일을 빼먹은 틀린 결과를 낸다.
    st_eng: 출력 저장 DMA를 낼 엔진("scalar", "sync", "alt" = 두 하드웨어 DGE에 번갈아).
    """
    d_in, T = x_T.shape
    if w_layout == "tiles":
        m_tiles, _, k_tiles_w, _ = w.shape
        d_out = m_tiles * MT
        assert k_tiles_w * P == d_in, "x_T and w disagree on d_in"
    else:
        d_in_w, d_out = w.shape
        assert d_in == d_in_w, "x_T and w disagree on d_in"
        m_tiles = _cdiv(d_out, MT)
    assert gm * gn <= N_BANKS, "a PSUM group has at most 8 banks"
    assert order == "bank" or gm * gn <= N_BANKS // 2, "a k-order group must leave half the banks free"

    o_dt = x_T.dtype if out_dtype is None else out_dtype
    out_T = nl.ndarray((d_out, T), dtype=o_dt, buffer=nl.shared_hbm)
    ob = 4 if o_dt == nl.float32 else 2          # 출력 스테이징 원소 크기

    k_sizes = [min(P, d_in - k * P) for k in range(_cdiv(d_in, P))]
    k_tiles = len(k_sizes)

    # LNC=2면 두 물리 코어가 출력 특징 타일을 나눈다. 가중치는 겹치지 않고 x는 둘 다 읽는다.
    # 출력 타일이 코어 수보다 적으면 토큰을 나눈다.
    n_prog = nl.num_programs()
    pid = nl.program_id(0)
    tok0, ntok = 0, T
    if m_tiles >= n_prog:
        m_lo = (m_tiles * pid) // n_prog
        m_hi = (m_tiles * (pid + 1)) // n_prog
    else:
        m_lo, m_hi = 0, m_tiles
        n_all = _cdiv(T, NT)
        tok0 = min(T, ((n_all * pid) // n_prog) * NT)
        ntok = min(T, ((n_all * (pid + 1)) // n_prog) * NT) - tok0
    mc = m_hi - m_lo
    if mc == 0 or ntok <= 0:
        return out_T
    n_t = _cdiv(ntok, NT)
    gn = max(1, min(gn, n_t))
    gm = min(gm, mc)

    ctx = {
        "x_T": x_T, "w": w, "out_T": out_T, "d_in": d_in, "d_out": d_out, "T": T,
        "tok0": tok0, "ntok": ntok,
        "k_sizes": k_sizes, "k_tiles": k_tiles, "n_t": n_t, "m_lo": m_lo, "m_hi": m_hi, "mc": mc,
        "w_layout": w_layout, "ld": ld, "ld_e": _engine(ld_eng), "w_e": _engine(w_eng),
        "st": st, "st_e": _engine(st_eng), "skip_k": skip_k, "evac": evac, "ob": ob,
        "st_alt": st_eng == "alt", "st_n": 0,
    }

    bias_sb = None
    if bias is not None:
        # bias_sb[p, j] = bias[(m_lo + j)*128 + p]. 출력 특징이 partition이라 열 벡터가 된다.
        bias_sb = nl.ndarray((P, mc), dtype=nl.float32, buffer=nl.sbuf)
        col_lo = m_lo * MT
        n_full = (min(d_out, m_hi * MT) - col_lo) // MT
        if n_full > 0:
            _dma(bias_sb[0:P, 0:n_full], bias.ap(pattern=[[1, P], [P, n_full]], offset=col_lo), "sw")
        if n_full < mc:
            rem = d_out - (m_lo + n_full) * MT
            _dma(bias_sb[0:rem, n_full:n_full + 1],
                 bias.ap(pattern=[[1, rem], [1, 1]], offset=col_lo + n_full * MT), "sw")
    ctx["bias_sb"] = bias_sb

    # SBUF 예산(partition당 바이트). 스테이징 몫과 여유를 빼고 나머지를 가중치와 활성값에 준다.
    def first_m(g, n):
        # 첫 그룹의 출력 타일 수: 8 bank 안에서 되도록 많이(가중치 적재 구간의 재사용을 키운다).
        return max(g, min(gm0, mc, N_BANKS // n)) if _cdiv(mc, g) > 1 else g

    def budget(g, n):
        # 스테이징 y: 첫 그룹 것과 보통 그룹 것 하나, 또는 보통 그룹 것 셋이 동시에 살아 있다고 본다.
        return nl.tile_size.sbuf_fmax_bytes - max(first_m(g, n) + g, 3 * g) * n * NT * ob - 4 * mc - sbuf_slack

    w_all_b = k_tiles * mc * MT * 2
    nc = _cdiv(k_tiles, xkc)
    # 후보 (gm, gn, 링 슬롯 수). 한 토큰 묶음을 여러 그룹이 읽으면 그 묶음의 조각이 다 살아
    # 있어야 하므로 슬롯이 nc 이상이어야 한다. 한 그룹만 읽으면(출력 타일 전부를 한 번에, 8 bank
    # 이하) 링을 한 묶음보다 작게 둘 수 있다. 대신 PSUM을 다 써서 그룹 경계에서 내보내기를 기다린다.
    cands = []
    if x_slots > 0:
        cands.append((gm, gn, x_slots))
    else:
        # 1) bank 순서 + 여유 슬롯(다음 묶음 적재가 한 묶음 앞서 나간다)
        # 2) 한 묶음을 한 그룹(출력 타일 전부, 8 bank 이하)이 K 바깥 순서로 읽기: 링이 작아도 된다
        # 3) bank 순서 + 여유 없는 링(다음 묶음 조각이 bank 하나 앞에서야 풀린다)
        if _cdiv(mc, gm) > 1:
            cands.append((gm, gn, nc + max(2, nc // 2)))
            if gn > 1:
                cands.append((gm, 1, nc + max(2, nc // 2)))
        if mc * gn <= N_BANKS:
            cands.append((mc, gn, max(2, min(nc, 8))))
        if mc <= N_BANKS:
            cands.append((mc, 1, max(2, min(nc, 8))))
        if _cdiv(mc, gm) > 1:
            cands.append((gm, gn, nc))
            if gn > 1:
                cands.append((gm, 1, nc))
    plan = None
    for (g, n, sl) in cands:
        if w_all_b + sl * xkc * n * NT * 2 <= budget(g, n):
            plan = (g, n, sl)
            break
    if w_mode == "res" and plan is None:
        plan = cands[0]
    if w_mode == "ring" or plan is None:
        _gemm_fm_wstream(ctx, min(4, mc), sb_tiles, depth)
        return out_T

    g, n, sl = plan
    g0 = first_m(g, n)
    # bank 순서에서는 그룹의 bank마다 K 전체를 다시 읽으므로 링이 한 묶음(nc 조각) 이상이어야 한다.
    # 그보다 작으면 K 바깥 순서로 돈다(조각 하나를 K 단계 하나에서만 읽는다).
    eff_order = order if sl >= nc else "k"
    if strict < 0:
        # 기본값: bank 순서 일정은 첫 그룹만 프로그램 순서로 고정한다. K 바깥 순서 일정은
        # 스케줄러에 맡긴다(스케줄러가 링 의존성 안에서 같은 bank 행렬곱을 붙여 놓는다).
        strict = 1 if eff_order == "bank" else 0
    _gemm_fm_wres(ctx, g, n, g0, xkc, sl, ramp, st_bank, eff_order, strict, warm)
    return out_T


# 기본 컴파일 설정(현재 흐름)으로 감싼 단독 커널. 다른 CompileConfig로 재려면
# nki.jit(compile_config=...)(gemm_fm_kernel)을 쓴다(06_gemm_check.py --cc).
gemm_fm = nki.jit(gemm_fm_kernel)


def _m_size(ctx, jl):
    return min(MT, ctx["d_out"] - (ctx["m_lo"] + jl) * MT)


def _load_w(ctx, w_sb, wslot0, j0, ng, k0, nk, engine):
    """코어 안 출력 타일 [j0, j0+ng)의 가중치 K 타일 [k0, k0+nk)를 w_sb 슬롯 wslot0부터 올린다."""
    w = ctx["w"]
    k_sizes = ctx["k_sizes"]
    k_tiles = ctx["k_tiles"]
    m_lo = ctx["m_lo"]
    if ctx["w_layout"] == "tiles":
        # 출력 타일마다 partition당 nk*256B 연속. 원본도 같은 순서라 큰 연속 DMA가 된다.
        src = w.ap(pattern=[[k_tiles * MT, P], [P * k_tiles * MT, ng], [1, nk * MT]],
                   offset=(m_lo + j0) * P * k_tiles * MT + k0 * MT)
        _dma(w_sb[0:P, wslot0:wslot0 + ng, k0:k0 + nk, 0:MT], src, ctx["ld"], engine)
        return
    d_out = ctx["d_out"]
    cg0 = (m_lo + j0) * MT
    ncol = min(d_out, cg0 + ng * MT) - cg0
    nf = 0
    for kk in range(k0, k0 + nk):
        if k_sizes[kk] == P:
            nf += 1
    if nf > 0:
        src = w.ap(pattern=[[d_out, P], [P * d_out, nf], [1, ncol]], offset=k0 * P * d_out + cg0)
        _dma(w_sb[0:P, k0:k0 + nf, wslot0 * MT:wslot0 * MT + ncol], src, ctx["ld"], engine)
    if nf < nk:
        kk = k0 + nf
        kp = k_sizes[kk]
        _dma(w_sb[0:kp, kk, wslot0 * MT:wslot0 * MT + ncol], w[kk * P:kk * P + kp, cg0:cg0 + ncol],
             ctx["ld"], engine)


def _load_x(ctx, dst_sb, row0, c0, width, k0, nk):
    """코어 몫 토큰 [c0, c0+width)의 K 타일 [k0, k0+nk)를 dst_sb[:, row0:row0+nk, 0:width]에 올린다."""
    x_T = ctx["x_T"]
    T = ctx["T"]
    k_sizes = ctx["k_sizes"]
    nf = 0
    for kk in range(k0, k0 + nk):
        if k_sizes[kk] == P:
            nf += 1
    if nf > 0:
        src = x_T.ap(pattern=[[T, P], [P * T, nf], [1, width]], offset=k0 * P * T + ctx["tok0"] + c0)
        _dma(dst_sb[0:P, row0:row0 + nf, 0:width], src, ctx["ld"], ctx["ld_e"])
    if nf < nk:
        kk = k0 + nf
        kp = k_sizes[kk]
        a = ctx["tok0"] + c0
        _dma(dst_sb[0:kp, row0 + nf, 0:width], x_T[kk * P:kk * P + kp, a:a + width], ctx["ld"], ctx["ld_e"])


def _evac_bank(ctx, y_sb, bank, i, jl, o, nt, slot):
    """PSUM bank 하나를 y_sb[:, i, o:o+nt]로 내보낸다(+bias). jl은 코어 안 출력 타일 번호."""
    msz = _m_size(ctx, jl)
    bc = None
    if ctx["bias_sb"] is not None:
        bc = ctx["bias_sb"][0:msz, jl:jl + 1]
    if ctx["evac"] == "dve":
        slot = 1
    elif ctx["evac"] == "act":
        slot = 0
    evac_copy(y_sb[0:msz, i, o:o + nt], bank[0:msz, 0:nt], slot, bc)


def _store(ctx, y_sb, j0, ng, c0, i0, n_i, o, width):
    """y_sb[:, i0:i0+n_i, o:o+width]를 출력 타일 j0+i0.., 토큰 c0+o.. 자리에 쓴다."""
    out_T = ctx["out_T"]
    T = ctx["T"]
    st, st_e = ctx["st"], ctx["st_e"]
    if ctx.get("st_alt"):
        # 저장을 두 하드웨어 DGE(ScalarE, Sync 큐)에 번갈아 낸다(fp32 출력은 저장 바이트가 두 배다)
        st_e = (nisa.engine.scalar, nisa.engine.sync)[ctx["st_n"] % 2]
        ctx["st_n"] += 1
    a = ctx["tok0"] + c0 + o
    r0 = (ctx["m_lo"] + j0 + i0) * MT
    n_full = 0
    for i in range(i0, i0 + n_i):
        if _m_size(ctx, j0 + i) == MT:
            n_full += 1
    if n_full > 0:
        dst = out_T.ap(pattern=[[T, P], [P * T, n_full], [1, width]], offset=r0 * T + a)
        _dma(dst, y_sb[0:P, i0:i0 + n_full, o:o + width], st, st_e)
    if n_full < n_i:
        i = i0 + n_i - 1
        msz = _m_size(ctx, j0 + i)
        r = (ctx["m_lo"] + j0 + i) * MT
        _dma(out_T[r:r + msz, a:a + width], y_sb[0:msz, i, o:o + width], st, st_e)


def _gemm_fm_wres(ctx, gm, gn, gm0, xkc, n_slots, ramp, st_bank, order="bank", strict=0, warm=0):
    """가중치 상주 + 활성값 K 조각 링 일정. 토큰 묶음 = 토큰 타일 gn개."""
    k_sizes = ctx["k_sizes"]
    k_tiles = ctx["k_tiles"]
    n_t = ctx["n_t"]
    T = ctx["T"]
    mc = ctx["mc"]
    x_T = ctx["x_T"]
    w = ctx["w"]
    skip_k = ctx["skip_k"]
    nc = _cdiv(k_tiles, xkc)
    n_tg = _cdiv(n_t, gn)
    TW = gn * NT

    if ctx["w_layout"] == "tiles":
        w_sb = nl.ndarray((P, mc, k_tiles, MT), dtype=w.dtype, buffer=nl.sbuf)
        wlay = "tiles"
    else:
        w_sb = nl.ndarray((P, k_tiles, mc * MT), dtype=w.dtype, buffer=nl.sbuf)
        wlay = "kc"
    x_sb = nl.ndarray((P, n_slots * xkc, TW), dtype=x_T.dtype, buffer=nl.sbuf)

    def tg_cols(tg):
        c0 = tg * TW
        return c0, min(TW, ctx["ntok"] - c0)

    # 그룹 목록 (토큰 묶음, 첫 출력 타일, 개수). 첫 그룹만 gm0개.
    groups = [(0, 0, gm0)]
    for j0 in range(gm0, mc, gm):
        groups.append((0, j0, min(gm, mc - j0)))
    for tg in range(1, n_tg):
        for j0 in range(0, mc, gm):
            groups.append((tg, j0, min(gm, mc - j0)))
    last_of = {}
    first_of = {}
    for gi in range(len(groups)):
        tg = groups[gi][0]
        last_of[tg] = gi
        if tg not in first_of:
            first_of[tg] = gi

    # 활성값 조각 (tg, c)의 슬롯은 (tg*nc + c) % n_slots. 앞 주인 (tg', c')를 마지막으로 읽는
    # 그룹의 K 단계 직후에 낸다. 처음부터 빈 슬롯은 시작할 때 낸다.
    # 앞 주인이 같은 묶음이면(링이 한 묶음보다 작을 때) 그 묶음을 한 그룹만 읽어야
    # 프로그램 순서상 적재가 첫 사용보다 앞선다.
    post = {}
    initial = []
    for tg in range(n_tg):
        for c in range(nc):
            pos = tg * nc + c
            prev = pos - n_slots
            if prev < 0:
                initial.append((tg, c))
                continue
            tp, cp = prev // nc, prev % nc
            assert tp < tg or (first_of[tg] == last_of[tg] and order == "k"),                 "x ring smaller than one token group needs one k-order group per token group"
            post.setdefault((last_of[tp], min((cp + 1) * xkc, k_tiles) - 1), []).append((tg, c))

    def issue_x(tg, c, k0=None, nk=None):
        if k0 is None:
            k0 = c * xkc
            nk = min(xkc, k_tiles - k0)
        slot = (tg * nc + c) % n_slots
        c0, width = tg_cols(tg)
        _load_x(ctx, x_sb, slot * xkc + (k0 - c * xkc), c0, width, k0, nk)

    def first_loads():
        # 첫 그룹 적재: ramp 크기로 시작해 xkc까지 키운 K 조각마다 가중치와 활성값을 엇갈려 낸다.
        # 첫 행렬곱은 가장 작은 첫 조각만 기다린다. 조각은 링 조각 경계를 넘지 않는다.
        first_x = [tc for tc in initial if tc[0] == 0]
        sizes = []
        k = 0
        for r in ramp:
            if k < k_tiles:
                sizes.append(min(r, xkc - (k % xkc), k_tiles - k))
                k += sizes[-1]
        while k < k_tiles:
            nxt = min(xkc - (k % xkc), k_tiles - k)
            sizes.append(nxt)
            k += nxt
        k = 0
        for nk in sizes:
            _load_w(ctx, w_sb, 0, 0, gm0, k, nk, ctx["w_e"])
            c = k // xkc
            if (0, c) in first_x:
                issue_x(0, c, k, nk)
            k += nk
        # 나머지 가중치(묶음 0의 다음 그룹부터 쓰는 순서), 그다음 빈 슬롯의 활성값.
        for gi in range(1, len(groups)):
            tg, j0, ng = groups[gi]
            if tg != 0:
                break
            _load_w(ctx, w_sb, j0, j0, ng, 0, k_tiles, ctx["w_e"])
        for (tg, c) in initial:
            if tg != 0:
                issue_x(tg, c)

    ring = BankRing()
    slot_ctr = [0]

    zero = None
    if warm > 0:
        zero = nl.ndarray((P, NT), dtype=x_T.dtype, buffer=nl.sbuf)
        nisa.memset(dst=zero, value=0.0, engine=nisa.engine.gpsimd)

    def run_group(gi):
        tg, j0, ng = groups[gi]
        c0, width = tg_cols(tg)
        ts = []
        for o in range(0, width, NT):
            ts.append((o, min(NT, width - o)))
        banks = ring.take(ng * len(ts))
        pre = ()
        if gi == 0 and warm > 0:
            # 0 x 0 행렬곱으로 첫 bank를 0으로 채우며 PE를 깨운다. 실제 첫 행렬곱은 그 위에 누산한다.
            for r in range(warm):
                nisa.nc_matmul(dst=banks[0][0:P, 0:NT], stationary=zero[0:P, 0:MT], moving=zero[0:P, 0:NT],
                               accumulate=(r > 0))
            pre = (0,)
        wv = WView(w_sb, wlay, j0)
        xv = XRingView(x_sb, xkc, nc, n_slots, tg)
        last = gi == len(groups) - 1
        per_bank = st_bank or last
        y_sb = nl.ndarray((P, ng, gn * NT), dtype=ctx["out_T"].dtype, buffer=nl.sbuf)

        def after(k):
            for (tt, cc) in post.get((gi, k), []):
                issue_x(tt, cc)

        def done(i, jt):
            o, nt = ts[jt]
            _evac_bank(ctx, y_sb, banks[i * len(ts) + jt], i, j0 + i, o, nt, slot_ctr[0])
            slot_ctr[0] += 1
            if per_bank:
                _store(ctx, y_sb, j0, ng, c0, i, 1, o, nt)

        mm_group(banks, wv, xv, [(i, _m_size(ctx, j0 + i)) for i in range(ng)], ts, k_sizes,
                 skip_k=skip_k, after_k=after, order="k" if gi == 0 else order, bank_done=done, pre_init=pre)
        if not per_bank:
            _store(ctx, y_sb, j0, ng, c0, 0, ng, 0, width)

    if strict >= 1:
        with nl.no_reorder():
            first_loads()
            run_group(0)
    else:
        first_loads()
        run_group(0)
    if strict >= 2:
        with nl.no_reorder():
            for gi in range(1, len(groups)):
                run_group(gi)
    else:
        for gi in range(1, len(groups)):
            run_group(gi)


def _gemm_fm_wstream(ctx, gm, sb_tiles, depth):
    """가중치가 SBUF에 다 안 들어갈 때: 활성값 슈퍼블록을 상주시키고 가중치 패널을 다시 읽는다.

    그룹 순서는 슈퍼블록 -> m-그룹 -> 토큰 타일. 패널 슬롯 2개를 번갈아 쓴다.
    """
    k_sizes = ctx["k_sizes"]
    k_tiles = ctx["k_tiles"]
    n_t = ctx["n_t"]
    mc = ctx["mc"]
    x_T = ctx["x_T"]
    w = ctx["w"]
    skip_k = ctx["skip_k"]
    n_mg = _cdiv(mc, gm)

    budget = nl.tile_size.sbuf_fmax_bytes - 3 * gm * NT * ctx["ob"] - 4 * mc - 8192
    x_tile_b = k_tiles * NT * 2
    w_b = 2 * k_tiles * gm * MT * 2
    S = sb_tiles if sb_tiles > 0 else max(1, (budget - w_b) // x_tile_b)
    S = min(S, n_t)
    n_sb = _cdiv(n_t, S)

    if ctx["w_layout"] == "tiles":
        w_sb = nl.ndarray((P, 2 * gm, k_tiles, MT), dtype=w.dtype, buffer=nl.sbuf)
        wlay = "tiles"
    else:
        w_sb = nl.ndarray((P, k_tiles, 2 * gm * MT), dtype=w.dtype, buffer=nl.sbuf)
        wlay = "kc"
    x_sb = nl.ndarray((P, k_tiles, S * NT), dtype=x_T.dtype, buffer=nl.sbuf)

    groups = []
    for s in range(n_sb):
        for g in range(n_mg):
            for t in range(s * S, min(n_t, s * S + S)):
                groups.append((s, g, t))
    x_last = {}
    w_last = {}
    for gi in range(len(groups)):
        s, g, t = groups[gi]
        x_last[(s, t)] = gi
        w_last[(s, g)] = gi
    loads = []
    for gi in range(len(groups)):
        s, g, t = groups[gi]
        if g == 0:
            prev = x_last[(s - 1, t - S)] if s > 0 else -1
            loads.append((max(prev + 1, gi - depth), gi, "x", (t, t - s * S)))
        if t == s * S:
            if g >= 2:
                prev = w_last[(s, g - 2)]
            elif s > 0:
                gp = n_mg - 1 if (n_mg - 1) % 2 == g % 2 else n_mg - 2
                prev = w_last[(s - 1, gp)]
            else:
                prev = -1
            loads.append((max(prev + 1, gi - depth), gi, "w", (g, (g % 2) * gm)))
    by_issue = {}
    for l in loads:
        by_issue.setdefault(l[0], []).append(l)

    def issue(l):
        kind, a = l[2], l[3]
        if kind == "x":
            t, slot = a
            xv = x_sb[0:P, 0:k_tiles, slot * NT:(slot + 1) * NT]
            _load_x(ctx, xv, 0, t * NT, min(NT, ctx["ntok"] - t * NT), 0, k_tiles)
        else:
            g, ws = a
            _load_w(ctx, w_sb, ws, g * gm, min(gm, mc - g * gm), 0, k_tiles, ctx["w_e"])

    ring = BankRing()
    slot_ctr = [0]
    for gi in range(len(groups)):
        for l in sorted(by_issue.get(gi, []), key=lambda l: l[1]):
            issue(l)
        s, g, t = groups[gi]
        j0 = g * gm
        ng = min(gm, mc - j0)
        nt = min(NT, ctx["ntok"] - t * NT)
        banks = ring.take(ng)
        wv = WView(w_sb, wlay, (g % 2) * gm)
        xv = XView(x_sb, (t - s * S) * NT)
        last = gi == len(groups) - 1
        y_sb = nl.ndarray((P, gm, NT), dtype=ctx["out_T"].dtype, buffer=nl.sbuf)

        def done(i, jt, banks=banks, y_sb=y_sb, j0=j0, t=t, nt=nt, last=last):
            _evac_bank(ctx, y_sb, banks[i], i, j0 + i, 0, nt, slot_ctr[0])
            slot_ctr[0] += 1
            if last:
                _store(ctx, y_sb, j0, ng, t * NT, i, 1, 0, nt)

        mm_group(banks, wv, xv, [(i, _m_size(ctx, j0 + i)) for i in range(ng)], [(0, nt)], k_sizes,
                 skip_k=skip_k, order="k", bank_done=done)
        if not last:
            _store(ctx, y_sb, j0, ng, t * NT, 0, ng, 0, nt)
