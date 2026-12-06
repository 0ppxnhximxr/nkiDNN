"""gemm_fm_block을 융합 커널 안에서 쓰는 예: 두 선형층과 GELU를 HBM 왕복 없이 잇는다.

    h   = gelu_tanh(W1.T @ x + b1)      # SBUF에만 있다(bf16)
    out = W2.T @ h + b2

블록 사용법을 보이고 칩에서 검증하려는 커널이다. 가중치를 SBUF에 다 올리므로 작은 차원용이다
(DiT 크기 MLP는 가중치를 흘려 써야 한다). 첫 층의 PSUM 내보내기 훅이 bias와 GELU를 한 번에
적용해 둘째 층의 moving 피연산자 버퍼에 바로 쓴다. LNC=2면 두 물리 코어가 토큰을 나눈다.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from .gemm import MT, NT, P, BankRing, WView, XView, _cdiv, gemm_fm_block


def _load_rows(dst, src, n_rows, c0, width):
    """HBM [rows, cols]의 열 [c0, c0+width)를 SBUF [P, k, width]에 올린다(행 = k*128 + p)."""
    cols = src.shape[1]
    nf = n_rows // P
    if nf > 0:
        nisa.dma_copy(dst=dst[0:P, 0:nf, 0:width],
                      src=src.ap(pattern=[[cols, P], [P * cols, nf], [1, width]], offset=c0),
                      dge_mode=nisa.dge_mode.hwdge)
    rem = n_rows - nf * P
    if rem > 0:
        nisa.dma_copy(dst=dst[0:rem, nf, 0:width], src=src[nf * P:nf * P + rem, c0:c0 + width],
                      dge_mode=nisa.dge_mode.hwdge)


def _load_bias(dst, b, n):
    """bias [n]을 SBUF [P, n_tiles] 열 벡터들로 올린다(dst[p, j] = b[j*128 + p])."""
    nf = n // P
    if nf > 0:
        nisa.dma_copy(dst=dst[0:P, 0:nf], src=b.ap(pattern=[[1, P], [P, nf]], offset=0))
    rem = n - nf * P
    if rem > 0:
        nisa.dma_copy(dst=dst[0:rem, nf:nf + 1], src=b.ap(pattern=[[1, rem], [1, 1]], offset=nf * P))


@nki.jit
def gemm_fm_chain2(x_T, w1, b1, w2, b2, tb=1024):
    """out_T = W2.T @ gelu_tanh(W1.T @ x_T + b1) + b2, 특징 우선 배치.

    x_T: [d_in, T], w1: [d_in, d_hid], b1: [d_hid], w2: [d_hid, d_out], b2: [d_out]. bf16.
    중간값 h [d_hid, tb]는 SBUF에서 바로 둘째 층의 moving 피연산자가 된다.
    """
    d_in, T = x_T.shape
    d_hid = w1.shape[1]
    d_out = w2.shape[1]
    out_T = nl.ndarray((d_out, T), dtype=x_T.dtype, buffer=nl.shared_hbm)

    k1 = [min(P, d_in - k * P) for k in range(_cdiv(d_in, P))]
    k2 = [min(P, d_hid - k * P) for k in range(_cdiv(d_hid, P))]
    m1 = _cdiv(d_hid, MT)
    m2 = _cdiv(d_out, MT)

    n_prog = nl.num_programs()
    pid = nl.program_id(0)
    n_all = _cdiv(T, NT)
    tok0 = min(T, ((n_all * pid) // n_prog) * NT)
    ntok = min(T, ((n_all * (pid + 1)) // n_prog) * NT) - tok0
    if ntok <= 0:
        return out_T

    w1_sb = nl.ndarray((P, len(k1), m1 * MT), dtype=w1.dtype, buffer=nl.sbuf)
    w2_sb = nl.ndarray((P, len(k2), m2 * MT), dtype=w2.dtype, buffer=nl.sbuf)
    _load_rows(w1_sb, w1, d_in, 0, d_hid)
    _load_rows(w2_sb, w2, d_hid, 0, d_out)
    b1_sb = nl.ndarray((P, m1), dtype=nl.float32, buffer=nl.sbuf)
    b2_sb = nl.ndarray((P, m2), dtype=nl.float32, buffer=nl.sbuf)
    _load_bias(b1_sb, b1, d_hid)
    _load_bias(b2_sb, b2, d_out)

    ring = BankRing()
    m1_list = [(j, j, min(MT, d_hid - j * MT)) for j in range(m1)]
    m2_list = [(j, j, min(MT, d_out - j * MT)) for j in range(m2)]

    for c0 in range(0, ntok, tb):
        width = min(tb, ntok - c0)
        x_sb = nl.ndarray((P, len(k1), tb), dtype=x_T.dtype, buffer=nl.sbuf)
        _load_rows(x_sb, x_T, d_in, tok0 + c0, width)
        h_sb = nl.ndarray((P, len(k2), tb), dtype=x_T.dtype, buffer=nl.sbuf)
        y_sb = nl.ndarray((P, m2, tb), dtype=x_T.dtype, buffer=nl.sbuf)

        # 첫 층 내보내기: bias를 더하고 GELU를 씌워 bf16로 h에 쓴다(ACT 한 명령).
        def evac1(ps, m, t0, nt, slot):
            msz = ps.shape[0]
            nisa.activation(dst=h_sb[0:msz, m, t0:t0 + nt], op=nl.gelu_apprx_tanh, data=ps,
                            bias=b1_sb[0:msz, m:m + 1])

        # 둘째 층 내보내기: bias를 더해 출력 스테이징에 쓴다. ACT와 DVE를 번갈아 쓴다.
        def evac2(ps, m, t0, nt, slot):
            msz = ps.shape[0]
            if slot % 2 == 0:
                nisa.activation(dst=y_sb[0:msz, m, t0:t0 + nt], op=nl.copy, data=ps, bias=b2_sb[0:msz, m:m + 1])
            else:
                nisa.tensor_scalar(dst=y_sb[0:msz, m, t0:t0 + nt], data=ps, op0=nl.add,
                                   operand0=b2_sb[0:msz, m:m + 1], engine=nisa.engine.vector)

        gemm_fm_block(XView(x_sb), width, WView(w1_sb, "kc", 0), m1_list, k1, evac1, ring, gm=2, gn=2)
        gemm_fm_block(XView(h_sb), width, WView(w2_sb, "kc", 0), m2_list, k2, evac2, ring, gm=2, gn=2)

        for (m, _, msz) in m2_list:
            nisa.dma_copy(dst=out_T[m * MT:m * MT + msz, tok0 + c0:tok0 + c0 + width],
                          src=y_sb[0:msz, m, 0:width], dge_mode=nisa.dge_mode.hwdge)
    return out_T
