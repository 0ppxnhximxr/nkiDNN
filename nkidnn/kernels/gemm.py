"""특징 우선(feature-major) 배치의 선형층 행렬곱 커널.

DiT의 연산량 대부분은 토큰별 선형층이다. 이 프로젝트의 커널은 활성값을
[특징, 토큰] 배치로 다룬다. 특징 축을 partition에, 토큰 축을 free 차원에 둔다.

    out_T[d_out, T] = w_T[d_in, d_out].T @ x_T[d_in, T]

이 배치에서는 한 선형층의 출력이 그대로 다음 선형층의 입력 배치가 되어
층 사이에 transpose가 필요 없다. Tensor Engine 기준으로 보면 가중치 타일이
stationary(128x128), 활성값 타일이 moving(128x512)이다.

v0: 정확성 확인용 기준 구현이다. 가중치 DMA가 작은 타일 단위이고
DMA와 연산이 겹치도록 짜여 있지 않다. 성능 작업은 이 위에서 한다.
"""

import nki
import nki.isa as nisa
import nki.language as nl

P = 128          # partition 한도이자 행렬곱의 수축(contraction) 타일 크기
F_STAT = 128     # stationary 타일의 free 한도
F_MOV = 512      # moving 타일의 free 한도, PSUM bank 하나의 fp32 원소 수
PSUM_BANKS = 8   # partition당 PSUM bank 수


def _ceil_div(a, b):
    return (a + b - 1) // b


@nki.jit
def gemm_fm(x_T, w_T):
    """out_T = w_T.T @ x_T.

    x_T: [d_in, T] HBM, 입력 활성값(특징 우선).
    w_T: [d_in, d_out] HBM, 전치한 가중치. nn.Linear의 weight[d_out, d_in]을 .T 한 것.
    반환: [d_out, T] HBM, x_T와 같은 dtype. 누산은 PSUM에서 FP32로 한다.

    d_in과 d_out은 128의 배수여야 한다. LNC=2로 실행하면 두 물리 코어가
    출력 특징(d_out) 타일을 반씩 나눠 맡는다.
    """
    d_in, T = x_T.shape
    d_in_w, d_out = w_T.shape
    assert d_in == d_in_w, "x_T and w_T disagree on d_in"
    assert d_in % P == 0 and d_out % F_STAT == 0, "d_in and d_out must be multiples of 128"

    out_T = nl.ndarray((d_out, T), dtype=x_T.dtype, buffer=nl.shared_hbm)

    k_tiles = d_in // P
    m_tiles = d_out // F_STAT
    tok_block = F_MOV * PSUM_BANKS          # 한 번에 PSUM에 올릴 수 있는 토큰 수

    # 두 물리 코어가 출력 특징 타일을 나눠 맡는다. 가중치 스트림이 겹치지 않는다.
    n_prog = nl.num_programs()
    pid = nl.program_id(0)
    m_lo = (m_tiles * pid) // n_prog
    m_hi = (m_tiles * (pid + 1)) // n_prog

    for tb in range(_ceil_div(T, tok_block)):
        t0 = tb * tok_block
        t_sz = min(tok_block, T - t0)
        n_tiles = _ceil_div(t_sz, F_MOV)

        # 이 토큰 블록의 입력 전체를 SBUF에 올린다: [128, k_tiles, t_sz]
        x_sb = nl.ndarray((P, k_tiles, t_sz), dtype=x_T.dtype, buffer=nl.sbuf)
        for k in range(k_tiles):
            nisa.dma_copy(dst=x_sb[0:P, k, 0:t_sz], src=x_T[k * P:(k + 1) * P, t0:t0 + t_sz])

        for m in range(m_lo, m_hi):
            # 출력 특징 타일 m에 해당하는 가중치 열 묶음: [128, k_tiles, 128]
            w_sb = nl.ndarray((P, k_tiles, F_STAT), dtype=w_T.dtype, buffer=nl.sbuf)
            for k in range(k_tiles):
                nisa.dma_copy(
                    dst=w_sb[0:P, k, 0:F_STAT],
                    src=w_T[k * P:(k + 1) * P, m * F_STAT:(m + 1) * F_STAT],
                )

            # PSUM bank마다 따로 할당한다. 한 타일을 잘라 누산하면 칩에서 값이 틀어진다.
            acc = []
            for n in range(n_tiles):
                acc.append(nl.ndarray((F_STAT, F_MOV), dtype=nl.float32, buffer=nl.psum))

            # 가중치 타일 하나를 올려 두고 토큰 타일 여러 개를 흘려보낸다.
            for k in range(k_tiles):
                for n in range(n_tiles):
                    n0 = n * F_MOV
                    n_sz = min(F_MOV, t_sz - n0)
                    nisa.nc_matmul(
                        dst=acc[n][0:F_STAT, 0:n_sz],
                        stationary=w_sb[0:P, k, 0:F_STAT],
                        moving=x_sb[0:P, k, n0:n0 + n_sz],
                        accumulate=(k > 0),
                    )

            # PSUM(FP32)을 SBUF로 내리면서 출력 dtype으로 바꾼 뒤 HBM에 쓴다.
            y_sb = nl.ndarray((F_STAT, t_sz), dtype=x_T.dtype, buffer=nl.sbuf)
            for n in range(n_tiles):
                n0 = n * F_MOV
                n_sz = min(F_MOV, t_sz - n0)
                nisa.tensor_copy(dst=y_sb[0:F_STAT, n0:n0 + n_sz], src=acc[n][0:F_STAT, 0:n_sz])
            nisa.dma_copy(dst=out_T[m * F_STAT:(m + 1) * F_STAT, t0:t0 + t_sz], src=y_sb[0:F_STAT, 0:t_sz])

    return out_T
