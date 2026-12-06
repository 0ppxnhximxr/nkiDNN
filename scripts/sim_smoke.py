"""NKI CPU 시뮬레이터 스모크 테스트.

시뮬레이터 환경이 살아 있는지, 그리고 Trn2 제약을 어디까지 잡아 주는지 확인한다.
실행: bash scripts/sim.sh scripts/sim_smoke.py

커널은 NAD `neuron-nki-writing` 스킬의 예제(simple_matmul, elementwise_exp) 패턴을
줄여 쓴 것이다. 성능은 보지 않는다. 시뮬레이터에는 성능 모델이 없다.
"""

import os
import sys

import ml_dtypes
import numpy as np

import nki
import nki.isa as nisa
import nki.language as nl

P_MAX = 128       # partition 차원 한도
F_STAT_MAX = 128  # nc_matmul stationary free 한도
F_MOV_MAX = 512   # nc_matmul moving free 한도
F_TILE = 2048     # elementwise용 free 타일 크기


def div_ceil(n, d):
    return (n + d - 1) // d


@nki.jit
def exp_kernel(x):
    """y = exp(x). x는 [P, F] HBM 텐서."""
    P, F = x.shape
    y = nl.ndarray((P, F), dtype=x.dtype, buffer=nl.shared_hbm)
    for p_idx in range(div_ceil(P, P_MAX)):
        p0 = p_idx * P_MAX
        p1 = min(p0 + P_MAX, P)
        for f_idx in range(div_ceil(F, F_TILE)):
            f0 = f_idx * F_TILE
            f1 = min(f0 + F_TILE, F)
            x_sb = nl.ndarray((P_MAX, F_TILE), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x_sb[0:p1 - p0, 0:f1 - f0], src=x[p0:p1, f0:f1])
            y_sb = nl.ndarray((P_MAX, F_TILE), dtype=x.dtype, buffer=nl.sbuf)
            nisa.activation(dst=y_sb[0:p1 - p0, 0:f1 - f0], data=x_sb[0:p1 - p0, 0:f1 - f0], op=nl.exp)
            nisa.dma_copy(dst=y[p0:p1, f0:f1], src=y_sb[0:p1 - p0, 0:f1 - f0])
    return y


@nki.jit
def matmul_kernel(lhs_T, rhs):
    """out[M, N] = lhs_T.T @ rhs. lhs_T는 [K, M], rhs는 [K, N]. PSUM 누산은 FP32."""
    K, M = lhs_T.shape
    _, N = rhs.shape
    out = nl.ndarray((M, N), dtype=lhs_T.dtype, buffer=nl.shared_hbm)
    for m_idx in range(div_ceil(M, F_STAT_MAX)):
        m0 = m_idx * F_STAT_MAX
        m1 = min(m0 + F_STAT_MAX, M)
        for n_idx in range(div_ceil(N, F_MOV_MAX)):
            n0 = n_idx * F_MOV_MAX
            n1 = min(n0 + F_MOV_MAX, N)
            acc = nl.ndarray((F_STAT_MAX, F_MOV_MAX), dtype=nl.float32, buffer=nl.psum)
            for k_idx in range(div_ceil(K, P_MAX)):
                k0 = k_idx * P_MAX
                k1 = min(k0 + P_MAX, K)
                lhs_sb = nl.ndarray((P_MAX, F_STAT_MAX), dtype=lhs_T.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=lhs_sb[0:k1 - k0, 0:m1 - m0], src=lhs_T[k0:k1, m0:m1])
                rhs_sb = nl.ndarray((P_MAX, F_MOV_MAX), dtype=rhs.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=rhs_sb[0:k1 - k0, 0:n1 - n0], src=rhs[k0:k1, n0:n1])
                # 첫 K 타일은 PSUM을 덮어쓰고, 이후 타일은 누산한다. memset이 필요 없다.
                nisa.nc_matmul(
                    dst=acc[0:m1 - m0, 0:n1 - n0],
                    stationary=lhs_sb[0:k1 - k0, 0:m1 - m0],
                    moving=rhs_sb[0:k1 - k0, 0:n1 - n0],
                    accumulate=(k_idx > 0),
                )
            # PSUM은 HBM으로 바로 못 나간다. SBUF를 거친다.
            res_sb = nl.ndarray((F_STAT_MAX, F_MOV_MAX), dtype=out.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=res_sb[0:m1 - m0, 0:n1 - n0], src=acc[0:m1 - m0, 0:n1 - n0])
            nisa.dma_copy(dst=out[m0:m1, n0:n1], src=res_sb[0:m1 - m0, 0:n1 - n0])
    return out


@nki.jit
def oversized_partition_kernel(x):
    """partition 256짜리 SBUF 타일. 하드웨어 한도(128)를 넘으므로 거부돼야 한다."""
    out = nl.ndarray((256, 8), dtype=x.dtype, buffer=nl.shared_hbm)
    tile = nl.ndarray((256, 8), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=tile, src=x[0:256, 0:8])
    res = nl.ndarray((256, 8), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=res, data=tile, op=nl.exp)
    nisa.dma_copy(dst=out[0:256, 0:8], src=res)
    return out


@nki.jit
def trn3_only_kernel(x):
    """nisa.exponential은 NeuronCore-v4(Trn3) 전용이다. Trn2 타깃에서는 거부돼야 한다."""
    out = nl.ndarray((128, 64), dtype=x.dtype, buffer=nl.shared_hbm)
    tile = nl.ndarray((128, 64), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=tile, src=x[0:128, 0:64])
    res = nl.ndarray((128, 64), dtype=nl.float32, buffer=nl.sbuf)
    nisa.exponential(dst=res, src=tile)
    nisa.dma_copy(dst=out[0:128, 0:64], src=res)
    return out


def check_exp_f32(rng):
    # P=130은 partition 타일 128 + 2로 나뉜다.
    x = rng.standard_normal((130, 300)).astype(np.float32)
    y = nki.simulate(exp_kernel)(x)
    np.testing.assert_allclose(np.asarray(y), np.exp(x), rtol=1e-5, atol=1e-6)
    return "shape (130, 300)"


def check_matmul_f32(rng):
    # K=200 -> 128+72, N=600 -> 512+88. 마지막 partial tile과 K 누산을 함께 본다.
    K, M, N = 200, 96, 600
    lhs_T = rng.standard_normal((K, M)).astype(np.float32)
    rhs = rng.standard_normal((K, N)).astype(np.float32)
    out = nki.simulate(matmul_kernel)(lhs_T, rhs)
    np.testing.assert_allclose(np.asarray(out), lhs_T.T @ rhs, rtol=1e-4, atol=1e-4)
    return f"K={K} M={M} N={N}"


def check_matmul_bf16(rng):
    K, M, N = 200, 96, 600
    bf16 = ml_dtypes.bfloat16
    lhs_T = rng.standard_normal((K, M)).astype(np.float32).astype(bf16)
    rhs = rng.standard_normal((K, N)).astype(np.float32).astype(bf16)
    out = nki.simulate(matmul_kernel)(lhs_T, rhs)
    out = np.asarray(out)
    # 기준값은 BF16으로 반올림된 입력을 FP32로 곱한 것. 출력의 BF16 반올림만 오차로 남는다.
    ref = lhs_T.astype(np.float32).T @ rhs.astype(np.float32)
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=4e-3, atol=1e-3)
    return f"output dtype {out.dtype}"


def expect_rejection(kernel, x):
    """커널이 예외로 거부되면 (True, 메시지), 그대로 실행되면 (False, '')."""
    try:
        nki.simulate(kernel)(x)
    except Exception as exc:  # 시뮬레이터가 던지는 예외 종류는 문서에 고정돼 있지 않다
        return True, f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}"
    return False, ""


def main():
    target = os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE", "(unset)")
    lnc = os.environ.get("NEURON_LOGICAL_NC_CONFIG", "(unset)")
    print(f"nki {getattr(nki, '__version__', '?')}  numpy {np.__version__}  ml_dtypes {ml_dtypes.__version__}")
    print(f"NEURON_PLATFORM_TARGET_OVERRIDE={target}  NEURON_LOGICAL_NC_CONFIG={lnc}")
    print("-" * 72)

    rng = np.random.default_rng(0)
    failed = 0

    for name, fn in (
        ("exp_f32", check_exp_f32),
        ("matmul_f32", check_matmul_f32),
        ("matmul_bf16", check_matmul_bf16),
    ):
        try:
            detail = fn(rng)
            print(f"PASS  {name:<22} {detail}")
        except Exception as exc:
            failed += 1
            print(f"FAIL  {name:<22} {type(exc).__name__}: {str(exc).strip().splitlines()[0][:160]}")

    print("-" * 72)
    # 아래 둘은 합격·불합격이 아니라 시뮬레이터가 무엇을 잡아 주는지에 대한 기록이다.
    x = rng.standard_normal((256, 64)).astype(np.float32)
    rejected, msg = expect_rejection(oversized_partition_kernel, x)
    print(f"INFO  partition 256           {'rejected -> ' + msg if rejected else 'ACCEPTED (not checked by simulator)'}")
    rejected, msg = expect_rejection(trn3_only_kernel, x)
    print(f"INFO  nisa.exponential        {'rejected -> ' + msg if rejected else 'accepted'}  [target={target}]")

    print("-" * 72)
    print("RESULT:", "FAILED" if failed else "OK", f"({failed} failed)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
