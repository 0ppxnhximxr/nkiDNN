"""SBUF 예산 상수. 커널의 SBUF 계획 함수가 같이 쓴다(Trn2, NKI 0.8.0 고정).

SBUF_BYTES_TRN2: partition 하나에서 커널이 쓸 수 있는 SBUF 바이트(nl.tile_size.sbuf_fmax_bytes). 224 KiB가 아니다.
    nl.tile_size.sbuf_fmax_bytes는 커널 밖(호스트)에서 읽으면 RuntimeError라, 호스트에서 계획을 미리 볼 때(예:
    cross_half_fits로 융합 크로스를 쓸지 정할 때) 이 상수를 쓴다. 커널 안에서는 sbuf_budget()으로 실제 값을 읽고
    이 상수와 같은지 확인한다(다르면 호스트의 미리 보기와 커널의 계획이 갈라진다).

넘치면 컴파일러 할당기가 NCC_INLA001로 죽고 시뮬레이터는 잡지 못한다. 그래서 커널마다 계획 함수로 SBUF 양을 세어
추적 단계에서 assert로 먼저 막는다.

예외(이 파일을 쓰지 않는 곳): attention2.py는 K2 트랙이 옮긴다. block_tail.py는 동결이다. gemm.py는 커널 안에서
nl.tile_size.sbuf_fmax_bytes로 직접 예산을 센다(호스트 미리 보기가 없다).
"""

SBUF_BYTES_TRN2 = 212984


def sbuf_budget():
    """커널 안(추적 중)에서 부른다: partition당 SBUF 예산(nl.tile_size.sbuf_fmax_bytes). 호스트 상수와 같아야 한다."""
    import nki.language as nl
    b = nl.tile_size.sbuf_fmax_bytes
    assert b == SBUF_BYTES_TRN2, (
        f"nl.tile_size.sbuf_fmax_bytes = {b} != SBUF_BYTES_TRN2 = {SBUF_BYTES_TRN2}: update nkidnn/kernels/budget.py "
        "(host-side plan previews must match the kernel's budget)")
    return b
