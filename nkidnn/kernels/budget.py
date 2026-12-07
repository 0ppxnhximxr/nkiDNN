"""SBUF 예산 상수. 커널의 SBUF 계획 함수가 같이 쓴다(Trn2, NKI 0.8.0 고정).

SBUF_BYTES_TRN2: partition 하나에서 커널이 쓸 수 있는 SBUF 바이트(nl.tile_size.sbuf_fmax_bytes). 224 KiB가 아니다.
    칩 컴파일러의 SBUF 할당기가 쓰는 한도와 같다(컴파일 로그 "SB_Allocator: Available free byte per partition:212984").
    nl.tile_size.sbuf_fmax_bytes는 커널 밖(호스트)에서 읽으면 RuntimeError라, 호스트에서 계획을 미리 볼 때(예:
    cross_half_fits로 융합 크로스를 쓸지 정할 때) 이 상수를 쓴다. 커널 안에서는 sbuf_budget()으로 실제 값을 읽고
    이 상수와 같은지 확인한다(다르면 호스트의 미리 보기와 커널의 계획이 갈라진다).

넘치면 칩 컴파일이 실패하고(NCC_IBIR229, NCC_EGCA111 "Spilling is disabled for kernels" 등) 시뮬레이터는 잡지 못한다.
그래서 커널마다 SBUF 양을 세어 추적 단계에서 assert로 먼저 막는다. 할당기는 텐서마다 수명을 보고 자리를 다시 쓰므로
"커널이 잡는 버퍼의 합"은 실패 조건이 아니다(합이 한도를 넘어도 컴파일되는 구성이 많다). 세는 방식이 둘이다.

- 버퍼 합으로 막는 assert(예전부터 있던 것: ffn_plan/ffn_sbuf_bytes, ffn_fp8_plan, attn_front_plan/attn_front_sbuf_bytes,
  cross_half_plan): 보수적이다. 루프 안 임시값까지 넉넉히 더한 합을 한도와 비교하므로, 이 assert가 막는 구성 가운데
  실제로는 컴파일되는 것이 있을 수 있다(막는 쪽으로만 틀린다). 계획 함수는 합이 드는 다른 계획(작은 토큰 블록, 평균
  뺀 값 보관 끔)을 먼저 고르므로 자동 계획에서는 문제가 되지 않고, 인자를 손으로 준 구성만 막힐 수 있다.
- 함께 살 수밖에 없는 텐서로 막는 assert(K1 수정판: attention_fm의 attention_sbuf_need_bytes, attn_back_fm의
  attn_back_sbuf_need_bytes): 하한이다. 칩에서 컴파일되는 구성을 막지 않고, 칩 컴파일로 실패를 확인한 크기에서는 먼저
  멈춘다(각 함수의 설명에 잰 경계가 있다, scripts/remote/k1_compile_probe.py). 하한과 실제 필요량 사이의 좁은 구간은
  assert 없이 컴파일이 실패할 수 있다.

attention2.py(a2_sbuf_bytes)는 버퍼 합 방식이다. 예외(이 파일을 쓰지 않는 곳): block_tail.py는 동결이다. gemm.py는
커널 안에서 nl.tile_size.sbuf_fmax_bytes로 직접 예산을 센다(호스트 미리 보기가 없다).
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
