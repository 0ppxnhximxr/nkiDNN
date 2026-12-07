"""DiT 블록의 크로스 어텐션 절반을 한 커널로 융합한다(특징 우선 배치).

    h   = LayerNorm(x) * (1 + scale) + shift                  # affine 없는 LayerNorm, 샘플별 변조
    q   = RMSNorm_head(W_q h) * w_qn                           # head별 RMSNorm(학습 가중치)
    o   = softmax(s * q . K - C') [V]                          # 프롬프트 K, V(K에는 호출자가 k_norm을 걸었다)
    out = x + gate * (W_o o)

attn_front_fm(q만) -> attention_fm -> attn_back_fm 세 커널과 같은 계산이다. q와 o는 SBUF에만 있고 HBM에
내려가지 않는다. HBM 트래픽은 x 두 번 읽기, out 한 번 쓰기, 가중치를 토큰 블록마다 한 번씩 읽기, K/V 한 번 읽기뿐이다.

배치
    x_T [D, T] bf16 또는 fp32 (T = B*L, 샘플마다 토큰이 연속) scale1p, shift, gate [B, D] fp32
        fp32면 LayerNorm 통계와 residual 덧셈을 반올림하지 않은 잔차로 하고 fp32로 쓴다. 평균 뺀 값은 x 버퍼에
        제자리로 쓰고(_LN.inplace), 결과는 residual 재적재 칸에 제자리로 쓴다(SBUF는 bf16 판보다 적다). 블록당 HBM
        트래픽이 22 -> 28 MiB로 늘어(x 두 번 읽기와 저장이 두 배) O 구간(가중치·재적재·저장이 몰리는 곳)이 DMA에
        묶이므로 fp32 기본값(X32_CROSS)은 DMA를 A 구간으로 옮긴다: LN x는 그 LN을 하는 주기의 A 구간 앞쪽에 8조각으로
        (앞 LN의 정규화가 끝난 뒤라 제자리 쓰기와 겹치지 않는다), residual 재적재는 6칸·4타일 앞으로 늘리고 O 블록
        첫 재적재 넷은 A 구간에 미리, 재적재를 같은 Sync 명령 줄의 저장보다 먼저 낸다(저장은 비우기를 기다리므로 그
        뒤에 선 재적재가 다음 비우기를 늦췄다). bf16 잔차의 명령과 출력은 fp32 경로를 넣기 전과 같다.
    wq_t = cross_tile_weight(q_proj.weight)  [F/128, 128, D/128, 128]  행 순서 그대로(RoPE가 없어 짝 배치가 필요 없다)
    wo_t = cross_tile_weight(output_proj.weight) [D/128, 128, F/128, 128]
    k_T [B*F, N] bf16 (샘플 우선, attention_fm과 같다)       v [N, B*F] bf16 (토큰 우선)
    score_bias [1] fp32 = cross_score_bias(C) = -C'. C'는 C를 ln2 배수로 올린 값(attention_fm과 같은 올림).
    실행 중 값이라 블록마다 C가 달라도 컴파일된 커널 하나를 같이 쓴다.
    head_dim은 128의 약수, D와 F는 128의 배수, N >= 1, T >= 1 아무 값. 0으로 채운 context 토큰도 가중치를 받는다(마스크 없음).

토큰 블록 순서(코어마다 토큰을 연속 구간으로 나누고, 그 안을 512 토큰 블록으로 자른다)
    블록 i의 단계: LN(i) -> Q(i) -> RMS(i) -> A(i) -> O(i). TE 프로그램은 "주기" 단위다(nb = 코어의 블록 수).
        프롤로그  LN(0)  (Tensor Engine이 놀 때라 합과 fp32 제곱합을 행렬곱으로)
        주기 -1   Q(0) 타일 16개. 그동안 LN(1)(역시 행렬곱 통계, 아직 비어 있는 점수 bank에서)
        주기 i    A 구간: 출력 타일 t마다 [MM1(pair), 채움 조각, MM2(pair)] x pair 수. 채움 = Q(i+1)의 타일 t
                  O 구간: O(i)의 출력 타일 16개
                  그동안 VectorE/ScalarE가 LN(i+2), RMS(i+1), A(i)의 exp와 정규화, O(i) 비우기를 한다.
        끝        주기 nb-2에는 O 구간이 없고, 마지막 주기의 A 구간 채움이 O(nb-2) 타일이다(그다음 O(nb-1)).
    - A와 Q를 섞는 이유: exp(ScalarE)가 그 단계의 행렬곱보다 오래 걸린다(query 128개 unit 둘, key 512개: exp
      명령 하나 약 1.1 us, MM1+MM2 행렬곱 16개 약 0.9 us). MM1 뒤에 채움 조각(행렬곱 8개, 1.7 us)을 넣고 MM2를
      내면 Tensor Engine이 exp를 기다리지 않는다. 마지막 블록은 섞을 Q가 없어 처음에는 exp에 묶여 pair마다
      3.2 us(행렬곱 0.9 us)가 걸렸다. 그래서 앞 블록 O를 마지막 주기로 미뤄 채움으로 쓴다(o 두 번째 벌은 그때
      쓰이지 않는 hn 버퍼).
    - O(i)는 모든 head의 o가 있어야 시작할 수 있어(F 축 수축) A(i) 다음에 둔다. Q(i+1)의 RMS 마무리(q 쓰기)는
      같은 타일의 A(i) MM1 뒤에 오므로 q 버퍼 하나를 head 단위로 덮어 쓴다.
    - LN(i+2): 통계 앞부분(x 합, 평균, 평균 뺀 값)은 A 구간에, 제곱합부터 정규화까지는 O 구간에 둔다. A 구간은
      ScalarE가 exp로 바쁘고 O 구간은 ScalarE가 논다. x(LN 입력 2 MiB)는 한 주기 앞의 O 구간에 조각내어 미리
      싣는다(평균 뺀 값을 남기므로 그때 x는 비어 있다). 주기 첫머리에 한꺼번에 내면 같은 software DGE 큐의 가중치가
      그 뒤에서 기다려 Tensor Engine이 주기마다 약 7 us 섰다.
    - 블록은 512 토큰이어야 한다. 가중치를 블록마다 다시 읽으므로 256 블록은 가중치 DMA가 병목이다(T=4096에서
      앞 블록만 256이어도 0.648 -> 0.70 ms).
    - 엔진별 프로그램 순서는 "그 일이 실제로 준비되는 TE 시점"에 맞춰 넣는다(_Prog). 엔진 큐는 순서대로 실행되므로
      아직 준비 안 된 일을 앞에 두면 뒤의 준비된 일까지 막힌다(첫 판에서 q 쓰기가 GpSimd rsqrt를 기다리며 VectorE
      큐를 막아 어텐션 정규화가 밀렸고, O_aug bank가 늦게 비어 MM2가 섰다). 그래서 RMS 마무리, 어텐션 정규화, O
      비우기는 몇 슬롯 늦춰 넣는다. 늦춘 읽기가 PSUM bank의 다음 쓰기보다 뒤로 가면 덮어쓴 값을 읽으므로(프로그램
      순서가 곧 의미다) bank를 다음 사용자에게 줄 때 그 bank를 읽는 미뤄 둔 일을 먼저 낸다(_Prog.force).
    - ScalarE에서 rsqrt를 쓰지 않는다. rsqrt는 exp와 다른 활성 함수 표에 있어서 exp 사이에 끼우면 표를 매번 다시
      싣는다(1.28 us, 첫 판에서 블록당 33번). rstd는 ScalarE exp(-0.5 ln(x+eps))(ln과 exp는 같은 표, 칩 최대
      상대 오차 3.9e-6) 또는 GpSimd rsqrt(1 ULP, 입력은 VectorE가 PSUM에서 꺼낸다)로 구한다. square, copy는 모든
      표에 있다. VectorE에는 power가 없다(tensor_tensor power는 GpSimd로 내려가 [128, 512]에 68 us).
    - DMA 큐: 가중치와 x는 software DGE(GpSimd), residual 재적재·출력 저장·K·변조 벡터는 Sync 하드웨어 DGE.
      ScalarE 큐(하드웨어 DGE)에 DMA를 두면 그 DMA가 버퍼를 기다리는 동안 ScalarE 명령 큐가 막힌다.
      V는 [V | 1] 칸 배치라 바로 실으면 DMA가 256 B씩 끊겨 느리므로(하나에 15-20 us) 프롤로그에 비어 있는
      o_sb/q_sb에 촘촘히 싣고 VectorE 복사로 옮긴다.

PSUM 계획(partition당 2 KiB bank 8개, 주소를 직접 정한다)
    bank 0-2  proj   Q/O projection 누산 [128, <=512] fp32, 세 개를 돌려 쓴다(Q 타일은 RMS 마무리까지 잡힌다)
    bank 3    misc   LayerNorm 통계(s1 -> SBUF로 -mean 복사 -> s2 -> rstd)와 head별 제곱합(블록 대각 1/dh 행렬곱).
                     쓰기와 그 읽기를 한 단계에 묶어 낸다(사이에 다른 사용자가 끼면 남의 값을 읽는다)
    bank 4-5  score  MM1 점수 [128 key, key 타일 <=4, 128 query], unit 둘(bank마다 하나). exp 한 명령이 둘을 덮는다.
                     주기 -1(어텐션 전)에는 bank 4가 LN(1)의 통계를 쌓는다(타일마다 나눈 fp32 제곱합 누산)
    bank 6, 7 oaug   MM2 누산 O_aug [query, dh+1], unit마다 bank 하나. 마지막 열이 softmax 분모다
    컴파일러는 한 bank에 살아 있는 누산 그룹이 둘이면 거부한다(NCC_ISCH713). 그래서 누산 그룹(projection, O_aug,
    LN 합)은 bank마다 하나다. 누산하지 않는 단일 행렬곱(MM1 점수)은 한 bank에 여럿 둘 수 있다.
    앞뒤 단계(셀프 어텐션 출력 projection, FFN 절반, 다음 블록 q/k/v projection)를 이 구조에 붙일 때도 같은 원칙을
    쓴다: 누산 bank는 projection 링 하나를 모든 선형층이 같이 쓰고(한 번에 한 선형층만 TE에 있다), 짧게 쓰는 통계
    bank와 어텐션 bank는 단계마다 고정한다. FFN 은닉(4D)의 W1 출력은 같은 링으로 비우면 된다(ffn.py와 같은 흐름).

SBUF 계획(partition당, Anima D=F=2048, dh=128, N=512, tok_block 512, 코어당 샘플 1개)
    K 16 KiB, [V|1] 18 KiB(프롬프트 K/V는 커널 내내 둔다), x 16, 평균 뺀 값(fp32) 32, hn 2벌 32, q 16, o 16,
    가중치 링 16, 나머지 임시값 약 40 -> 추정 205 KiB(cross_half_sbuf_bytes). cross_half_plan이 SBUF
    (nl.tile_size.sbuf_fmax_bytes)에 맞게 keep_d(평균 뺀 값 보관)와 hn 벌 수를 고르고(코어당 샘플이 둘이면 keep_d를
    끈다), 커널은 넘치면 assert로 멈춘다(넘치면 컴파일러가 NCC_INLA001로 죽고 시뮬레이터는 잡지 못한다).

측정(2026-12-07, Trn2, 논리 코어 0, nrtpy device 모드 50회, 90 s 쉰 뒤, scripts/remote/cross_half_final.sh)
    T=4096 B=1: 최소 0.642 ms / 평균 0.649 ms(피크의 85.1%, 이상값 0.546 ms). MFU 86.6%, Tensor Engine 활성 94.9%,
        VectorE 69.5%, ScalarE 67.9%, GpSimd 31.8%, 스로틀 평균 한도 0.934(50% 제한 창 5.0%).
        세 커널 경로는 0.327 + 0.178 + 0.246 = 0.752 ms(같은 방식, 커널 전환 비용 제외).
    T=8192 B=2: 최소 1.230 ms / 평균 1.238 ms(88.9%, 이상값 1.093 ms). MFU 91.3%, Tensor Engine 97.9%, VectorE 79.6%,
        ScalarE 77.6%, 스로틀 한도 0.962(50% 창 2.7%). 세 커널 경로는 0.600 + 0.330 + 0.467 = 1.397 ms.
    남은 차이(T=4096, 프로파일에서 읽은 값과 그로부터의 추정): 런타임 시작부 약 12.5 us(커널마다 있다) 뒤 첫 LN
    사슬(첫 x 2 MiB 적재 약 15 us, 통계·정규화 약 25 us) 동안 Tensor Engine이 거의 논다. 이상값 밖의 행렬곱(head별
    제곱합 13.6 us, LN 통계, 첫 두 블록의 fp32 제곱합)이 추정 약 35 us, 정상 구간의 남은 정지가 약 14 us, 끝의
    비우기가 약 5 us다.

나중에 붙일 단계를 위해 단계별 조각(_LN, _Stream, _Attn, RMS/O 비우기 함수)을 분리해 두었다. 각 조각은 자기 SBUF를
생성자에서 잡고, PSUM은 위 고정 bank를 인자로 받는다.
"""

import math

import nki
import nki.isa as nisa
import nki.language as nl

from nkidnn.kernels.attn_proj import F_MOV, P, W_CHUNK_TILES, _cdiv, _dma_kw, _segments, attn_tile_weight
from nkidnn.kernels.budget import SBUF_BYTES_TRN2, sbuf_budget

LN2 = math.log(2.0)
QU = 128                  # 어텐션 unit 하나의 query 수(O_aug 누산 그룹 하나 = bank 하나)
# fp32 잔차에서 x_dma, x0_dma="auto"의 값(LN x 적재, 첫 블록 x 적재의 DMA 경로)
X32_X_DMA = None
X32_X0_DMA = None
X32_OUT_DMA = "same"       # fp32 잔차의 출력 저장 경로(out_dma="auto"). "same"은 io_dma와 같은 큐
# fp32 잔차에서 x_dma_split, io_dma, x32_load, x32_a_shift의 "auto" 값(칩 측정으로 정했다. res32 보고 참고)
X32_CROSS = {"x_dma_split": 8, "io_dma": "static", "x32_load": "a", "x32_a_shift": 0.15, "io_slots": 6,
             "xr_ahead": 4, "xr_early": True, "xr_first": True}


# ---------------------------------------------------------------------------
# 호스트 쪽 도우미
# ---------------------------------------------------------------------------

def cross_tile_weight(w):
    """q_proj.weight 또는 output_proj.weight [d_out, d_in] (NumPy) -> [d_out/128, 128, d_in/128, 128].

    행 순서는 바꾸지 않는다(attn_tile_qk_weight와 다르다). w_t[o, p, k, i] = W[o*128 + i, k*128 + p].
    """
    return attn_tile_weight(w)


def cross_round_score_max(score_max):
    """C -> C'(ln2 배수로 올림). 0으로 채운 key의 확률 exp(-C')가 2의 거듭제곱이 되어 bf16 반올림 오차가 없다."""
    return math.ceil(float(score_max) / LN2) * LN2


def cross_score_bias(score_max):
    """커널 입력 score_bias: [-C'] (fp32, 모양 [1])."""
    import numpy as np
    return np.array([-cross_round_score_max(score_max)], dtype=np.float32)


def _score_shape(n_ctx):
    """(unit의 query 수, 한 단계의 key 타일 수). unit 하나의 점수 [128 key, key 타일, 128 query]가 PSUM bank 하나다.

    key가 512개를 넘으면 unit이 key 단계 여러 개를 돌며 같은 O_aug 그룹(자기 bank)에 누산한다.
    """
    return QU, min(_cdiv(n_ctx, P), F_MOV // QU)


def cross_half_sbuf_bytes(D, F, head_dim, n_ctx, n_samples, tok_block, keep_d, n_hn, w_ring, out_bytes=2,
                          x_bytes=2, n_io=3, n_out=None):
    """partition당 SBUF 사용량 추정(바이트). 커널이 잡는 버퍼를 그대로 센다(임시값은 넉넉히).

    x_bytes: 잔차 원소 크기(bf16 2, fp32 4). fp32 잔차의 평균 뺀 값은 x 버퍼에 제자리로 쓴다(_LN.inplace).
    잔차와 출력이 둘 다 fp32면 residual 재적재 칸에 결과를 제자리로 쓴다(출력 스테이징을 따로 잡지 않는다).
    n_io: residual 재적재 칸 수. n_out: 출력 스테이징 칸 수(None이면 n_io. 계획을 고정한 검증 변형만 줄인다).
    """
    io_alias = x_bytes == 4 and out_bytes == 4
    n_out = n_io if n_out is None else n_out
    Dt, Ft = D // P, F // P
    hpt = P // head_dim
    H = Ft * hpt
    nkt = _cdiv(n_ctx, P)
    vrow = _cdiv(head_dim + 1, 16) * 16
    qu, s_kt = _score_shape(n_ctx)
    tb = tok_block
    keep_sep = keep_d and x_bytes != 4
    return (n_samples * H * n_ctx * 2                 # K (head마다 128행 타일)
            + n_samples * nkt * H * vrow * 2          # [V | 1]
            + x_bytes * Dt * tb                       # x (LN 입력, 잔차 dtype)
            + (4 * Dt * tb if keep_sep else 0)        # 평균 뺀 값 fp32
            + 4 * 4 * tb + 2 * 4 * tb                 # -mean, 합, 제곱합, rstd (fp32), hi/lo (bf16)
            + 4 * tb * 4                              # LN 임시값(제곱, 정규화 값, 분산) fp32
            + n_hn * 2 * Dt * tb                      # hn
            + 2 * Ft * tb * 2                         # q, o
            + w_ring * W_CHUNK_TILES * P * 2          # 가중치 링(Q, O 공용)
            + 2 * (2 * tb + 4 * tb + 4 * tb)          # RMS 제곱(bf16), rstd, 분산(fp32) 두 벌
            + 2 * 2 * s_kt * qu * 2                   # P^T (unit 둘) 두 벌
            + 4 * 2 * head_dim * 2 + 64               # 정규화한 o 타일(전치 대기), 역수
            + n_io * x_bytes * tb + (0 if io_alias else n_out * out_bytes * tb)   # residual 재적재, 출력 스테이징
            + 2 * P * 2 + P * 4                       # 1 행렬(bf16, 블록 대각 포함), fp32 1 행렬
            + 4 * (3 * n_samples * Dt + 4))           # 변조 벡터 등


def cross_half_plan(D, F, head_dim, n_ctx, n_samples, tok_block=512, keep_d=None, n_hn=None, w_ring=4,
                    budget=SBUF_BYTES_TRN2, out_bytes=2, x_bytes=2, n_io=3, pin_out_bytes=None):
    """(keep_d, n_hn, bytes). 지정하지 않은 값은 SBUF에 들어가는 빠른 쪽부터 고른다.

    pin_out_bytes: 계획 고정. 주면 (keep_d, n_hn)은 출력 원소가 이 크기일 때(실제 구성)의 값으로 고르고, 돌려주는
    바이트는 out_bytes(검증 변형의 실제 출력)로 센다(ffn.ffn_plan과 같다).
    """
    pb = out_bytes if pin_out_bytes is None else pin_out_bytes
    opts = [(kd, nh) for kd in ([keep_d] if keep_d is not None else [True, False])
            for nh in ([n_hn] if n_hn is not None else [2, 1])]
    opts.sort(key=lambda o: (not o[0]) * 1 + (o[1] == 1) * 2)    # keep_d를 먼저 포기하고 hn 두 벌을 지킨다
    for kd, nh in opts:
        if cross_half_sbuf_bytes(D, F, head_dim, n_ctx, n_samples, tok_block, kd, nh, w_ring, pb, x_bytes,
                                 n_io) <= budget:
            return kd, nh, cross_half_sbuf_bytes(D, F, head_dim, n_ctx, n_samples, tok_block, kd, nh, w_ring,
                                                 out_bytes, x_bytes, n_io)
    kd, nh = opts[-1]
    return kd, nh, cross_half_sbuf_bytes(D, F, head_dim, n_ctx, n_samples, tok_block, kd, nh, w_ring, out_bytes,
                                         x_bytes, n_io)


def cross_half_fits(D, F, head_dim, n_ctx, batch, tok_block=512, w_ring=4, cores=2, budget=SBUF_BYTES_TRN2,
                    x_bytes=2):
    """호스트에서 미리 본다: 이 크기를 cross_half_fm이 SBUF에 담을 수 있는가.

    프롬프트 K/V를 커널 내내 SBUF에 두므로 context가 길면 넘친다(Anima 크기에서 512토큰은 들어가고
    600토큰은 넘는다). 넘치면 커널이 assert로 멈추므로, 호출 쪽이 이 함수로 먼저 보고 세 커널 경로
    (attn_front_fm -> attention_fm -> attn_back_fm)로 돌린다. cores는 통과를 나눠 맡는 물리 코어 수
    (LNC)이고, 코어 하나가 맡는 샘플 수는 batch / cores를 올림한 값이다. x_bytes: 잔차 원소 크기(fp32 잔차면 4).
    """
    n_samples = max(1, -(-batch // cores))
    ob = 4 if x_bytes == 4 else 2
    return cross_half_plan(D, F, head_dim, n_ctx, n_samples, tok_block, w_ring=w_ring, budget=budget, out_bytes=ob,
                           x_bytes=x_bytes)[2] <= budget


def _cross_blocks(T, tok_block, first_block):
    """코어마다 토큰을 연속 구간으로 나누고(64 단위) 토큰 블록 목록을 만든다.

    first_block: None이면 모두 tok_block. 정수면 첫 블록만 그 크기. 튜플이면 앞 블록들이 차례로 그 크기다(예:
    (256, 256): 첫 LN이 짧아 Tensor Engine이 일찍 시작하고, 둘째 블록도 작아 Q(0)만 있는 주기에 LN(1)이 숨는다).
    """
    n_prog = nl.num_programs()
    pid = nl.program_id(0)
    per_core = _cdiv(_cdiv(T, n_prog), 64) * 64
    t_lo = min(T, pid * per_core)
    t_hi = min(T, t_lo + per_core)
    if first_block is None:
        heads = ()
    elif isinstance(first_block, (tuple, list)):
        heads = tuple(first_block)
    else:
        heads = (first_block,)
    blocks = []
    t = t_lo
    while t < t_hi:
        sz = heads[len(blocks)] if len(blocks) < len(heads) else tok_block
        sz = min(sz, t_hi - t)
        blocks.append((t, sz))
        t += sz
    return blocks


# ---------------------------------------------------------------------------
# 프로그램 순서 짜기
# ---------------------------------------------------------------------------

class _Prog:
    """Tensor Engine 슬롯 단위로 프로그램 순서를 만든다.

    슬롯 하나 = TE 명령 몇 개(te) + 그 뒤에 낼 다른 엔진 일(post, side). later(fn, n)은 지금부터 n 슬롯 뒤의
    post에 fn을 넣는다. spread()는 LN 단계 같은 일을 여러 슬롯의 side에 펼친다. 모든 일을 붙인 뒤 emit()으로
    한꺼번에 낸다(그 순서가 엔진별 명령 순서가 된다).
    """

    def __init__(self):
        self.slots = []
        self.pending = []     # (슬롯 번호, fn, key)

    def te(self, fns):
        self.slots.append({"te": list(fns), "post": [], "side": []})
        idx = len(self.slots) - 1
        keep = []
        for due, fn, key in self.pending:
            if due <= idx:
                self.slots[idx]["post"].append(fn)
            else:
                keep.append((due, fn, key))
        self.pending = keep
        return idx

    def now(self, fn):
        """마지막 슬롯 바로 뒤에 낸다."""
        if not self.slots:
            self.te([])
        self.slots[-1]["post"].append(fn)

    def tail(self, fn):
        """마지막 슬롯의 모든 일(펼쳐 둔 side 포함) 뒤에 낸다. 앞 단계가 다 읽은 뒤에 버퍼를 덮어쓰는 일(다음
        블록 x 적재 등)에 쓴다. now()는 같은 슬롯의 side보다 먼저 나가므로 그런 일에 쓰면 안 된다."""
        if not self.slots:
            self.te([])
        self.slots[-1]["side"].append(fn)

    def later(self, fn, n, key=None):
        """n 슬롯 뒤에 낸다. key를 주면 force(key)가 그 전에 불릴 때 바로 낸다(버퍼를 다시 쓰기 전에 읽기를 끝내게)."""
        if n <= 0:
            self.now(fn)
        else:
            self.pending.append((len(self.slots) - 1 + n, fn, key))

    def force(self, key):
        """key로 미뤄 둔 일을 지금 낸다. 같은 버퍼(PSUM bank 등)를 다음 사용자에게 넘기기 직전에 부른다."""
        hit = [(due, fn, k) for due, fn, k in self.pending if k == key]
        if hit:
            self.pending = [x for x in self.pending if x[2] != key]
            for _, fn, _ in sorted(hit, key=lambda x: x[0]):
                self.now(fn)

    def spread(self, fns, lo, hi):
        """fns를 슬롯 [lo, hi)의 side에 고르게 펼친다."""
        if not fns:
            return
        if not self.slots:
            self.te([])
        hi = max(1, min(hi, len(self.slots)))
        lo = max(0, min(lo, hi - 1))
        n = hi - lo
        for i, fn in enumerate(fns):
            self.slots[lo + (i * n) // len(fns)]["side"].append(fn)

    def flush(self):
        """남은 later 일을 마지막 슬롯 뒤에 붙인다."""
        if not self.slots:
            self.te([])
        for _, fn, _ in sorted(self.pending, key=lambda x: x[0]):
            self.slots[-1]["post"].append(fn)
        self.pending = []

    def emit(self):
        for s in self.slots:
            for fn in s["te"]:
                fn()
            for fn in s["post"]:
                fn()
            for fn in s["side"]:
                fn()


# ---------------------------------------------------------------------------
# 단계별 조각
# ---------------------------------------------------------------------------

def _rstd(dst, src, scale, eps, mode, tmp):
    """dst = (src * scale + eps)^(-1/2). src는 PSUM [P, n] fp32. ScalarE rsqrt는 쓰지 않는다(표 바꿈, 모듈 설명).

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


class _Stream:
    """(가중치, 출력 타일, 수축 타일 수) 목록을 TE 순서대로 흘린다. 링 버퍼로 nr-1 덩어리 앞서 싣는다.

    w 배치는 [n_out, 128, n_k, 128]. 한 덩어리(최대 W_CHUNK_TILES 수축 타일, partition당 4 KiB)가 DMA 하나다.
    item()은 다음 항목의 행렬곱을 하나씩 내는 함수 목록을 돌려준다(다른 일 사이에 나눠 넣을 수 있다).
    """

    def __init__(self, items, ring, dma=None):
        self.ring = ring
        self.nr, self.kc = ring.shape[1], ring.shape[2]
        self.dma = _dma_kw(dma)
        self.loads = []
        self.chunks = []
        for w, o, n_k in items:
            ids = []
            for c in range(_cdiv(n_k, self.kc)):
                k0 = c * self.kc
                ids.append(len(self.loads))
                self.loads.append((w, o, k0, min(self.kc, n_k - k0)))
            self.chunks.append(ids)
        self.issued = 0
        self.next = 0
        for _ in range(min(self.nr - 1, len(self.loads))):
            self._issue()

    def _issue(self):
        i = self.issued
        w, o, k0, ksz = self.loads[i]
        nisa.dma_copy(dst=self.ring[0:P, i % self.nr, 0:ksz, 0:P], src=w[o, 0:P, k0:k0 + ksz, 0:P], **self.dma)
        self.issued += 1

    def item(self, mov_sb, n_tok, acc):
        """acc[0:P, 0:n_tok] = sum_k ring^T mov_sb[:, k, 0:n_tok] (n_tok <= 512). 행렬곱 하나당 함수 하나."""
        ids = self.chunks[self.next]
        self.next += 1
        fns = []
        for li in ids:
            _, _, k0, ksz = self.loads[li]
            for kk in range(ksz):
                def fn(li=li, kk=kk, k=k0 + kk):
                    if kk == 0 and self.issued < len(self.loads):
                        self._issue()          # 이 덩어리를 쓰기 시작할 때 다음 덩어리를 싣는다(직전 슬롯이 빈다)
                    nisa.nc_matmul(dst=acc[0:P, 0:n_tok], stationary=self.ring[0:P, li % self.nr, kk, 0:P],
                                   moving=mov_sb[0:P, k, 0:n_tok], accumulate=(k > 0))
                fns.append(fn)
        return fns


class _LN:
    """특징 우선 LayerNorm + 변조(ffn.py / attn_proj._LayerNormFM과 같은 산법), 단계 함수로 쪼갠 판.

    평균은 PSUM에서 SBUF(-mean, fp32)로 한 번 옮겨 PSUM bank를 곧바로 비운다. 분산은 평균을 뺀 값의 제곱합(fp32)이다.
    mode "pe": 합을 1 행렬 행렬곱으로(제곱합은 fp32 행렬곱). Tensor Engine이 노는 첫 블록용.
    mode "fold": VectorE가 특징 타일을 fp32로 먼저 더하고 hi+lo 두 조각만 행렬곱한다(통계당 2번).
        sum_pe=True면 x 합만 1 행렬 행렬곱(D/128번, bf16 x라 정확하다)으로 해 VectorE 일을 줄인다.
    steps()는 [(종류, fn)]을 돌려준다. "a"는 x 합과 평균 뺀 값(ScalarE를 안 쓴다), "b"는 제곱합부터 정규화까지다.
    """

    def __init__(self, x_T, L, eps, s1p_sb, shift_sb, tbm, keep_d, x_split, ones, ones32, ln_ps,
                 rstd_mode, x_dma=None, sum_pe=False):
        """ln_ps(n) -> PSUM [P, n] fp32 보기(통계를 쌓을 bank). steps()에서 블록마다 바꿀 수 있다."""
        D, T = x_T.shape
        self.x_T, self.D, self.T, self.Dt, self.L, self.eps = x_T, D, T, D // P, L, eps
        self.s1p_sb, self.shift_sb = s1p_sb, shift_sb
        self.keep_d, self.split = keep_d, x_split
        self.ones, self.ones32, self.ps = ones, ones32, ln_ps
        self.rstd_mode, self.sum_pe = rstd_mode, sum_pe
        self.dma = _dma_kw(x_dma)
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
        # 그 타일을 읽은 뒤에야 실을 수 있다(커널의 일정이 맞춘다).
        self.inplace = keep_d and self.x32
        if self.inplace:
            self.d_sb = self.x_sb
        else:
            self.d_sb = nl.ndarray((P, self.Dt, tbm), dtype=fp32, buffer=nl.sbuf) if keep_d else None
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
        """d_k = x_k - mean (fp32). keep이면 d_sb에 남긴다."""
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
        load_kw = [self.dma] if load_dma is None else [_dma_kw(m) for m in load_dma]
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

        def rstd():
            _rstd(self.rstd[0:P, 0:tb], ps, 1.0 / self.D, self.eps, self.rstd_mode, self.var[0:P, 0:tb])

        if mode == "pe":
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
                    rstd()
                out.append(("b", stats2))
        else:
            if self.sum_pe:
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
                rstd()
            out += [("b", s2_prep), ("b", s2)]
        if mode == "pe" and own:
            out.append(("b", rstd))
        segs = _segments(t0, tb, self.L)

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


class _Attn:
    """SBUF에 올린 프롬프트 K/V에 대한 softmax 어텐션 단계(attention_fm 빠른 경로와 같은 계산).

    unit = (head, 샘플, query 구간 <= 128). 같은 출력 타일의 unit을 둘씩 묶어(pair) 한 단계에서 같이 한다.
    단계 = (pair, key 타일 묶음 <= 4).
        MM1  S^T[key, q] = K_h^T q        stationary = K 타일 [128 특징행, <=128 key], moving = q [128 특징행, w]
             dh < 128이면 K 타일의 다른 head 행이 0이라 head 하나만 수축된다(partition 오프셋이 필요 없다).
        exp  P^T = exp(s * S^T + bias)    bias = -C' (실행 중 값, [P, 1]). pair의 점수 두 bank를 명령 하나로
        MM2  O_aug[q, :] += P^T^T [V | 1]   마지막 열이 분모. unit마다 O_aug bank 하나(6, 7)
        끝   o = O_aug[:, :dh] * (1 / O_aug[:, dh]) -> bf16 -> DMA 전치로 o_sb[head 행, 타일, 토큰]에 쓴다
    """

    def __init__(self, k_sb, v_sb, q_sb, o_sb, bias_sb, s_ps, oa_ps, H, nkt, kr_last, dh, scale, s_kt,
                 epi_engine="scalar"):
        self.k_sb, self.v_sb, self.q_sb, self.o_sb, self.bias = k_sb, v_sb, q_sb, o_sb, bias_sb
        self.s_ps, self.oa = s_ps, oa_ps
        self.H, self.nkt, self.kr_last, self.dh, self.scale = H, nkt, kr_last, dh, float(scale)
        self.s_kt, self.epi = s_kt, epi_engine
        self.groups = [(kt0, min(s_kt, nkt - kt0)) for kt0 in range(0, nkt, s_kt)]
        self.p_sb = nl.ndarray((P, 4, s_kt * QU), dtype=nl.bfloat16, buffer=nl.sbuf)   # [단계 두 벌 x unit 둘]
        self.n_on = 4
        self.o_n = nl.ndarray((P, self.n_on, dh), dtype=nl.bfloat16, buffer=nl.sbuf)
        self.n_rc = 8
        self.rc = nl.ndarray((P, self.n_rc), dtype=nl.float32, buffer=nl.sbuf)
        # DMA 전치의 목적지 시작 주소는 32 B 정렬이어야 한다. 샘플 경계가 블록 안 16의 배수가 아닌 곳에 오면 그
        # unit은 여기(열 0)에 전치한 뒤 VectorE로 제자리에 옮긴다.
        self.n_ot = 2
        self.o_tmp = nl.ndarray((P, self.n_ot, QU), dtype=nl.bfloat16, buffer=nl.sbuf)
        self.i_ot = 0
        self.i_step = 0
        self.i_on = 0
        self.i_rc = 0

    def rows(self, kt):
        return self.kr_last if kt == self.nkt - 1 else P

    def pairs(self, t, t0, tb, L, hpt, b_first, o_buf):
        """출력 타일 t의 unit을 둘씩 묶는다. o_buf: 이 블록의 정규화된 o를 쓸 SBUF [P, >=F/128, >=tb]."""
        units = []
        for j in range(hpt):
            h = t * hpt + j
            for off, n, b in _segments(t0, tb, L):
                for c in range(0, n, QU):
                    units.append({"t": t, "j": j, "h": h, "bl": b - b_first, "c0": off + c, "w": min(QU, n - c),
                                  "o": o_buf})
        return [units[i:i + 2] for i in range(0, len(units), 2)]

    def steps(self, pair):
        """pair의 단계 목록 [(mm1_exp, mm2)]. 마지막 mm2 뒤에 epilogue(pair)를 따로 부른다."""
        out = []
        for kt0, nk in self.groups:
            st = {}

            def mm1(kt0=kt0, nk=nk, st=st):
                ps = self.i_step % 2
                self.i_step += 1
                st["ps"] = ps
                for s, u in enumerate(pair):
                    h, bl, c0, w = u["h"], u["bl"], u["c0"], u["w"]
                    for i in range(nk):
                        kt = kt0 + i
                        kr = self.rows(kt)
                        nisa.nc_matmul(dst=self.s_ps[0:kr, s, i * QU:i * QU + w],
                                       stationary=self.k_sb[0:P, bl * self.H + h, kt * P:kt * P + kr],
                                       moving=self.q_sb[0:P, u["t"], c0:c0 + w], accumulate=False)
                nfull = sum(1 for i in range(nk) if self.rows(kt0 + i) == P)
                ws = [u["w"] for u in pair]
                exp_kw = dict(op=nl.exp, scale=self.scale)
                if nfull > 0:
                    if all(w == QU for w in ws):
                        # pair 두 unit(두 bank)을 exp 한 명령으로: 명령당 고정 비용(약 0.2 us)을 나눈다
                        nisa.activation(dst=self.p_sb[0:P, 2 * ps:2 * ps + len(pair), 0:nfull * QU],
                                        data=self.s_ps[0:P, 0:len(pair), 0:nfull * QU], bias=self.bias[0:P, 0:1],
                                        **exp_kw)
                    else:
                        for s, w in enumerate(ws):
                            for i in range(nfull):
                                nisa.activation(dst=self.p_sb[0:P, 2 * ps + s, i * QU:i * QU + w],
                                                data=self.s_ps[0:P, s, i * QU:i * QU + w], bias=self.bias[0:P, 0:1],
                                                **exp_kw)
                if nfull < nk:
                    kr = self.rows(kt0 + nk - 1)
                    for s, w in enumerate(ws):
                        nisa.activation(dst=self.p_sb[0:kr, 2 * ps + s, nfull * QU:nfull * QU + w],
                                        data=self.s_ps[0:kr, s, nfull * QU:nfull * QU + w], bias=self.bias[0:kr, 0:1],
                                        **exp_kw)

            def mm2(kt0=kt0, nk=nk, st=st):
                ps = st["ps"]
                dh = self.dh
                for s, u in enumerate(pair):
                    h, bl, w = u["h"], u["bl"], u["w"]
                    for i in range(nk):
                        kt = kt0 + i
                        kr = self.rows(kt)
                        nisa.nc_matmul(dst=self.oa[s][0:w, 0:dh + 1],
                                       stationary=self.p_sb[0:kr, 2 * ps + s, i * QU:i * QU + w],
                                       moving=self.v_sb[0:kr, bl * self.nkt + kt, h, 0:dh + 1], accumulate=(kt > 0))
            out.append((mm1, mm2))
        return out

    def epilogue(self, pair):
        """분모로 나눠 bf16 [query, dh] 타일로 만든 뒤 DMA로 전치해 o_sb에 쓴다."""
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
            if self.epi == "scalar" or (self.epi == "split" and s == 0):
                nisa.activation(dst=self.o_n[0:w, on, 0:dh], op=nl.copy, data=oa[0:w, 0:dh],
                                scale=self.rc[0:w, rc:rc + 1])
            else:
                nisa.tensor_scalar(dst=self.o_n[0:w, on, 0:dh], data=oa[0:w, 0:dh], op0=nl.multiply,
                                   operand0=self.rc[0:w, rc:rc + 1], engine=nisa.engine.vector)
            # dst[d, q] = o_n[q, d]. 버퍼의 타일 간격은 16 원소 배수다(커널이 맞춘다).
            if u["c0"] % 16 == 0:
                base = (u["j"] * dh) * ocols + u["t"] * o_buf.shape[2] + u["c0"]
                nisa.dma_transpose(dst=o_buf.ap(pattern=[[ocols, dh], [1, w]], offset=base),
                                   src=self.o_n[0:w, on, 0:dh])
            else:
                ot = self.i_ot % self.n_ot
                self.i_ot += 1
                tcols = self.o_tmp.shape[1] * self.o_tmp.shape[2]
                nisa.dma_transpose(dst=self.o_tmp.ap(pattern=[[tcols, dh], [1, w]], offset=u["j"] * dh * tcols + ot * QU),
                                   src=self.o_n[0:w, on, 0:dh])
                r0 = u["j"] * dh
                nisa.tensor_copy(dst=o_buf[r0:r0 + dh, u["t"], u["c0"]:u["c0"] + w], src=self.o_tmp[r0:r0 + dh, ot, 0:w],
                                 engine=nisa.engine.vector)


# ---------------------------------------------------------------------------
# cross_half_fm
# ---------------------------------------------------------------------------

@nki.jit
def cross_half_fm(x_T, scale1p, shift, gate, wq_t, q_norm_w, wo_t, k_T, v, score_bias, head_dim=128, eps=1e-6,
                  norm_eps=1e-6, softmax_scale=None, tok_block=512, first_block=None, w_ring=4, keep_d=None,
                  n_hn=None, x_dma_split="auto", out_dtype=None, no_reorder=True, epi_engine="vector", io_dma="auto",
                  w_dma=None, x_dma="auto", x0_dma="auto", kv_dma="sync", out_dma="auto", x32_load="auto", x32_load_frac=0.25,
                  x32_a_shift="auto",
                  v_dma=("sync", "act"), vec_dma="sync", ln0_affine="scalar", v_stage=True,
                  rms_rstd="lnexp", ln_rstd="lnexp", ln_sum_pe=False, ln1_pe=True, defer_last_o=True,
                  rms_lag=2, apply_lag=7, epi_lag=1, evac_lag=1, xr_ahead="auto", ln_a_frac=0.9, ln_b_frac=0.8,
                  io_slots="auto", xr_early="auto", xr_first="auto", pin_plan=True):
    """크로스 어텐션 절반. 반환: 갱신된 residual [D, T](x_T와 같은 dtype, out_dtype으로 바꿀 수 있다, 검증용).

    인자 배치는 모듈 설명 참고. x_T는 bf16 또는 fp32(잔차를 fp32로 둘 때). q_norm_w는 [head_dim] (fp32 권장).
    softmax_scale: 기본 1/sqrt(head_dim). score_bias: cross_score_bias(C) ([1] fp32, -C').
        빠른 경로 조건은 attention_fm과 같다: 모든 query의 최대 점수 m_q가 C' - 60 이상(C' - 87 아래면 NaN).
    tok_block: 코어 안 토큰 블록(<= 512, PSUM bank 하나). 가중치를 블록마다 다시 읽으므로 512보다 작으면 가중치
        DMA가 병목이 된다(256 블록이 섞이면 T=4096에서 0.648 -> 0.70 ms).
    first_block: None이면 모든 블록이 tok_block. 정수나 튜플이면 앞 블록들의 크기(_cross_blocks).
    keep_d, n_hn: None이면 cross_half_plan이 SBUF에 맞게 고른다.
    epi_engine: 어텐션 정규화(O_aug * 1/분모)를 할 엔진("scalar", "vector", "split" = pair의 첫 unit은 ScalarE,
        둘째는 VectorE).
    rms_rstd, ln_rstd: rstd 계산 경로(_rstd: "gpsimd", "gpsimd_s", "lnexp"). T=4096에서 lnexp 0.760, gpsimd_s
        0.767, gpsimd 0.801 ms였다(다른 설정이 같은 이전 판에서).
    ln_sum_pe: LN의 x 합을 1 행렬 행렬곱으로(VectorE 대신 Tensor Engine).
    io_dma, w_dma, x_dma, kv_dma, vec_dma: DMA 발행 경로("sync" = Sync 엔진 하드웨어 DGE, "act" = ScalarE 큐의
        하드웨어 DGE, None = GpSimd software DGE). io = residual 재적재와 출력 저장, w = 가중치, x = LN 입력,
        kv = 프롬프트 K, vec = 변조 벡터 등. v_dma, x0_dma: V 적재, 첫 블록 x 적재 DMA들이 돌아가며 쓸 경로들(튜플).
        LN x 적재는 가중치와 같은 software DGE 큐에 두되 한 주기 앞의 O 구간에 조각내어 펼친다(모듈 설명).
        "act"로 옮기면 그 DMA가 x 버퍼를 기다리는 동안 ScalarE 큐가 막혀 더 느렸고, 첫 x를 세 큐에 나누면 오히려
        느렸다(칩에서 0.643 -> 0.653 ms). x_dma, x0_dma의 "auto"는 bf16 잔차면 None(위 설명), fp32 잔차면
        X32_X_DMA, X32_X0_DMA다. out_dma: 출력 저장의 경로. "auto"는 bf16 잔차면 io_dma와 같고(residual 재적재와
        한 큐), fp32 잔차면 X32_OUT_DMA("same"이면 io_dma와 같다)다.
    ln0_affine: 첫 블록 LN의 변조를 할 엔진("scalar" 또는 "alt" = 타일마다 ScalarE/VectorE 번갈아).
    v_stage: V를 빈 버퍼에 촘촘히 싣고 칩 안에서 [V | 1] 칸으로 옮긴다(프롤로그의 첫 x 적재가 빨라진다).
    ln1_pe: 주기 -1(Q(0)만 하는 구간)의 LN(1) 통계를 행렬곱으로(비어 있는 점수 bank에서).
    defer_last_o: 마지막 블록 어텐션을 앞 블록 O 타일과 섞는다(D >= F일 때. 두 번째 o로 hn 버퍼를 쓴다).
    rms_lag, apply_lag, epi_lag, evac_lag, xr_ahead: 프로그램 순서에서 RMS 평균 제곱(TE)과 rstd / q 쓰기(VectorE) /
        어텐션 정규화 / O 비우기를 Q 타일 끝에서 몇 TE 슬롯 늦게 넣을지, residual 재적재를 몇 출력 타일 앞서 낼지.
        q 쓰기는 rstd(ScalarE ln, exp 또는 GpSimd rsqrt)를 기다리므로 충분히 늦게 둔다. 일찍 두면 VectorE 큐가
        거기서 막혀 그 뒤의 어텐션 정규화가 밀리고, O_aug bank가 늦게 비어 Tensor Engine이 MM2 앞에서 선다.
        늦게 둔 읽기는 그 PSUM bank를 다음 타일이 받기 전에 반드시 나간다(_Prog.force).
    ln_a_frac, ln_b_frac: 다음다음 블록 LN의 "a" 단계를 A 구간 앞쪽 몇 비율에, "b" 단계를 O 구간 앞쪽 몇
        비율에 펼칠지.
    x_dma_split, io_dma의 "auto"는 bf16 잔차면 4, "sync"이고 fp32 잔차면 X32_CROSS의 값이다.
    io_slots, xr_ahead, xr_early, xr_first: residual 재적재 칸 수, 재적재를 몇 출력 타일 앞서 낼지, O 블록 첫 재적재들을
        그 주기의 A 구간에 미리 낼지, 재적재를 비우기·저장보다 먼저 낼지. "auto"는 bf16 잔차면 3, 2, False, False(예전
        그대로)이고 fp32 잔차면 X32_CROSS의 값이다(SBUF가
        모자라면 3, 2). fp32 경로는 재적재를 같은 슬롯의 비우기·저장보다 먼저 낸다: 재적재와 저장은 같은 Sync 엔진
        명령 줄에서 나가므로, 비우기를 기다리는 저장 뒤에 재적재가 서면 다음 타일의 비우기가 늦는다(칩 프로파일).
    x32_load, x32_load_frac, x32_a_shift: fp32 잔차(평균 뺀 값을 x 버퍼에 제자리로 쓴다)에서 LN x를 언제 싣는지.
        "norms"는 앞 LN의 정규화 사이(O 구간), "a"는 그 LN을 하는 주기의 A 구간 앞쪽 x32_load_frac 비율에 펼친다
        (O 구간은 가중치·재적재·저장 DMA가 몰린다). "a"면 "a" 단계를 A 구간의 x32_a_shift 비율 뒤부터 펼친다.
    pin_plan: 계획 고정(cross_half_plan의 pin_out_bytes). True면 out_dtype을 줘도 keep_d, hn 벌 수, 재적재 칸 수는
        출력이 잔차 dtype일 때(실제 구성)의 SBUF로 정한다. 검증 변형이 실제 구성과 다른 커널을 시험하지 않게 한다.
        그 계획에 검증용 출력 스테이징이 들어가지 않으면 assert로 멈춘다. False면 실제 출력 dtype으로 고른다.
    LNC=1/2 모두 된다(코어마다 토큰을 연속 구간으로 나눈다).
    """
    D, T = x_T.shape
    B = scale1p.shape[0]
    Dt = D // P
    Ft = wq_t.shape[0]
    F = Ft * P
    dh = head_dim
    assert D % P == 0, "D must be a multiple of 128"
    assert tuple(wq_t.shape) == (Ft, P, Dt, P), "wq_t must be cross_tile_weight(q_proj.weight) [F/128, 128, D/128, 128]"
    assert tuple(wo_t.shape) == (Dt, P, Ft, P), "wo_t must be cross_tile_weight(output_proj.weight) [D/128, 128, F/128, 128]"
    assert tuple(scale1p.shape) == (B, D) and tuple(shift.shape) == (B, D) and tuple(gate.shape) == (B, D)
    assert T % B == 0, "T must be a multiple of the batch size"
    L = T // B
    assert 0 < dh <= P and P % dh == 0, "head_dim must divide 128"
    hpt = P // dh
    H = Ft * hpt
    BF_, N = k_T.shape
    assert BF_ == B * F, "k_T must be [B*F, N]"
    assert tuple(v.shape) == (N, B * F), "v must be [N, B*F] (token-major)"
    assert N >= 1
    assert tok_block <= F_MOV
    if isinstance(first_block, (tuple, list)):
        first_block = tuple(int(x) for x in first_block)
        assert all(0 < x <= F_MOV for x in first_block)
    else:
        assert first_block is None or 0 < first_block <= F_MOV
    assert epi_engine in ("vector", "scalar", "split")
    scale = 1.0 / math.sqrt(dh) if softmax_scale is None else float(softmax_scale)
    x32_in = x_T.dtype == nl.float32
    # "auto": bf16 잔차면 예전 값 그대로(x_dma_split 4, io_dma "sync"), fp32 잔차면 X32_CROSS의 값
    if x_dma_split == "auto":
        x_dma_split = X32_CROSS["x_dma_split"] if x32_in else 4
    if io_dma == "auto":
        io_dma = X32_CROSS["io_dma"] if x32_in else "sync"
    if x32_load == "auto":
        x32_load = X32_CROSS["x32_load"]
    if x32_a_shift == "auto":
        x32_a_shift = X32_CROSS["x32_a_shift"]
    if xr_first == "auto":
        xr_first = X32_CROSS["xr_first"] if x32_in else False
    io_fast = bool(xr_first)              # 재적재를 같은 슬롯의 비우기·저장보다 먼저
    if io_slots == "auto":
        io_slots = X32_CROSS["io_slots"] if x32_in else 3
    if xr_ahead == "auto":
        xr_ahead = X32_CROSS["xr_ahead"] if x32_in else 2
    if xr_early == "auto":
        xr_early = X32_CROSS["xr_early"] if x32_in else False
    if x_dma == "auto":
        x_dma = X32_X_DMA if x_T.dtype == nl.float32 else None
    if x0_dma == "auto":
        x0_dma = X32_X0_DMA if x_T.dtype == nl.float32 else None
    # 경로 목록 인자는 문자열이나 None 하나도 받는다
    v_dma = (v_dma,) if (v_dma is None or isinstance(v_dma, str)) else tuple(v_dma)
    x0_dma = (x0_dma,) if (x0_dma is None or isinstance(x0_dma, str)) else tuple(x0_dma)
    nkt = _cdiv(N, P)
    kr_last = N - (nkt - 1) * P
    qu, s_kt = _score_shape(N)
    bf16, fp32 = nl.bfloat16, nl.float32       # bf16: hn, q, o, 통계 조각. 잔차 x_T는 bf16 또는 fp32
    xdt = x_T.dtype
    assert xdt in (bf16, fp32), "x_T must be bf16 or fp32"
    x32 = xdt == fp32
    o_dt = x_T.dtype if out_dtype is None else out_dtype
    out = nl.ndarray((D, T), dtype=o_dt, buffer=nl.shared_hbm)

    bank = nl.tile_size.psum_fmax * 4
    assert nl.tile_size.psum_num_banks >= 8 and nl.tile_size.psum_fmax >= F_MOV

    blocks = _cross_blocks(T, tok_block, first_block)
    nb = len(blocks)
    if nb == 0:
        return out
    t_lo, t_hi = blocks[0][0], blocks[-1][0] + blocks[-1][1]
    b_first = t_lo // L
    nbc = (t_hi - 1) // L - b_first + 1
    tbm = max(n for _, n in blocks)
    tbm = _cdiv(tbm, 16) * 16       # 버퍼의 토큰 간격: DMA 전치 목적지(o 버퍼, 두 번째 o로 쓰는 hn)가 32 B 정렬이 되게

    ob = (4 if o_dt == fp32 else 2) if x32 else (4 if out_dtype is not None else 2)
    xb = 4 if x32 else 2
    # 계획 고정: keep_d, hn 벌 수, 재적재 칸 수는 출력이 잔차 dtype일 때(실제 구성)의 SBUF로 정한다(pin_plan).
    pb = xb if pin_plan else ob
    keep_d_arg, n_hn_arg = keep_d, n_hn
    budget = sbuf_budget()
    keep_d, n_hn, need_p = cross_half_plan(D, F, dh, N, nbc, tbm, keep_d_arg, n_hn_arg, w_ring,
                                           budget, pb, xb, io_slots)
    if need_p > budget and io_slots > 3:
        # fp32의 추가 재적재 칸이 들어가지 않으면 예전 배치(3칸, 2타일 앞)로 돌아간다
        io_slots, xr_ahead, io_fast = 3, min(xr_ahead, 2), False
        keep_d, n_hn, need_p = cross_half_plan(D, F, dh, N, nbc, tbm, keep_d_arg, n_hn_arg, w_ring,
                                               budget, pb, xb, io_slots)
    need = cross_half_sbuf_bytes(D, F, dh, N, nbc, tbm, keep_d, n_hn, w_ring, ob, xb, io_slots)
    n_res = io_slots
    if pb != ob:
        # 계획을 고정한 검증 변형(예: bf16 잔차에 fp32 출력): 계산 경로의 계획(keep_d, hn, 재적재 칸)은 그대로 두고
        # 출력 스테이징 칸만 줄여 맞춘다(Anima 크기에서 3칸이면 추정 213,264 B로 넘친다). 출력 칸은 따로 돌려 쓴다.
        while need > budget and n_res > 1:
            n_res -= 1
            need = cross_half_sbuf_bytes(D, F, dh, N, nbc, tbm, keep_d, n_hn, w_ring, ob, xb, io_slots, n_res)
    assert 1 <= xr_ahead < io_slots, "xr_ahead must be in [1, io_slots)"
    assert need <= budget, (
        f"SBUF per partition: need ~{need} B > {budget} B; lower tok_block or the context length"
        + ("" if pb == ob else " (the out_dtype validation variant keeps the production plan: pin_plan)"))

    # ---- PSUM (주소 고정, 모듈 설명의 계획)
    proj_ps = [nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.psum, address=(0, b * bank)) for b in range(3)]
    misc_ps = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.psum, address=(0, 3 * bank))
    s_ps = nl.ndarray((P, 2, F_MOV), dtype=fp32, buffer=nl.psum, address=(0, 4 * bank))   # unit마다 bank 하나
    oa_ps = [nl.ndarray((P, dh + 1), dtype=fp32, buffer=nl.psum, address=(0, b * bank)) for b in (6, 7)]

    # ---- 상수, 변조 벡터
    ones = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    ones32 = nl.ndarray((P, P), dtype=fp32, buffer=nl.sbuf)
    nisa.memset(dst=ones32, value=1.0)
    # head별 평균 제곱: 블록 대각 1/dh 행렬(dh는 2의 거듭제곱이라 bf16에서 정확하다). head 하나(dh 행)의 평균이
    # 그 head의 partition 전부에 브로드캐스트된다.
    blk = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
    if hpt > 1:
        nisa.memset(dst=blk, value=0.0)
    for j in range(hpt):
        nisa.memset(dst=blk[j * dh:(j + 1) * dh, j * dh:(j + 1) * dh], value=1.0 / dh)
    s1p_sb = nl.ndarray((P, B, Dt), dtype=fp32, buffer=nl.sbuf)
    shift_sb = nl.ndarray((P, B, Dt), dtype=fp32, buffer=nl.sbuf)
    gate_sb = nl.ndarray((P, B, Dt), dtype=fp32, buffer=nl.sbuf)
    wcol = nl.ndarray((P, 1), dtype=fp32, buffer=nl.sbuf)
    bias_sb = nl.ndarray((P, 1), dtype=fp32, buffer=nl.sbuf)

    # ---- 큰 버퍼
    hn_bufs = [nl.ndarray((P, Dt, tbm), dtype=bf16, buffer=nl.sbuf) for _ in range(n_hn)]
    q_sb = nl.ndarray((P, Ft, tbm), dtype=bf16, buffer=nl.sbuf)
    o_sb = nl.ndarray((P, Ft, tbm), dtype=bf16, buffer=nl.sbuf)
    k_sb = nl.ndarray((P, nbc * H, N), dtype=k_T.dtype, buffer=nl.sbuf)
    vrow = _cdiv(dh + 1, 16) * 16
    v_sb = nl.ndarray((P, nbc * nkt, H, vrow), dtype=v.dtype, buffer=nl.sbuf)
    ring = nl.ndarray((P, w_ring, W_CHUNK_TILES, P), dtype=wq_t.dtype, buffer=nl.sbuf)
    sq_q = nl.ndarray((P, 2, tbm), dtype=bf16, buffer=nl.sbuf)
    rq = nl.ndarray((P, 2, tbm), dtype=fp32, buffer=nl.sbuf)
    rq_tmp = nl.ndarray((P, 2, tbm), dtype=fp32, buffer=nl.sbuf)
    n_io = io_slots
    xr = nl.ndarray((P, n_io, tbm), dtype=xdt, buffer=nl.sbuf)
    if x32 and o_dt == fp32:
        # fp32 잔차, fp32 출력: 결과를 residual 칸에 제자리로 쓴다(SBUF 6 KiB 절약. 그 칸의 다음 재적재는 저장 DMA
        # 뒤에 프로그램 순서로 온다: 재적재는 xr_ahead 타일 앞, 비우기·저장은 evac_lag 슬롯 뒤라서 저장이 먼저다).
        res = xr
    else:
        res = nl.ndarray((P, n_res, tbm), dtype=o_dt, buffer=nl.sbuf)
    io_kw = _dma_kw(io_dma)
    if out_dma == "auto":
        out_dma = X32_OUT_DMA if x32 else "same"
    st_kw = io_kw if out_dma == "same" else _dma_kw(out_dma)
    kv_kw = _dma_kw(kv_dma)
    vec_kw = _dma_kw(vec_dma)

    ln = _LN(x_T, L, eps, s1p_sb, shift_sb, tbm, keep_d, x_dma_split, ones, ones32,
             lambda n: misc_ps[0:P, 0:n], ln_rstd, x_dma, ln_sum_pe)
    att = _Attn(k_sb, v_sb, q_sb, o_sb, bias_sb, s_ps, oa_ps, H, nkt, kr_last, dh, scale, s_kt, epi_engine)

    # 마지막 블록의 어텐션은 앞 블록 O 타일과 섞는다(그래야 exp가 행렬곱 뒤에 숨는다). 그러려면 o가 두 벌 있어야
    # 하는데, 마지막 주기에는 hn(LN 출력)이 더는 쓰이지 않으므로 그 버퍼를 두 번째 o로 쓴다.
    defer = defer_last_o and nb >= 2 and Dt >= Ft
    o_bufs = {i: o_sb for i in range(nb)}
    if defer:
        o_bufs[nb - 1] = hn_bufs[(nb - 1) % n_hn]

    # ---- TE 순서의 가중치 목록: Q(0), 그다음 주기 i마다 Q(i+1), O(i). (defer여도 같은 순서다: 주기 nb-2의 O가
    # 주기 nb-1의 A 구간으로 옮겨 갈 뿐 Q(nb-1) 다음, O(nb-1) 앞이다.)
    order = [("q", 0)]
    for i in range(nb):
        if i + 1 < nb:
            order.append(("q", i + 1))
        order.append(("o", i))
    items = []
    for kind, _ in order:
        if kind == "q":
            items += [(wq_t, t, Dt) for t in range(Ft)]
        else:
            items += [(wo_t, j, Ft) for j in range(Dt)]

    # ---- 프롤로그: 첫 x(여러 큐에 나눠 가장 먼저), 가중치 미리 싣기, K/V, 변조 벡터.
    # 첫 LN이 끝나야 Tensor Engine이 일을 시작하므로 첫 x가 프롤로그의 임계 경로다. 각 큐의 맨 앞에 둔다.
    ln0 = ln.steps(hn_bufs[0], *blocks[0], "pe", load_dma=x0_dma, affine=ln0_affine)
    ln0[0][1]()
    stream = _Stream(items, ring, w_dma)
    if hpt > 1:
        nisa.memset(dst=k_sb, value=0.0)
    n_vdma = 0
    # V 적재: [V | 1] 배치는 목적지가 dh 원소(256 B)씩 끊겨 DMA가 느리고(하나에 15-20 us) 첫 x 적재와 DMA 엔진을
    # 다툰다. 프롤로그에 비어 있는 o_sb(샘플 둘이면 q_sb도)에 V를 촘촘히(key 하나 = F 원소 연속) 싣고 VectorE 복사
    # 한 번으로 [V | 1] 칸에 옮긴다. 자리가 모자라면 바로 싣는다.
    stage = [o_sb, q_sb]
    v_stage = v_stage and nbc <= len(stage) and nkt * H * dh <= Ft * tbm
    for bl in range(nbc):
        b = b_first + bl
        if hpt == 1:
            # head h의 K [dh, N]이 k_sb[:, bl*H + h, :]: 샘플 하나를 DMA 한 번으로
            nisa.dma_copy(dst=k_sb[0:P, bl * H:(bl + 1) * H, 0:N],
                          src=k_T.ap(pattern=[[N, P], [P * N, H], [1, N]], offset=b * F * N), **kv_kw)
        else:
            for h in range(H):
                j = h % hpt
                nisa.dma_copy(dst=k_sb[j * dh:(j + 1) * dh, bl * H + h, 0:N],
                              src=k_T[b * F + h * dh:b * F + (h + 1) * dh, 0:N], **kv_kw)
        for kt in range(nkt):
            kr = kr_last if kt == nkt - 1 else P
            nisa.memset(dst=v_sb[0:P, bl * nkt + kt, 0:H, dh:dh + 1], value=1.0)
            if v_stage:
                st = stage[bl]
                pcols = st.shape[1] * st.shape[2]
                nisa.dma_copy(dst=st.ap(pattern=[[pcols, kr], [1, H * dh]], offset=kt * H * dh),
                              src=v.ap(pattern=[[B * F, kr], [1, H * dh]], offset=kt * P * B * F + b * F),
                              **_dma_kw(v_dma[n_vdma % len(v_dma)]))
                nisa.tensor_copy(dst=v_sb[0:kr, bl * nkt + kt, 0:H, 0:dh],
                                 src=st.ap(pattern=[[pcols, kr], [dh, H], [1, dh]], offset=kt * H * dh),
                                 engine=nisa.engine.vector)
            else:
                nisa.dma_copy(dst=v_sb[0:kr, bl * nkt + kt, 0:H, 0:dh],
                              src=v.ap(pattern=[[B * F, kr], [dh, H], [1, dh]], offset=kt * P * B * F + b * F),
                              **_dma_kw(v_dma[n_vdma % len(v_dma)]))
            n_vdma += 1
    # 변조 벡터는 4 B 원소를 흩어 읽는 DMA라 서술자가 많고 느리다(하나에 수 us). 첫 LN의 정규화 때 처음 쓰이므로
    # 가중치와 다른 큐(Sync)의 x, K, V 뒤에 둔다.
    for b in range(B):
        for vec, dst in ((scale1p, s1p_sb), (shift, shift_sb), (gate, gate_sb)):
            nisa.dma_copy(dst=dst[0:P, b, 0:Dt], src=vec.ap(pattern=[[1, P], [P, Dt]], offset=b * D), **vec_kw)
    for j in range(hpt):
        nisa.dma_copy(dst=wcol[j * dh:(j + 1) * dh, 0:1], src=q_norm_w.ap(pattern=[[1, dh], [1, 1]], offset=0),
                      **vec_kw)
    nisa.dma_copy(dst=bias_sb[0:P, 0:1], src=score_bias.ap(pattern=[[0, P], [1, 1]], offset=0), **vec_kw)

    prog = _Prog()
    ctr = {"proj": 0, "q": 0, "io": 0, "res": 0}

    def proj_acc():
        """다음 projection bank. 그 bank를 읽는 미뤄 둔 일(앞 타일의 q 쓰기, O 비우기)을 먼저 낸다(프로그램 순서가
        곧 의미라서, 읽기가 다음 행렬곱보다 뒤에 오면 덮어쓴 값을 읽는다)."""
        b = ctr["proj"] % len(proj_ps)
        ctr["proj"] += 1
        prog.force(("proj", b))
        return proj_ps[b], ("proj", b)

    def chunks(fns, n):
        n = max(1, n)
        return [fns[(i * len(fns)) // n:((i + 1) * len(fns)) // n] for i in range(n)]

    # ---- 채움 타일: A 구간에서 어텐션 단계 사이에 넣는 projection 타일. (행렬곱 함수 목록, 타일 끝에서 부를 일)
    def q_fill(bi, t):
        """Q(bi) 출력 타일 t. 끝: RMS 마무리(제곱은 바로, 평균 제곱 행렬곱과 rstd는 rms_lag 슬롯 뒤, q 쓰기는
        apply_lag 슬롯 뒤. q 쓰기는 이 bank를 다음 사용자가 받기 전에 반드시 나간다)."""
        _, tb = blocks[bi]
        hn = hn_bufs[bi % n_hn]
        acc, key = proj_acc()
        mms = stream.item(hn, tb, acc)
        r = ctr["q"] % 2
        ctr["q"] += 1

        def square():
            nisa.activation(dst=sq_q[0:P, r, 0:tb], op=nl.square, data=acc[0:P, 0:tb])

        def rms_mm():
            nisa.nc_matmul(dst=misc_ps[0:P, 0:tb], stationary=blk[0:P, 0:P], moving=sq_q[0:P, r, 0:tb],
                           accumulate=False)
            _rstd(rq[0:P, r, 0:tb], misc_ps[0:P, 0:tb], 1.0, norm_eps, rms_rstd, rq_tmp[0:P, r, 0:tb])

        def apply():
            nisa.scalar_tensor_tensor(dst=q_sb[0:P, t, 0:tb], data=acc[0:P, 0:tb], op0=nl.multiply,
                                      operand0=wcol[0:P, 0:1], op1=nl.multiply, operand1=rq[0:P, r, 0:tb])

        def end():
            prog.now(square)
            prog.later(rms_mm, rms_lag)
            prog.later(apply, max(apply_lag, rms_lag + 1), key)
        return mms, end

    def xr_load(bi, j, xslot):
        t0, tb = blocks[bi]
        nisa.dma_copy(dst=xr[0:P, xslot, 0:tb], src=x_T[j * P:(j + 1) * P, t0:t0 + tb], **io_kw)

    def o_fills(bi, early=None):
        """O(bi)의 출력 타일 Dt개. residual 재적재는 xr_ahead 타일 앞서 내고, 비우기(gate 곱 + residual 더하기,
        저장)는 evac_lag 슬롯 뒤에 낸다(이 bank를 다음 사용자가 받기 전에 반드시 나간다).
        early: 목록을 주면 첫 xr_ahead개 재적재를 첫 타일 시작에서 내지 않고 그 목록에 넣는다(호출자가 앞서 펼친다)."""
        t0, tb = blocks[bi]
        slots = []
        rslots = []
        for j in range(Dt):
            slots.append(ctr["io"] % n_io)
            ctr["io"] += 1
            if n_res == n_io:
                rslots.append(slots[-1])          # 출력 스테이징 칸 = 재적재 칸 번호(실제 구성)
            else:
                rslots.append(ctr["res"] % n_res)
                ctr["res"] += 1
        out_ = []
        for j in range(Dt):
            xs = slots[j]

            def make(j=j, xs=xs, rs=rslots[j]):
                acc, key = proj_acc()
                mms = stream.item(o_bufs[bi], tb, acc)

                def evac():
                    for off, n, b in _segments(t0, tb, L):
                        nisa.scalar_tensor_tensor(dst=res[0:P, rs, off:off + n], data=acc[0:P, off:off + n],
                                                  op0=nl.multiply, operand0=gate_sb[0:P, b, j:j + 1], op1=nl.add,
                                                  operand1=xr[0:P, xs, off:off + n])
                    nisa.dma_copy(dst=out[j * P:(j + 1) * P, t0:t0 + tb], src=res[0:P, rs, 0:tb], **st_kw)

                def start():
                    if j == 0 and early is None:
                        for jj in range(min(xr_ahead, Dt)):
                            prog.now(lambda jj=jj: xr_load(bi, jj, slots[jj]))

                def end():
                    nxt = j + xr_ahead
                    if io_fast and nxt < Dt:
                        # 재적재를 이 타일의 비우기·저장보다 먼저(같은 Sync 명령 줄에서 저장 뒤에 서지 않게).
                        # 칸 slots[nxt]의 앞 사용자(타일 nxt - n_io <= j - 1)의 비우기·저장은 이미 나갔다.
                        prog.later(lambda jj=nxt: xr_load(bi, jj, slots[jj]), evac_lag)
                    prog.later(evac, evac_lag, key)
                    if not io_fast and nxt < Dt:
                        prog.later(lambda jj=nxt: xr_load(bi, jj, slots[jj]), evac_lag + 1)
                return mms, start, end
            out_.append(make)
        if early is not None:
            early += [lambda jj=jj: xr_load(bi, jj, slots[jj]) for jj in range(min(xr_ahead, Dt))]
        return out_

    # ---- 프롤로그 LN(0): Tensor Engine이 놀 때라 바로 낸다
    for _, fn in ln0[1:]:
        fn()

    # ---- 블록별 LN 단계(블록 0은 프롤로그). LN(b)는 주기 b-2에 한다.
    ln_lists = {}
    for b in range(1, nb):
        if b == 1 and ln1_pe:
            # 주기 -1에는 Tensor Engine이 Q(0)만 하므로 LN(1) 통계를 행렬곱으로 한다(VectorE 일이 줄어 주기 0이
            # 일찍 시작한다). 어텐션 전이라 비어 있는 점수 bank를 쓴다.
            ln_lists[b] = ln.steps(hn_bufs[b % n_hn], *blocks[b], "pe", ps=lambda n: s_ps[0:P, 0, 0:n])
        else:
            ln_lists[b] = ln.steps(hn_bufs[b % n_hn], *blocks[b], "fold")
    loaded = set()
    assert x32_load in ("norms", "a"), "x32_load must be 'norms' or 'a'"
    a_load = ln.inplace and x32_load == "a"

    def ln_load(b, slot=None, spread=None):
        """LN(b)의 x 적재를 슬롯 slot의 모든 일 뒤에(None이면 마지막 슬롯) 넣는다. spread=(lo, hi)면 DMA 조각을
        슬롯 [lo, hi)에 펼친다(가중치와 같은 큐라서 2 MiB를 한꺼번에 넣으면 가중치가 그 뒤에서 기다린다). 한 번만."""
        if b in ln_lists and b not in loaded:
            loaded.add(b)
            fn = ln_lists[b][0][1]
            if spread is not None:
                prog.spread(fn.parts, *spread)
            elif slot is None:
                prog.tail(fn)
            else:
                prog.slots[slot]["side"].append(fn)

    def after_norms(b_steps, b):
        """fp32 x(ln.inplace): x 버퍼가 곧 앞 LN의 평균 뺀 값이라 LN(b)의 x 조각은 앞 LN의 정규화가 그 조각의 타일을
        다 읽은 뒤에 실어야 한다. b_steps(앞 LN의 "b" 단계, 마지막 Dt개가 타일 순 정규화) 사이에 조각을 끼운 목록을
        돌려준다. 같이 펼치므로 프로그램 순서가 정규화 뒤로 보장되고, DMA는 정규화 구간에 고르게 나간다."""
        if b not in ln_lists or b in loaded:
            return b_steps
        loaded.add(b)
        parts = ln_lists[b][0][1].parts
        assert len(b_steps) >= Dt, "LN b-steps must end with the per-tile normalisations"
        ns = len(parts)
        n0 = len(b_steps) - Dt
        merged = list(b_steps[:n0])
        for k in range(Dt):
            merged.append(b_steps[n0 + k])
            for g in range(ns):
                if (Dt * (g + 1)) // ns - 1 == k:      # 조각 g = 타일 [Dt*g//ns, Dt*(g+1)//ns)
                    merged.append(parts[g])
        return merged

    # ---- 주기: -1(Q(0)만), i = 0..nb-1 (A(i)와 채움 타일, 그다음 O 구간)
    for i in range(-1, nb):
        qb = i + 1 if i + 1 < nb else None
        lnb = i + 2 if i + 2 < nb else None
        ln_steps = ln_lists.get(lnb, []) if lnb is not None else []
        a_steps = [fn for kind, fn in ln_steps[1:] if kind == "a"]
        b_steps = [fn for kind, fn in ln_steps[1:] if kind == "b"]
        if lnb is not None and not (a_load and i >= 0):
            ln_load(lnb)                         # x 적재는 주기 맨 앞에(앞서 내지 않았으면)
        # A 구간의 채움 타일: 보통은 Q(i+1). defer면 주기 nb-1의 채움은 O(nb-2)이고 주기 nb-2에는 O 구간이 없다.
        fills = []
        if qb is not None:
            fills = [lambda t=t: q_fill(qb, t) + (None,) for t in range(Ft)]
        elif defer and i == nb - 1:
            fills = [lambda mk=mk: (lambda r: (r[0], r[2], r[1]))(mk()) for mk in o_fills(nb - 2)]
        o_phase = i >= 0 and not (defer and i == nb - 2)
        a_lo = len(prog.slots)
        n_rounds = max(Ft if i >= 0 else 0, len(fills))
        for r in range(n_rounds):
            steps = []
            if i >= 0 and r < Ft:
                for pr in att.pairs(r, *blocks[i], L, hpt, b_first, o_bufs[i]):
                    ss = att.steps(pr)
                    for si, (m1, m2) in enumerate(ss):
                        steps.append((m1, m2, pr if si == len(ss) - 1 else None))
            fill = fills[r]() if r < len(fills) else None
            if fill is not None and fill[2] is not None:
                fill[2]()                         # 채움 타일 시작 전 일(residual 재적재)
            if not steps:
                for ch in chunks(fill[0], 4):
                    prog.te(ch)
            else:
                fch = chunks(fill[0], len(steps)) if fill is not None else [[] for _ in steps]
                for (m1, m2, last), ch in zip(steps, fch):
                    prog.te([m1])
                    if ch:
                        prog.te(ch)
                    prog.te([m2])
                    if last is not None:
                        prog.later(lambda pr=last: att.epilogue(pr), epi_lag)
            if fill is not None:
                fill[1]()                         # 채움 타일 끝 일(RMS 마무리 또는 O 비우기)
        a_hi = len(prog.slots)
        if i < 0:
            # 주기 -1에는 O 구간이 없다. "a" 단계는 앞 절반, "b" 단계는 뒤 절반에 둔다. hn이 한 벌이면
            # Q(0)이 같은 버퍼를 읽으므로 정규화는 Q(0)의 마지막 행렬곱 뒤로 미룬다.
            mid = a_lo + (a_hi - a_lo) // 2
            prog.spread(a_steps, a_lo, mid)
            if keep_d and lnb is not None:
                if ln.inplace:
                    if not a_load:
                        b_steps = after_norms(b_steps, lnb + 1)
                else:
                    # 평균 뺀 값을 남기면 x는 "a" 단계 뒤로 안 쓰인다: 다음 LN(주기 0의 것)의 x를 미리 싣는다.
                    ln_load(lnb + 1, mid - 1)
            if n_hn > 1:
                prog.spread(b_steps, mid, a_hi)
            else:
                for fn in b_steps:
                    prog.tail(fn)
            continue
        a_shift = 0
        if a_load and lnb is not None and lnb not in loaded:
            # fp32 제자리 모드 "a": 앞 LN의 정규화는 앞 주기에서 끝났다. x 조각을 A 구간 앞쪽에 펼치고 "a" 단계는 조금 뒤부터.
            loaded.add(lnb)
            n_a = a_hi - a_lo
            prog.spread(ln_lists[lnb][0][1].parts, a_lo, a_lo + max(1, int(n_a * x32_load_frac)))
            a_shift = min(n_a - 1, int(n_a * x32_a_shift))
        prog.spread(a_steps, a_lo + a_shift, a_lo + max(a_shift + 1, int((a_hi - a_lo) * ln_a_frac)))
        if not o_phase:
            # O 구간이 없는 주기(defer의 nb-2): 남은 LN 단계는 A 구간 뒤쪽에. (이 주기의 LN 블록은 없다: lnb = nb.)
            prog.spread(b_steps, a_lo + int((a_hi - a_lo) * ln_a_frac), a_hi)
            continue
        # O 구간
        # defer의 마지막 주기는 A 구간에 O(nb-2) 타일이 있어 그 칸들을 아직 쓴다: 미리 내지 않는다.
        early = [] if (xr_early and not (defer and i == nb - 1)) else None
        ofs = o_fills(i, early)
        if early:
            # O(i) 첫 재적재들을 A 구간 뒤쪽에(A 구간은 DMA가 한가하다). 앞 블록 마지막 타일들의 비우기·저장(그 칸의
            # 앞 사용자)은 A 구간 첫 슬롯들까지 이미 나갔다.
            prog.spread(early, a_lo + max(2, (a_hi - a_lo) // 2), a_hi)
        o_lo = len(prog.slots)
        for mk in ofs:
            mms, start, end = mk()
            start()
            for ch in chunks(mms, 2):
                prog.te(ch)
            end()
        o_hi = len(prog.slots)
        if keep_d and lnb is not None and lnb + 1 < nb:
            if ln.inplace:
                if not a_load:
                    b_steps = after_norms(b_steps, lnb + 1)
            else:
                # LN(lnb)의 x 읽기("a" 단계)는 A 구간에서 끝났다: 다음 주기 LN의 x를 O 구간 앞쪽에 조각내어 싣는다(그
                # 주기 첫 행렬곱이 x 적재를 기다리지 않게, 그리고 가중치 DMA가 x 2 MiB 뒤에서 기다리지 않게).
                ln_load(lnb + 1, spread=(o_lo, o_lo + max(1, (o_hi - o_lo) // 2)))
        prog.spread(b_steps, o_lo, o_lo + max(1, int((o_hi - o_lo) * ln_b_frac)))
    prog.flush()

    if no_reorder:
        with nl.no_reorder():
            prog.emit()
    else:
        prog.emit()
    return out
