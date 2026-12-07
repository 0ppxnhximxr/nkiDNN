"""DiT 블록 하나를 커널 하나로 실행한다(커널 연결).

    셀프 어텐션 절반:  attn_front_fm -> attention_fm -> attn_back_fm
    크로스 어텐션 절반: attn_front_fm(q만) -> attention_fm -> attn_back_fm
    FFN 절반:          ffn_half_fm

절반 커널들을 그대로 차례로 부른다. @nki.jit 커널 안에서 부른 @nki.jit 커널은 바깥 커널에
인라인되어 NEFF 하나가 된다. 중간 텐서(q, k, v, 어텐션 출력, 잔차)는 HBM에 남는다. 커널을
따로 부를 때 드는 전환 비용(배치 1에서 호출당 약 30 µs, 블록당 7번)이 없어진다.

커널 사이에는 물리 코어 장벽(nki.lnc.core_barrier)을 둔다. LNC 2에서는 두 물리 코어가 같은
프로그램을 나눠 실행하는데, 커널마다 일을 나누는 축이 다르다(앞단·뒷단은 토큰 블록, 어텐션은
head). 그래서 한 코어가 읽을 HBM 구간을 다른 코어가 쓰고, 한 커널 안에서는 이 코어 간 의존성이
자동으로 지켜지지 않는다. 장벽이 없으면 아직 쓰이지 않은 값을 읽는다(측정: 출력이 17% 틀어짐).

어텐션 상수(score_max)는 컴파일 시점 값이라 (셀프 상수, 크로스 상수) 조합마다 커널이 하나씩
컴파일된다. dit_block_fused_fm은 크로스 절반에 융합 커널(cross_half_fm)을 쓴다. 그 커널은 상수를
실행 중 입력으로 받으므로 블록 커널이 셀프 상수의 가짓수만큼만 컴파일된다.
"""

import nki
import nki.language as nl
import nki.lnc as lnc

from nkidnn.kernels.attention import attention_fm
from nkidnn.kernels.attention2 import attention2_fm
from nkidnn.kernels.attn_proj import attn_back_fm, attn_front_fm
from nkidnn.kernels.cross_half import cross_half_fm
from nkidnn.kernels.ffn import ffn_half_fm
from nkidnn.kernels.ffn_fp8 import ffn_half_fp8_fm
from nkidnn.kernels.gemm import gemm_fm


def _one(t):
    return t[0] if isinstance(t, (tuple, list)) else t


def _sync(*tensors):
    """두 물리 코어가 이 HBM 텐서들을 다 쓴 뒤에야 다음 읽기가 나가게 한다."""
    for t in tensors:
        lnc.core_barrier(t, (0, 1))


@nki.jit
def self_half_fm(x_T, s1p, shift, gate, wq_t, wk_t, wv_t, q_norm_w, k_norm_w, rope_T, wo_t,
                 heads, head_dim=128, score_max=None, eps=1e-6):
    """셀프 어텐션 절반. x_T [D, B*L] -> [D, B*L]. heads는 배치를 접은 head 수(B*H)다."""
    q, k, v = attn_front_fm(x_T, s1p, shift, wq_t, wk_t, wv_t, q_norm_w, k_norm_w, rope_T,
                            head_dim=head_dim, eps=eps)
    _sync(q, k, v)
    o = attention_fm(q, k, v, heads, score_max=score_max)
    _sync(o)
    return attn_back_fm(x_T, o, gate, wo_t)


@nki.jit
def cross_half_chain_fm(x_T, s1p, shift, gate, wq_t, q_norm_w, k_T, v, wo_t,
                        heads, head_dim=128, score_max=None, eps=1e-6):
    """크로스 어텐션 절반. k_T [B*F, N], v [N, B*F]는 프롬프트당 한 번 계산해 둔 것이다."""
    q = _one(attn_front_fm(x_T, s1p, shift, wq_t=wq_t, q_norm_w=q_norm_w, head_dim=head_dim, eps=eps))
    _sync(q)
    o = attention_fm(q, k_T, v, heads, score_max=score_max)
    _sync(o)
    return attn_back_fm(x_T, o, gate, wo_t)


@nki.jit
def dit_block_fm(x_T,
                 sa_s1p, sa_shift, sa_gate, sa_wq, sa_wk, sa_wv, sa_qn, sa_kn, rope_T, sa_wo,
                 ca_s1p, ca_shift, ca_gate, ca_wq, ca_qn, k_T, v, ca_wo,
                 ff_s1p, ff_shift, ff_gate, ff_w1, ff_w2,
                 heads, head_dim=128, self_score_max=None, cross_score_max=None, eps=1e-6):
    """블록 하나(셀프 어텐션, 크로스 어텐션, FFN). x_T [D, B*L] -> [D, B*L]."""
    q, k, v_s = attn_front_fm(x_T, sa_s1p, sa_shift, sa_wq, sa_wk, sa_wv, sa_qn, sa_kn, rope_T,
                              head_dim=head_dim, eps=eps)
    _sync(q, k, v_s)
    o = attention_fm(q, k, v_s, heads, score_max=self_score_max)
    _sync(o)
    x1 = attn_back_fm(x_T, o, sa_gate, sa_wo)
    _sync(x1)

    q2 = _one(attn_front_fm(x1, ca_s1p, ca_shift, wq_t=ca_wq, q_norm_w=ca_qn, head_dim=head_dim, eps=eps))
    _sync(q2)
    o2 = attention_fm(q2, k_T, v, heads, score_max=cross_score_max)
    _sync(o2)
    x2 = attn_back_fm(x1, o2, ca_gate, ca_wo)
    _sync(x2)

    return ffn_half_fm(x2, ff_s1p, ff_shift, ff_gate, ff_w1, ff_w2, eps=eps)


@nki.jit
def dit_block_fused_fm(x_T,
                       sa_s1p, sa_shift, sa_gate, sa_wq, sa_wk, sa_wv, sa_qn, sa_kn, rope_T, sa_wo,
                       ca_s1p, ca_shift, ca_gate, ca_wq, ca_qn, ca_wo, k_T, v, ca_bias,
                       ff_s1p, ff_shift, ff_gate, ff_w1, ff_w2,
                       heads, head_dim=128, self_score_max=None, eps=1e-6, attn="fm"):
    """블록 하나. 크로스 어텐션 절반은 융합 커널이다.

    ca_wq는 행 순서를 바꾸지 않은 타일링(cross_tile_weight), ca_bias는 cross_score_bias(C) [1] fp32다.
    attn: 셀프 어텐션 커널. "fm"(attention_fm) 또는 "a2"(attention2_fm, 출력은 같고 더 빠르다).
    """
    q, k, v_s = attn_front_fm(x_T, sa_s1p, sa_shift, sa_wq, sa_wk, sa_wv, sa_qn, sa_kn, rope_T,
                              head_dim=head_dim, eps=eps)
    _sync(q, k, v_s)
    o = (attention2_fm if attn == "a2" else attention_fm)(q, k, v_s, heads, score_max=self_score_max)
    _sync(o)
    x1 = attn_back_fm(x_T, o, sa_gate, sa_wo)
    _sync(x1)

    x2 = cross_half_fm(x1, ca_s1p, ca_shift, ca_gate, ca_wq, ca_qn, ca_wo, k_T, v, ca_bias,
                       head_dim=head_dim, eps=eps)
    _sync(x2)

    return ffn_half_fm(x2, ff_s1p, ff_shift, ff_gate, ff_w1, ff_w2, eps=eps)


@nki.jit
def dit_block_fused_fp8_fm(x_T,
                           sa_s1p, sa_shift, sa_gate, sa_wq, sa_wk, sa_wv, sa_qn, sa_kn, rope_T, sa_wo,
                           ca_s1p, ca_shift, ca_gate, ca_wq, ca_qn, ca_wo, k_T, v, ca_bias,
                           ff_w1q, ff_w2q, ff_vecs,
                           heads, head_dim=128, self_score_max=None, eps=1e-6, batch=1,
                           ff_a2_max=240.0, ff_n_prot1=0, ff_n_prot2=0, ff_prot_mode="both", ff_fmt="e4m3",
                           ff_center=False, attn="fm"):
    """블록 하나. dit_block_fused_fm과 같고 FFN 절반만 FP8 행렬곱 커널(ffn_half_fp8_fm)이다.

    ff_w1q, ff_w2q는 fp8_tile_weight 배치의 FP8 가중치(uint8 비트), ff_vecs는 ffn_fp8_pack_vectors의 묶음
    벡터 [128, NV] fp32다(변조와 배율이 접혀 있다). batch는 샘플 수.
    ff_center=True면 묶음 벡터에 평균 빼기용 벡터(o1_bias, a2_sub, o2_bias)가 들어 있고, 반환값이
    (잔차, 토큰 합)이다. 토큰 합은 다음 통과가 뺄 평균을 정하는 데 쓴다(ffn_half_fp8_fm의 sums).
    """
    q, k, v_s = attn_front_fm(x_T, sa_s1p, sa_shift, sa_wq, sa_wk, sa_wv, sa_qn, sa_kn, rope_T,
                              head_dim=head_dim, eps=eps)
    _sync(q, k, v_s)
    o = (attention2_fm if attn == "a2" else attention_fm)(q, k, v_s, heads, score_max=self_score_max)
    _sync(o)
    x1 = attn_back_fm(x_T, o, sa_gate, sa_wo)
    _sync(x1)

    x2 = cross_half_fm(x1, ca_s1p, ca_shift, ca_gate, ca_wq, ca_qn, ca_wo, k_T, v, ca_bias,
                       head_dim=head_dim, eps=eps)
    _sync(x2)

    return ffn_half_fp8_fm(x2, ff_w1q, ff_w2q, ff_vecs, batch=batch, a2_max=ff_a2_max, eps=eps, fmt=ff_fmt,
                           n_prot1=ff_n_prot1, n_prot2=ff_n_prot2, prot_mode=ff_prot_mode,
                           has_o1_bias=ff_center, has_a2_sub=ff_center, has_o2_bias=ff_center,
                           a2_min=(-ff_a2_max if ff_center else None), sums=ff_center)


@nki.jit
def embed_fp32_fm(x_T, w):
    """패치 임베딩(gemm_fm)의 출력을 fp32로 쓴다. 잔차 스트림을 fp32로 둘 때의 첫 값이다.

    PyTorch에서 부를 때 dtype을 인자로 넘기지 않으려고 감싼 것이다. x_T [d_in, T] bf16, w [d_in, d_out] bf16.
    """
    return gemm_fm(x_T, w, out_dtype=nl.float32)
