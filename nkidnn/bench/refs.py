"""NumPy 기준값(fp64)과 PyTorch BF16 모사. torch 없이 돈다(WSL 시뮬레이터 환경: nki, numpy, ml_dtypes).

판정의 분모(스펙 7절, 판정 5)는 "같은 연산을 PyTorch BF16으로 돌렸을 때의 오차"다. 시뮬레이터 모드는 그 값을 아래
규칙으로 NumPy에서 모사한다. 칩 모드(V-T2)는 드라이버마다 한 번 실제 torch BF16과 대조한다(|e_모사/e_torch - 1|
<= 0.05).

입력 규칙(드라이버가 지킨다)
- 가중치, 변조 벡터(scale, shift, gate), 정규화 가중치, bias, bf16 잔차는 처음부터 bf16로 나타낼 수 있는 값으로
  만든다. fp64 기준, 모사, 커널이 같은 값을 읽는다. 커널에 fp32로 넘기는 것도 값은 bf16 값이다.
- (1 + scale)은 기준 구현처럼 bf16 scale에서 만든다. 커널은 fp32 `1 + scale`(실행기와 같다)을, fp64 기준은 정확한
  값을, 모사는 bf16 연산 `r16(1 + scale)`을 쓴다.
- RoPE 표(cos, sin)만 fp32다(기준 구현이 fp32로 만든다).

모사 규칙(기준 구현 `nkidnn/models/cosmos_predict2.py`를 BF16으로 돌린 연산 순서)
1. 텐서를 만드는 연산 경계마다 출력을 bf16으로 반올림한다(`r16`): 선형층(bias가 있으면 bias까지 한 번), LayerNorm
   (affine 없음), 곱, 덧셈, 활성 함수, RoPE, SDPA.
2. 연산 안의 누산과 통계는 fp32다. 모사는 fp64로 계산하고 경계에서만 반올림한다(fp32 반올림 2^-24는 bf16 2^-9보다
   훨씬 작아 뺀다).
3. torch가 연산 하나로 하는 것은 그 연산의 규칙을 따른다.
   - 잔차 갱신 `x + gate*y`는 `torch.addcmul`(기준 구현 `gated_residual`)이라 반올림이 한 번이다: r16(x + gate*y16).
   - LayerNorm·변조: r16(r16(r16(LN(x)) * r16(1+scale)) + shift). 잔차가 fp32면(res=fp32) LN과 변조가 fp32이고
     `.to(bf16)`에서 한 번 반올림한다. 잔차 갱신도 fp32다(반올림은 fp32 저장 하나).
   - head별 RMSNorm(`F.rms_norm`, 가중치 있음): x*rstd*w를 fp32로 구해 한 번 r16(torch 2.14 CPU는 융합 커널
     `_fused_rms_norm`을 쓴다).
   - split-half RoPE: fp32 표로 계산하고 한 번 r16(기준 구현이 그렇게 한다).
   - SDPA(bf16): torch CPU flash 커널(`_scaled_dot_product_flash_attention_cpu`)의 순서. 점수 fp32(반올림 없음),
     key 512개 블록마다 누적 최대 m으로 exp(s - m)(fp32), 행 합은 fp32 exp로, P를 bf16로 반올림해 V와 곱하고 fp32로
     누산(최대가 바뀌면 앞의 값에 exp(m_old - m_new)), 행 합으로 나눈 뒤 출력을 r16.
   - GELU(erf)와 다른 활성 함수: fp32로 계산해 r16.
4. 커널마다의 연산 순서는 각 드라이버의 문서 문자열에 있다.

칩 대조(2026-12-08, 인스턴스 CPU torch 2.14.0, `python -m nkidnn.bench denom`). 처음 규칙(RMSNorm 두 번 반올림,
SDPA 전역 최대)은 front q·k에서 e_모사/e_torch 1.08, 어텐션에서 1.03이었다. 같은 bf16 텐서로 변형을 비교해 torch와
가장 가까운 규칙으로 고쳤다: RMSNorm 한 번 반올림(모사와 torch 출력의 상대 차 1.1e-5, 두 번이면 2.8e-3), SDPA 누적
최대 512 블록(e 비율 1.0004, 전역 최대 1.030, P를 반올림하지 않으면 0.870).
"""

import math

import ml_dtypes
import numpy as np

BF16 = ml_dtypes.bfloat16


# ----------------------------------------------------------------------------- 반올림과 오차

def bf(x):
    """bf16 배열(커널 입력용)."""
    return np.asarray(x, dtype=np.float32).astype(BF16)


def r16(x):
    """bf16 저장을 흉내 낸다: bf16로 반올림한 값을 fp64로."""
    return np.asarray(x, dtype=np.float32).astype(BF16).astype(np.float64)


def r32(x):
    return np.asarray(x, dtype=np.float32).astype(np.float64)


def f64(x):
    return np.asarray(x).astype(np.float64)


def bf_vals(x):
    """bf16로 나타낼 수 있는 값을 fp32 배열로(변조 벡터, 정규화 가중치 등)."""
    return r16(x).astype(np.float32)


def rel_l2(a, b):
    a, b = f64(a), f64(b)
    n = float(np.linalg.norm(b))
    return float(np.linalg.norm(a - b) / (n if n > 0 else 1.0))


# ----------------------------------------------------------------------------- 연산(fp64)

_erf = np.frompyfunc(math.erf, 1, 1)


def erf(x):
    x = np.asarray(x, dtype=np.float64)
    return _erf(x).astype(np.float64)


def gelu(x):
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def silu(x):
    return x / (1.0 + np.exp(-x))


# 키는 nkidnn/kernels/ffn.py ACTIVATIONS의 키다(gelu_sigmoid는 torch에 같은 연산이 없어 뺐다).
ACTS = {"gelu": gelu, "gelu_tanh": gelu_tanh, "silu": silu, "relu": lambda x: np.maximum(x, 0.0),
        "identity": lambda x: x}


def layer_norm(x, eps=1e-6):
    """affine 없는 LayerNorm(마지막 축)."""
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps)


def rms_norm(x, w, eps=1e-6):
    return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps) * w


def rope_split_half(x, cos, sin):
    """x [..., L, dh], cos/sin [L, dh/2]. 짝 (i, i + dh/2)를 각도 i로 돌린다."""
    h = x.shape[-1] // 2
    a, b = x[..., :h], x[..., h:]
    return np.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)


def norm_fn(norm):
    """'layer'(affine 없는 LayerNorm) 또는 'rms'(가중치 없는 RMSNorm. 가중치는 호스트가 1+scale에 접는다)."""
    if norm == "layer":
        return layer_norm
    if norm == "rms":
        return lambda x, eps=1e-6: x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps)
    raise ValueError(norm)


def modulate(x, s1p, shift, eps=1e-6, norm="layer"):
    """x [B, L, D] -> N(x)(1+scale) + shift. s1p, shift [B, D]. N은 LayerNorm 또는 RMSNorm."""
    return norm_fn(norm)(x, eps) * s1p[:, None, :] + shift[:, None, :]


def sdpa(q, k, v, scale, qchunk=256):
    """softmax(scale q k^T) v. q [G, Tq, dh], k, v [G, Tk, dh] -> [G, Tq, dh] (fp64, query 묶음으로 메모리를 줄인다)."""
    G, Tq, dh = q.shape
    out = np.empty((G, Tq, v.shape[-1]))
    kt = np.ascontiguousarray(k.transpose(0, 2, 1))
    for c0 in range(0, Tq, qchunk):
        s = np.matmul(q[:, c0:c0 + qchunk], kt) * scale
        s -= s.max(-1, keepdims=True)
        p = np.exp(s)
        out[:, c0:c0 + qchunk] = np.matmul(p, v) / p.sum(-1, keepdims=True)
    return out


# ----------------------------------------------------------------------------- PyTorch BF16 모사

def modulate_emul(x, scale, shift, res, eps=1e-6, norm="layer"):
    """normalize(): N -> *(1+scale) -> +shift -> 계산 dtype(bf16). x는 잔차 값(res dtype의 값), scale/shift bf16 값.
    norm='rms'는 같은 자리에서 반올림한다(2026-12-08 인스턴스 CPU torch와 대조: ffn·front D 3072, e_모사/e_torch 1.0000)."""
    nf = norm_fn(norm)
    if res == "bf16":
        return r16(r16(r16(nf(x, eps)) * r16(1.0 + scale)[:, None, :]) + shift[:, None, :])
    return r16(nf(x, eps) * r16(1.0 + scale)[:, None, :] + shift[:, None, :])


def linear_emul(h16, w, b=None):
    """F.linear(bf16): fp32 누산, bias 포함 한 번 반올림. w [out, in]."""
    y = h16 @ w.T
    if b is not None:
        y = y + b
    return r16(y)


def rms_norm_emul(t16, w, eps=1e-6):
    """F.rms_norm(bf16, 가중치 bf16): r16(x * rstd * w), 반올림 한 번(torch 2.14 CPU의 융합 커널. 칩에서 대조)."""
    return r16(t16 / np.sqrt((t16 ** 2).mean(-1, keepdims=True) + eps) * w)


def rope_emul(t16, cos, sin):
    return r16(rope_split_half(t16, cos, sin))


def gated_residual_emul(x, gate, y16, res):
    """addcmul(x, gate, y): x [B, L, D], gate [B, D] bf16 값, y16 [B, L, D] bf16 값."""
    v = x + gate[:, None, :] * y16
    return r16(v) if res == "bf16" else r32(v)


SDPA_KV_BLOCK = 512     # torch CPU flash 커널의 key 블록(kv 길이 512 이상일 때)


def sdpa_emul(q16, k16, v16, scale, qchunk=256, kv_block=SDPA_KV_BLOCK):
    """SDPA(bf16) 모사. 입력은 bf16 값(fp64 배열). 모듈 설명 3번의 순서.

    key를 kv_block개씩 돌며 누적 최대 m으로 p = exp(s - m)을 구하고, 행 합 l은 fp32 p로, 분자는 bf16(p) V로 쌓는다.
    최대가 커지면 앞의 l과 분자에 exp(m_old - m_new)를 곱한다(반올림 없음). 끝에 분자 / l을 r16.
    """
    G, Tq, dh = q16.shape
    Tk = k16.shape[1]
    out = np.empty((G, Tq, v16.shape[-1]))
    kt = np.ascontiguousarray(k16.transpose(0, 2, 1))
    for c0 in range(0, Tq, qchunk):
        s = np.matmul(q16[:, c0:c0 + qchunk], kt) * scale
        nq = s.shape[1]
        m = np.full((G, nq, 1), -np.inf)
        l = np.zeros((G, nq, 1))
        acc = np.zeros((G, nq, v16.shape[-1]))
        for k0 in range(0, Tk, kv_block):
            sb = s[:, :, k0:k0 + kv_block]
            mn = np.maximum(m, sb.max(-1, keepdims=True))
            p = np.exp(sb - mn)
            corr = np.exp(m - mn)
            l = p.sum(-1, keepdims=True) + corr * l
            acc = acc * corr + np.matmul(r16(p), v16[:, k0:k0 + kv_block])
            m = mn
        out[:, c0:c0 + qchunk] = acc / l
    return r16(out)
