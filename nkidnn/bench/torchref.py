"""실제 PyTorch BF16(CPU)로 같은 연산을 돌리는 도우미. 모사 분모(refs.py)를 대조하는 데 쓴다(스펙 판정 5, Q17).

인스턴스에서만 쓴다(WSL 시뮬레이터 환경에는 torch가 없다). torch는 함수 안에서 import한다.
연산 순서는 기준 구현 `nkidnn/models/cosmos_predict2.py`를 BF16으로 돌린 것과 같게 쓴다:
- normalize: F.layer_norm(x) * (1 + scale) + shift, 그다음 .to(계산 dtype). scale·shift는 bf16 텐서.
- gated_residual: torch.addcmul(x, gate.to(x.dtype), y.to(x.dtype)).
- q/k 정규화: F.rms_norm(t, (dh,), w_bf16, eps)(nn.RMSNorm.forward와 같다).
- RoPE: apply_rope_split_half(fp32 표로 계산하고 .to(x.dtype)).
- SDPA: F.scaled_dot_product_attention(bf16 q, k, v), 마스크 없음.
드라이버의 torch_bf16(p, x)가 이 조각들로 커널과 같은 출력을 만들고, 출력은 커널 배치의 fp64 NumPy로 돌려준다.
"""

import numpy as np

from nkidnn.bench.refs import BF16


def torch():
    import torch as _t
    return _t


def t16(a):
    """bf16 값(fp64/fp32 NumPy) -> torch.bfloat16(값 그대로, bf16 값이라 반올림 없음)."""
    T = torch()
    b = np.ascontiguousarray(np.asarray(a, dtype=np.float32).astype(BF16))
    return T.from_numpy(b.view(np.int16)).view(T.bfloat16)


def t32(a):
    T = torch()
    return T.from_numpy(np.ascontiguousarray(np.asarray(a, dtype=np.float32)))


def np64(t):
    T = torch()
    t = t.detach().cpu()
    if t.dtype == T.bfloat16:
        return t.view(T.int16).numpy().view(BF16).astype(np.float64)
    return t.to(T.float64).numpy()


def residual(x, res):
    return t16(x) if res == "bf16" else t32(x)


def normalize(x_t, scale, shift, eps, norm="layer"):
    """x_t [B, L, D](잔차 dtype), scale/shift [B, D] bf16 값 -> h [B, L, D] bf16."""
    T = torch()
    F = T.nn.functional
    D = x_t.shape[-1]
    sc, sh = t16(scale)[:, None, :], t16(shift)[:, None, :]
    h = F.layer_norm(x_t, (D,), eps=eps) if norm == "layer" else F.rms_norm(x_t, (D,), None, eps=eps)
    h = h * (1 + sc) + sh
    return h.to(T.bfloat16)


def gated_residual(x_t, gate, y):
    T = torch()
    g = t16(gate)[:, None, :]
    return T.addcmul(x_t, g.to(x_t.dtype), y.to(x_t.dtype))


def rope_split_half(x, cos, sin):
    """기준 구현 apply_rope_split_half와 같은 식. x [B, L, H, dh], cos/sin [L, dh/2] fp32."""
    T = torch()
    half = x.shape[-1] // 2
    c = t32(cos)[:, None, :]
    s = t32(sin)[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return T.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).to(x.dtype)


def act(name, a):
    T = torch()
    F = T.nn.functional
    if name == "gelu":
        return F.gelu(a)
    if name == "gelu_tanh":
        return F.gelu(a, approximate="tanh")
    if name == "silu":
        return F.silu(a)
    if name == "relu":
        return F.relu(a)
    if name == "identity":
        return a
    raise ValueError(name)


def info():
    """대조 결과에 남길 torch 정보: 버전, CPU에서 SDPA가 고르는 경로(flash 여부)."""
    T = torch()
    d = {"torch": T.__version__, "threads": T.get_num_threads()}
    try:
        d["cpu_flash_sdp"] = bool(T.backends.cpu.flash_sdp_enabled()) if hasattr(T.backends, "cpu") and \
            hasattr(T.backends.cpu, "flash_sdp_enabled") else None
    except Exception:  # noqa: BLE001
        d["cpu_flash_sdp"] = None
    return d
