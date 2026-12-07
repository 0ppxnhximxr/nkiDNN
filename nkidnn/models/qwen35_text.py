"""Qwen3.5 언어 모델의 텍스트 경로(transformers `Qwen3_5Model`에서 비전 타워를 뺀 것)의 독립 PyTorch 구현.

MOSS-Image의 텍스트 인코더(Qwen3.5-9B)를 Trn2 커널로 옮길 때 품질 기준과 층별 대조에 쓴다. 의존성은 torch와
safetensors뿐이다. 크기(hidden, head 수, 층 종류 순서, conv 탭 수 ...)는 모두 체크포인트의 config.json에서 읽는다.
입력은 토큰 열 하나(배치 1), 출력은 마지막 정규화를 거친 `last_hidden_state` [L, hidden]이다.

계산(층 i, 잔차 스트림 x [L, D]):

    h  = x + Mixer_i(N1_i(x))
    x' = h + W_down (silu(W_gate N2_i(h)) ⊙ W_up N2_i(h))
    출력 = N_final(x_last)
    N(x) = x · rsqrt(mean(x²) + eps) · (1 + w)        0 중심 가중치. fp32에서 곱하고 한 번 반올림한다.

Mixer는 config의 layer_types[i]로 고른다.

- "full_attention": gated 어텐션(GQA, causal). q·gate 투영의 행은 head마다 [q dh | gate dh]로 교차하므로 적재할
  때 q 행과 gate 행으로 나눈다(`split_q_gate_rows`). q, k에 head별 N(가중치는 head끼리 공유), 앞 rotary_dim
  차원에 split-half RoPE(짝 i, i + rotary_dim/2, 각 = 위치 · θ^(−2i/rotary_dim)), q head h는 kv head
  h // (heads / kv_heads), scale dh^−1/2, 출력 ⊙ sigmoid(gate), W_o.
- "linear_attention": Gated DeltaNet. v head h는 k head h // (Hv / Hk)를 쓴다.
      [q; k; v] = W_qkv x (행 순서 q Hk·dk | k Hk·dk | v Hv·dv),  z = W_z x,  a = W_a x,  b = W_b x
      q, k, v ← SiLU(채널별 causal conv, K탭, t < 0은 0)
      β = sigmoid(b),   g = −exp(A_log) · softplus(a + dt_bias)                     (g는 fp32)
      q, k ← L2 정규화(eps 1e-6, 제곱합 안),  q ← q · dk^−1/2                       (fp32)
      S_t = e^{g_t} S_{t−1} + k_t (β_t (v_t − (e^{g_t} S_{t−1})ᵀ k_t))ᵀ,   o_t = S_tᵀ q_t   (S ∈ R^{dk×dv}, S_0 = 0)
      y = (RMS 정규화(o) · w_n) ⊙ silu(z)     w_n은 보통 가중치(1 중심 아님), head별 dv 차원
      Mixer 출력 = W_out y
  핵심(점화식)은 두 꼴이 있다. 청크 꼴 `gdn_chunk`(fp32 행렬곱, 기본)과 토큰별 점화식 `gdn_recurrent`(fp64,
  검증용). 청크 꼴의 식은 `gdn_chunk`의 문서 문자열에 있다.

정밀도. `dtype=torch.float32`면 모든 단계가 fp32다(기준 출력 C32와 대조하는 모드). `torch.bfloat16`이면
transformers BF16 실행의 반올림 자리를 따른다: 텐서를 bf16으로 만들고, 정규화·g·GDN 핵심·어텐션 내부는 fp32로
계산한 뒤 한 번 반올림한다(어텐션은 CPU SDPA의 bf16 경로를 흉내 낸 것이라 비트까지 같지는 않다).
`residual_dtype`은 잔차 스트림의 dtype만 바꾼다(None이면 `dtype`). `torch.float64`면 모든 단계가 fp64다
(RoPE 표만 fp32로 만든 값을 그대로 쓴다). fp32 구현 둘의 차이가 반올림 잡음인지 가리는 심판용이다.

채움. `forward(ids, pad_mask=m)`이면 m이 참인 토큰은 채운 토큰이다. `neutral_pad=True`(기본)면 그 토큰의 a, b를
−1e4로 바꿔 g = 0, β = 0이 되게 한다(GDN 상태가 그 토큰을 지나도 그대로다). 모든 단계가 causal이거나 토큰별이라
오른쪽 채움은 유효 토큰의 값을 바꾸지 않는다. 왼쪽 채움은 바꾼다(위치와 어텐션 키가 달라진다).

관측(`tap`). forward의 `tap` 인자는 `tap(name, layer, value)`로 불린다. 이름: embed, mixer_out, mid, mlp_hidden,
mlp_out, layer_out, final, gdn_gates((g, β)), gdn_qkv((q, k, v) conv 뒤 [L, H, d]),
gdn_core_in((q, k, v, g, β), [H, L, d] fp32 이상), gdn_core_out,
attn_scores(dict, tap.wants에 "attn_scores"가 있을 때만 계산). 계산은 바꾸지 않는다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn.functional as F

__all__ = [
    "PAD_NEG",
    "Qwen35TextConfig",
    "Qwen35Text",
    "load_weights",
    "zc_rms_norm",
    "split_q_gate_rows",
    "rope_inv_freq",
    "rope_tables",
    "apply_partial_rope",
    "kv_head_index",
    "causal_gqa_attention",
    "causal_conv_silu",
    "gdn_decay",
    "gdn_prepare_qk",
    "expand_k_heads",
    "gdn_chunk",
    "gdn_recurrent",
    "gated_rms_norm",
]

PAD_NEG = -1.0e4  # 채운 토큰의 a, b. softplus(−1e4 + dt_bias) = 0 → g = 0, sigmoid(−1e4) = 0 → β = 0


def _up(x: torch.Tensor) -> torch.Tensor:
    """내부 계산 dtype: fp32 이상(bf16·fp32 → fp32, fp64 → fp64). fp64 모드는 반올림 잡음의 심판용이다."""
    return x.to(torch.promote_types(x.dtype, torch.float32))


# --------------------------------------------------------------------------- 설정


@dataclass(frozen=True)
class Qwen35TextConfig:
    hidden: int
    layers: int
    layer_types: tuple
    intermediate: int
    vocab: int
    eps: float
    heads: int            # full attention q head 수
    kv_heads: int
    head_dim: int
    rotary_dim: int       # RoPE를 거는 앞쪽 차원 수(부분 RoPE)
    rope_theta: float
    lin_k_heads: int      # GDN q·k head 수
    lin_v_heads: int      # GDN v head 수
    lin_k_dim: int
    lin_v_dim: int
    conv_kernel: int

    @classmethod
    def from_hf(cls, cfg: dict) -> "Qwen35TextConfig":
        """config.json(dict). `text_config`가 있으면 그것을 읽는다. 이 구현이 다루지 않는 설정이면 실패한다."""
        t = cfg.get("text_config", cfg)
        if t.get("hidden_act", "silu") != "silu":
            raise ValueError(f"hidden_act {t.get('hidden_act')} not supported")
        if t.get("attention_bias", False):
            raise ValueError("attention_bias=True not supported")
        if not t.get("attn_output_gate", True):
            raise ValueError("attn_output_gate=False not supported")
        if t.get("mlp_only_layers"):
            raise ValueError("mlp_only_layers not supported")
        rope = dict(t.get("rope_parameters") or {})
        if rope.get("rope_type", "default") != "default":
            raise ValueError(f"rope_type {rope.get('rope_type')} not supported")
        partial = rope.get("partial_rotary_factor", t.get("partial_rotary_factor", 1.0))
        theta = rope.get("rope_theta", t.get("rope_theta"))
        heads = t["num_attention_heads"]
        head_dim = t.get("head_dim") or t["hidden_size"] // heads
        rotary = int(head_dim * partial)
        if rotary % 2:
            raise ValueError(f"rotary dim {rotary} must be even")
        # 텍스트만 넣으면 M-RoPE의 세 위치 축이 같아 1D RoPE와 같다. 구간 합이 주파수 수와 맞는지만 본다.
        sec = rope.get("mrope_section")
        if sec is not None and sum(sec) != rotary // 2:
            raise ValueError(f"mrope_section {sec} does not cover {rotary // 2} frequencies")
        types = tuple(t["layer_types"])
        if len(types) != t["num_hidden_layers"] or set(types) - {"full_attention", "linear_attention"}:
            raise ValueError(f"layer_types {types}")
        return cls(
            hidden=t["hidden_size"], layers=t["num_hidden_layers"], layer_types=types,
            intermediate=t["intermediate_size"], vocab=t["vocab_size"], eps=float(t["rms_norm_eps"]),
            heads=heads, kv_heads=t["num_key_value_heads"], head_dim=head_dim, rotary_dim=rotary,
            rope_theta=float(theta),
            lin_k_heads=t["linear_num_key_heads"], lin_v_heads=t["linear_num_value_heads"],
            lin_k_dim=t["linear_key_head_dim"], lin_v_dim=t["linear_value_head_dim"],
            conv_kernel=t["linear_conv_kernel_dim"],
        )

    @classmethod
    def from_dir(cls, path) -> "Qwen35TextConfig":
        return cls.from_hf(json.loads((Path(path) / "config.json").read_text()))


# --------------------------------------------------------------------------- 연산 조각(모듈 수준 함수)


def zc_rms_norm(x: torch.Tensor, scale: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    """0 중심 RMSNorm. scale = 1 + w(fp32). 정규화와 곱은 fp32, 반올림은 끝에 한 번."""
    xf = _up(x)
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (y * scale).to(out_dtype)


def split_q_gate_rows(w: torch.Tensor, heads: int, head_dim: int):
    """q·gate 투영 가중치 [heads·2·dh, D]의 행을 q [heads·dh, D]와 gate [heads·dh, D]로 나눈다.

    head h의 행 h·2dh + [0, dh)가 q, h·2dh + [dh, 2dh)가 gate다(head마다 교차)."""
    v = w.view(heads, 2, head_dim, w.shape[-1])
    return v[:, 0].reshape(heads * head_dim, -1).contiguous(), v[:, 1].reshape(heads * head_dim, -1).contiguous()


def rope_inv_freq(rotary_dim: int, theta: float) -> torch.Tensor:
    """주파수 [rotary_dim/2] fp32: θ^(−2i/rotary_dim). fp32에서 거듭제곱한다(기준 구현과 같은 자리)."""
    return 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))


def rope_tables(n: int, rotary_dim: int, theta: float, start: int = 0):
    """위치 start..start+n−1의 (cos, sin) fp32 [n, rotary_dim]. 각도 = 위치(fp32) × 주파수(fp32), 두 반쪽에 같은 값."""
    pos = torch.arange(start, start + n, dtype=torch.float32)
    ang = pos[:, None] * rope_inv_freq(rotary_dim, theta)[None, :]
    c, s = ang.cos(), ang.sin()
    return torch.cat([c, c], dim=-1), torch.cat([s, s], dim=-1)


def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [L, H, dh]의 앞 r = cos.shape[-1] 차원에 split-half 회전(짝 i, i + r/2). 나머지 차원은 그대로.

    cos, sin은 x와 같은 dtype이어야 한다(bf16 모드에서는 bf16 원소 연산이 기준 구현의 반올림 자리다)."""
    r = cos.shape[-1]
    half = r // 2
    xr, xp = x[..., :r], x[..., r:]
    rot = torch.cat([-xr[..., half:], xr[..., :half]], dim=-1)
    out = xr * cos[:, None, :] + rot * sin[:, None, :]
    return torch.cat([out, xp], dim=-1)


def kv_head_index(heads: int, kv_heads: int) -> torch.Tensor:
    """q head h가 읽는 kv head 번호: h // (heads / kv_heads)(이웃한 q head 묶음이 kv head 하나를 쓴다)."""
    return torch.arange(heads) // (heads // kv_heads)


def causal_gqa_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float,
                         want_stats: bool = False, block: int = 512):
    """causal 어텐션. q [L, H, dh], k·v [L, Hkv, dh] → [L, H, dh] (q.dtype).

    점수·softmax·가중합은 fp32다. bf16 입력이면 softmax의 지수 값을 bf16으로 반올림해 v와 곱하고(CPU SDPA bf16
    경로의 자리), 분모는 fp32 그대로 쓴다. want_stats면 query별 최대 점수 [H, L], log 분모(logsumexp) [H, L],
    0번 키의 점수 [H, L]도 돌려준다(점수는 scale을 곱한 값, 유효한 키 s ≤ t만)."""
    L, H, dh = q.shape
    idx = kv_head_index(H, k.shape[1])
    qf = _up(q).permute(1, 0, 2)                       # [H, L, dh]
    kf = _up(k).permute(1, 0, 2)[idx]                  # [H, L, dh]
    vf = _up(v).permute(1, 0, 2)[idx]
    reduced = q.dtype not in (torch.float32, torch.float64)
    out = torch.empty(H, L, dh, dtype=qf.dtype)
    smax = torch.empty(H, L) if want_stats else None
    lse = torch.empty(H, L) if want_stats else None
    key0 = torch.empty(H, L) if want_stats else None
    for t0 in range(0, L, block):
        t1 = min(L, t0 + block)
        s = (qf[:, t0:t1] @ kf[:, :t1].transpose(1, 2)) * scale          # [H, bq, t1]
        future = torch.arange(t1)[None, :] > torch.arange(t0, t1)[:, None]
        s = s.masked_fill(future[None], float("-inf"))
        m = s.amax(-1, keepdim=True)
        e = torch.exp(s - m)
        den = e.sum(-1, keepdim=True)
        if reduced:
            e = e.to(q.dtype).float()
        out[:, t0:t1] = (e @ vf[:, :t1]) / den
        if want_stats:
            smax[:, t0:t1] = m[..., 0]
            lse[:, t0:t1] = (m + den.log())[..., 0]
            key0[:, t0:t1] = s[..., 0]
    o = out.permute(1, 0, 2).to(q.dtype)
    return (o, {"score_max": smax, "lse": lse, "key0": key0}) if want_stats else (o, None)


def causal_conv_silu(u: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """채널별 causal conv + SiLU. u [L, C], w [C, K] → [L, C] (u.dtype).

    c[t] = Σ_j w[:, j] · u[t − (K−1) + j], t < 0의 u는 0. 누산은 fp32, 반올림은 SiLU 앞과 뒤에 한 번씩."""
    L, C = u.shape
    K = w.shape[1]
    uf = _up(u)
    wf = w.to(uf.dtype)
    acc = torch.zeros(L, C, dtype=uf.dtype)
    for j in range(K):
        sh = K - 1 - j
        if sh >= L:
            continue
        acc[sh:] += uf[: L - sh] * wf[:, j]
    return F.silu(acc.to(u.dtype))


def gdn_decay(a: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor) -> torch.Tensor:
    """log 감쇠 g = −exp(A_log) · softplus(a + dt_bias), fp32 이상 [L, Hv]. g ≤ 0이고 상태는 매 토큰 e^g배가 된다."""
    a = _up(a)
    return -torch.exp(a_log.to(a.dtype)) * F.softplus(a + dt_bias.to(a.dtype))


def gdn_prepare_qk(q: torch.Tensor, k: torch.Tensor, eps: float = 1e-6):
    """head별 L2 정규화(x · rsqrt(Σx² + eps)) 뒤 q에 dk^−1/2. 입력 dtype 그대로 계산한다(fp32 이상) [..., dk]."""
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + eps)
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + eps)
    return q * (q.shape[-1] ** -0.5), k


def expand_k_heads(x: torch.Tensor, v_heads: int) -> torch.Tensor:
    """q·k [L, Hk, d] → [L, Hv, d]. v head h는 k head h // (Hv / Hk)(이웃한 v head 둘이 k head 하나를 쓴다)."""
    rep = v_heads // x.shape[1]
    return x[:, torch.arange(v_heads) // rep]


def gdn_chunk(q, k, v, g, beta, chunk: int = 64, state: Optional[torch.Tensor] = None):
    """Gated delta rule을 청크 단위로. q, k [H, L, dk](정규화·scale 끝), v [H, L, dv], g, β [H, L], 모두 fp32(또는 fp64).
    반환 (o [H, L, dv], S [H, dk, dv]).

    길이 C 청크 안에서 위치 r, Γ_r = Σ_{i≤r} g_i, 청크 시작 상태 S₀:
        u_r = β_r (v_r − (e^{Γ_r} S₀ + Σ_{s<r} e^{Γ_r−Γ_s} k_s u_sᵀ)ᵀ k_r)
      ⇒ (I + A) U = diag(β) V − diag(β e^Γ) K S₀,   A_rs = β_r e^{Γ_r−Γ_s} k_r·k_s (s < r)
        U = T diag(β) V,  W = T diag(β e^Γ) K  (T = (I + A)⁻¹, 청크끼리 독립),  Ũ = U − W S₀
        o_r = e^{Γ_r} S₀ᵀ q_r + Σ_{s≤r} e^{Γ_r−Γ_s} (q_r·k_s) ũ_s
        S_C = e^{Γ_C} S₀ + Σ_s e^{Γ_C−Γ_s} k_s ũ_sᵀ
    지수는 Γ_r − Γ_s ≤ 0(s ≤ r)과 Γ ≤ 0만 쓴다. e^{−Γ}를 만들거나 e^Γ로 나누지 않는다. Qwen3.5-9B 실제 가중치에서
    청크(128) 안 누적 log 감쇠가 −1279까지 내려갔다(e^Γ는 fp32·fp64 모두 0이 되고, 곱하는 자리에서만 쓰므로 맞는
    극한이다). 길이를 C의 배수로 맞출 때 붙이는 토큰은 0(q = k = v = 0, g = 0, β = 0)이라 상태와 앞 토큰에
    영향이 없다."""
    H, L, dk = k.shape
    dv = v.shape[-1]
    C = int(chunk)
    n = -(-L // C)
    pad = n * C - L
    if pad:
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        g, beta = (F.pad(x, (0, pad)) for x in (g, beta))
    q, k = q.reshape(H, n, C, dk), k.reshape(H, n, C, dk)
    v = v.reshape(H, n, C, dv)
    beta = beta.reshape(H, n, C)
    gam = g.reshape(H, n, C).cumsum(-1)                                   # Γ
    idx = torch.arange(C)
    incl = idx[:, None] >= idx[None, :]                                    # s ≤ r (행 r, 열 s)
    strict = idx[:, None] > idx[None, :]                                   # s < r
    dec = torch.exp((gam[..., :, None] - gam[..., None, :]).masked_fill(~incl, float("-inf")))
    a_mat = (beta[..., :, None] * (k @ k.transpose(-1, -2)) * dec).masked_fill(~strict, 0.0)
    tri = a_mat + torch.eye(C, dtype=k.dtype)
    u_mat = torch.linalg.solve_triangular(tri, beta[..., None] * v, upper=False, unitriangular=True)
    w_mat = torch.linalg.solve_triangular(tri, (beta * torch.exp(gam))[..., None] * k, upper=False,
                                          unitriangular=True)
    p_mat = (q @ k.transpose(-1, -2)) * dec                               # e^{Γ_r−Γ_s} q_r·k_s, s ≤ r
    q_dec = torch.exp(gam)[..., None] * q                                  # e^{Γ_r} q_r
    k_dec = torch.exp(gam[..., -1:] - gam)[..., None] * k                  # e^{Γ_C−Γ_s} k_s
    c_dec = torch.exp(gam[..., -1])                                        # e^{Γ_C} [H, n]
    s_mat = torch.zeros(H, dk, dv, dtype=k.dtype) if state is None else state.to(k.dtype)
    out = torch.empty(H, n, C, dv, dtype=k.dtype)
    for j in range(n):
        u_t = u_mat[:, j] - w_mat[:, j] @ s_mat
        out[:, j] = q_dec[:, j] @ s_mat + p_mat[:, j] @ u_t
        s_mat = c_dec[:, j, None, None] * s_mat + k_dec[:, j].transpose(-1, -2) @ u_t
    return out.reshape(H, n * C, dv)[:, :L], s_mat


def gdn_recurrent(q, k, v, g, beta, state: Optional[torch.Tensor] = None):
    """토큰별 점화식(fp64, 검증용). 입력은 gdn_chunk와 같고 fp64로 바꿔 계산한다. 반환 (o fp64, S fp64).

        S_t = e^{g_t} S_{t−1};  S_t += k_t (β_t (v_t − S_tᵀ k_t))ᵀ;  o_t = S_tᵀ q_t"""
    q, k, v, g, beta = (x.double() for x in (q, k, v, g, beta))
    H, L, dk = k.shape
    dv = v.shape[-1]
    s_mat = torch.zeros(H, dk, dv, dtype=torch.float64) if state is None else state.double()
    out = torch.empty(H, L, dv, dtype=torch.float64)
    a = torch.exp(g)
    for t in range(L):
        s_mat = s_mat * a[:, t, None, None]
        kt = k[:, t]
        u = beta[:, t, None] * (v[:, t] - torch.einsum("hk,hkv->hv", kt, s_mat))
        s_mat = s_mat + kt[:, :, None] * u[:, None, :]
        out[:, t] = torch.einsum("hk,hkv->hv", q[:, t], s_mat)
    return out, s_mat


def gated_rms_norm(o: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """GDN 출력 정규화. o, z [..., dv](같은 dtype), w [dv](보통 가중치).

    RMS 정규화(fp32) → o.dtype 반올림 → × w(o.dtype) → × silu(z)(fp32) → o.dtype."""
    of = _up(o)
    y = (of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + eps)).to(o.dtype)
    y = w * y
    return (y * F.silu(_up(z))).to(o.dtype)


# --------------------------------------------------------------------------- 가중치


def _find_prefix(names) -> str:
    for p in ("language_model.", "model.language_model.", "model."):
        if p + "embed_tokens.weight" in names:
            return p
    raise KeyError("embed_tokens.weight not found under a known prefix")


def load_weights(path, dtype: torch.dtype = torch.float32):
    """체크포인트 폴더(config.json + safetensors)에서 언어 모델 가중치만 읽는다. 비전 타워는 읽지 않는다.

    반환 (cfg, state). state는 접두사를 뗀 이름 → 텐서. 임베딩 표는 저장 dtype 그대로(행을 꺼낼 때 바꾼다),
    나머지는 dtype으로 바꾼다(bf16 → fp32는 정확하다)."""
    from safetensors import safe_open

    path = Path(path)
    cfg = Qwen35TextConfig.from_dir(path)
    index = path / "model.safetensors.index.json"
    if index.exists():
        wmap = json.loads(index.read_text())["weight_map"]
    else:
        wmap = {}
        with safe_open(str(path / "model.safetensors"), framework="pt") as f:
            for name in f.keys():
                wmap[name] = "model.safetensors"
    prefix = _find_prefix(wmap)
    files = {}
    for name, fn in wmap.items():
        if name.startswith(prefix):
            files.setdefault(fn, []).append(name)
    state = {}
    for fn, names in sorted(files.items()):
        with safe_open(str(path / fn), framework="pt") as f:
            for name in names:
                t = f.get_tensor(name)
                key = name[len(prefix):]
                state[key] = t if key == "embed_tokens.weight" else t.to(dtype)
    return cfg, state


# --------------------------------------------------------------------------- 모델


class Qwen35Text:
    """언어 모델 텍스트 경로. 가중치는 적재할 때 커널 경로가 쓸 꼴로 미리 나눠 둔다(q·gate 행, qkv 행, conv 채널).

    gdn_core: "chunk"(청크 꼴 fp32, 크기 `chunk`) 또는 "recurrent64"(fp64 토큰별 점화식)."""

    def __init__(self, cfg: Qwen35TextConfig, state: dict, dtype: torch.dtype = torch.float32,
                 residual_dtype: Optional[torch.dtype] = None, gdn_core: str = "chunk", chunk: int = 64):
        if gdn_core not in ("chunk", "recurrent64"):
            raise ValueError(f"gdn_core {gdn_core}")
        self.cfg = cfg
        self.dtype = dtype
        self.residual_dtype = residual_dtype or dtype
        self.gdn_core = gdn_core
        self.chunk = chunk
        self.embed_table = state["embed_tokens.weight"]
        self.final_scale = 1.0 + state["norm.weight"].float()
        self.layers = [self._prepare_layer(i, state) for i in range(cfg.layers)]

    @classmethod
    def from_pretrained(cls, path, dtype: torch.dtype = torch.float32, **kw) -> "Qwen35Text":
        cfg, state = load_weights(path, dtype)
        return cls(cfg, state, dtype=dtype, **kw)

    def _prepare_layer(self, i: int, st: dict) -> dict:
        c = self.cfg
        p = f"layers.{i}."
        d = {
            "type": c.layer_types[i],
            "n1": 1.0 + st[p + "input_layernorm.weight"].float(),
            "n2": 1.0 + st[p + "post_attention_layernorm.weight"].float(),
            "w_gate": st[p + "mlp.gate_proj.weight"],
            "w_up": st[p + "mlp.up_proj.weight"],
            "w_down": st[p + "mlp.down_proj.weight"],
        }
        if d["type"] == "full_attention":
            a = p + "self_attn."
            d["w_q"], d["w_g"] = split_q_gate_rows(st[a + "q_proj.weight"], c.heads, c.head_dim)
            d["w_k"] = st[a + "k_proj.weight"]
            d["w_v"] = st[a + "v_proj.weight"]
            d["w_o"] = st[a + "o_proj.weight"]
            d["q_scale"] = 1.0 + st[a + "q_norm.weight"].float()
            d["k_scale"] = 1.0 + st[a + "k_norm.weight"].float()
        else:
            a = p + "linear_attn."
            kd = c.lin_k_heads * c.lin_k_dim
            vd = c.lin_v_heads * c.lin_v_dim
            w_qkv = st[a + "in_proj_qkv.weight"]
            conv = st[a + "conv1d.weight"].reshape(kd * 2 + vd, c.conv_kernel)
            if w_qkv.shape[0] != 2 * kd + vd:
                raise ValueError(f"layer {i}: in_proj_qkv rows {w_qkv.shape[0]} != {2 * kd + vd}")
            d["w_qkv"] = w_qkv
            d["conv"] = conv
            d["w_z"] = st[a + "in_proj_z.weight"]
            d["w_a"] = st[a + "in_proj_a.weight"]
            d["w_b"] = st[a + "in_proj_b.weight"]
            d["a_log"] = st[a + "A_log"].float()
            d["dt_bias"] = st[a + "dt_bias"].float()
            d["norm_w"] = st[a + "norm.weight"]
            d["w_out"] = st[a + "out_proj.weight"]
        return d

    # ---------------------------------------------------------------- 층 부분

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        """토큰 행 꺼내기(색인). [L] → [L, D] residual_dtype."""
        return self.embed_table[ids].to(self.residual_dtype)

    def _mlp(self, lw, x, i, tap):
        hdn = F.silu(F.linear(x, lw["w_gate"])) * F.linear(x, lw["w_up"])
        if tap is not None:
            tap("mlp_hidden", i, hdn)
        return F.linear(hdn, lw["w_down"])

    def _attention(self, lw, x, i, rope, tap):
        c = self.cfg
        L = x.shape[0]
        q = F.linear(x, lw["w_q"]).view(L, c.heads, c.head_dim)
        gate = F.linear(x, lw["w_g"])
        k = F.linear(x, lw["w_k"]).view(L, c.kv_heads, c.head_dim)
        v = F.linear(x, lw["w_v"]).view(L, c.kv_heads, c.head_dim)
        q = zc_rms_norm(q, lw["q_scale"], c.eps, x.dtype)
        k = zc_rms_norm(k, lw["k_scale"], c.eps, x.dtype)
        cos, sin = rope
        q = apply_partial_rope(q, cos, sin)
        k = apply_partial_rope(k, cos, sin)
        want = tap is not None and "attn_scores" in getattr(tap, "wants", ())
        o, st = causal_gqa_attention(q, k, v, c.head_dim ** -0.5, want_stats=want)
        if want:
            tap("attn_scores", i, st)
        o = o.reshape(L, c.heads * c.head_dim) * torch.sigmoid(gate)
        return F.linear(o, lw["w_o"])

    def _gdn(self, lw, x, i, pad_mask, neutral_pad, tap):
        c = self.cfg
        L = x.shape[0]
        kd = c.lin_k_heads * c.lin_k_dim
        qkv = F.linear(x, lw["w_qkv"])
        z = F.linear(x, lw["w_z"]).view(L, c.lin_v_heads, c.lin_v_dim)
        a = F.linear(x, lw["w_a"])
        b = F.linear(x, lw["w_b"])
        if pad_mask is not None and neutral_pad:
            a = a.masked_fill(pad_mask[:, None], PAD_NEG)
            b = b.masked_fill(pad_mask[:, None], PAD_NEG)
        cv = causal_conv_silu(qkv, lw["conv"])
        q = cv[:, :kd].reshape(L, c.lin_k_heads, c.lin_k_dim)
        k = cv[:, kd:2 * kd].reshape(L, c.lin_k_heads, c.lin_k_dim)
        v = cv[:, 2 * kd:].reshape(L, c.lin_v_heads, c.lin_v_dim)
        beta = torch.sigmoid(b)
        g = gdn_decay(a, lw["a_log"], lw["dt_bias"])
        if tap is not None:
            tap("gdn_gates", i, (g, beta))
        if tap is not None:
            tap("gdn_qkv", i, (q, k, v))
        qf, kf = gdn_prepare_qk(_up(q), _up(k))
        qf = expand_k_heads(qf, c.lin_v_heads).transpose(0, 1)           # [Hv, L, dk]
        kf = expand_k_heads(kf, c.lin_v_heads).transpose(0, 1)
        vf = _up(v).transpose(0, 1)
        gf = g.transpose(0, 1).contiguous()
        bf = _up(beta).transpose(0, 1).contiguous()
        if tap is not None:
            tap("gdn_core_in", i, (qf, kf, vf, gf, bf))
        if self.gdn_core == "chunk":
            o, _ = gdn_chunk(qf, kf, vf, gf, bf, chunk=self.chunk)
        else:
            o, _ = gdn_recurrent(qf, kf, vf, gf, bf)
            o = o.to(qf.dtype)
        if tap is not None:
            tap("gdn_core_out", i, o)
        o = o.transpose(0, 1).to(x.dtype)                                   # [L, Hv, dv]
        y = gated_rms_norm(o, z, lw["norm_w"], c.eps)
        return F.linear(y.reshape(L, c.lin_v_heads * c.lin_v_dim), lw["w_out"])

    # ---------------------------------------------------------------- 전체

    @torch.inference_mode()
    def forward(self, ids: torch.Tensor, pad_mask: Optional[torch.Tensor] = None, neutral_pad: bool = True,
                tap: Optional[Callable] = None, inputs_embeds: Optional[torch.Tensor] = None) -> torch.Tensor:
        """ids [L] → last_hidden_state [L, D] (dtype). 위치는 0..L−1.

        inputs_embeds [L, D]를 주면 임베딩 대신 그것을 첫 잔차로 쓴다(ids는 무시, 층 단위 진단용)."""
        c = self.cfg
        if inputs_embeds is not None:
            L = inputs_embeds.shape[0]
        else:
            ids = torch.as_tensor(ids).reshape(-1)
            L = ids.shape[0]
        if pad_mask is not None:
            pad_mask = torch.as_tensor(pad_mask, dtype=torch.bool).reshape(-1)
            if pad_mask.shape[0] != L:
                raise ValueError("pad_mask length")
        cos, sin = rope_tables(L, c.rotary_dim, c.rope_theta)
        rope = (cos.to(self.dtype), sin.to(self.dtype))
        x = self.embed(ids) if inputs_embeds is None else inputs_embeds.to(self.residual_dtype)
        if tap is not None:
            tap("embed", -1, x)
        for i, lw in enumerate(self.layers):
            n = zc_rms_norm(x, lw["n1"], c.eps, self.dtype)
            if lw["type"] == "full_attention":
                y = self._attention(lw, n, i, rope, tap)
            else:
                y = self._gdn(lw, n, i, pad_mask, neutral_pad, tap)
            if tap is not None:
                tap("mixer_out", i, y)
            x = x + y.to(self.residual_dtype)
            if tap is not None:
                tap("mid", i, x)
            m = self._mlp(lw, zc_rms_norm(x, lw["n2"], c.eps, self.dtype), i, tap)
            if tap is not None:
                tap("mlp_out", i, m)
            x = x + m.to(self.residual_dtype)
            if tap is not None:
                tap("layer_out", i, x)
        out = zc_rms_norm(x, self.final_scale, c.eps, self.dtype)
        if tap is not None:
            tap("final", -1, out)
        return out

    __call__ = forward
