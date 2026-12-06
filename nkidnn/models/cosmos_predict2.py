"""Cosmos-Predict2 계열 DiT의 독립 PyTorch 구현(Anima Base 포함).

의존성은 torch뿐이다. 체크포인트 state dict를 접두사만 떼고 그대로 읽는다
(`load_state_dict(strict=True)`).

모듈 경계는 나중에 NKI 융합 커널로 바꿀 단위에 맞췄다.

- 블록 하나 = `SelfAttentionHalf` -> `CrossAttentionHalf` -> `FeedForwardHalf`.
  각 반쪽은 residual 스트림 x[B, L, D]를 받아 정규화, AdaLN 변조, 투영, 어텐션
  또는 MLP, 게이트, residual 덧셈까지 하고 새 x를 돌려준다.
- RoPE 표는 입력 값과 무관하므로 블록 루프 밖(`Rope3D`)에서 (T, H, W)별로 캐시한다.

토큰 순서는 (t, h, w) 행 우선이다. L = T' * H' * W' (패치 단위 격자).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "LLMAdapterConfig",
    "CosmosPredict2Config",
    "config_from_state_dict",
    "strip_state_dict_prefix",
    "build_model",
    "rope3d_axis_dims",
    "apply_rope_split_half",
    "Rope3D",
    "SelfAttentionHalf",
    "CrossAttentionHalf",
    "FeedForwardHalf",
    "DiTBlock",
    "FinalLayer",
    "LLMAdapter",
    "CosmosPredict2DiT",
]


# --------------------------------------------------------------------------- 설정


@dataclass(frozen=True)
class LLMAdapterConfig:
    """텍스트 인코더 hidden state를 DiT cross-attention 입력으로 바꾸는 어댑터 설정."""

    vocab_size: int
    source_dim: int  # 텍스트 인코더 hidden 크기 (어댑터 cross-attn의 K/V 입력)
    target_dim: int  # 토큰 임베딩 크기 = 어댑터 출력 크기
    model_dim: int  # 어댑터 내부 폭
    num_layers: int
    num_heads: int
    mlp_ratio: float = 4.0
    use_self_attn: bool = True
    layer_norm: bool = False  # True: LayerNorm(eps 1e-5, affine), False: RMSNorm
    rms_eps: float = 1e-6
    rope_theta: float = 10000.0
    pad_to_tokens: int = 512  # 출력 토큰이 이보다 적으면 뒤를 0으로 채운다

    def __post_init__(self):
        if self.model_dim % self.num_heads:
            raise ValueError("model_dim must be divisible by num_heads")
        if self.head_dim % 2:
            raise ValueError("adapter head_dim must be even for RoPE")

    @property
    def head_dim(self) -> int:
        return self.model_dim // self.num_heads

    @property
    def mlp_hidden(self) -> int:
        return int(self.model_dim * self.mlp_ratio)


@dataclass(frozen=True)
class CosmosPredict2Config:
    """DiT 본체 설정. 가중치에서 읽을 수 없는 값(패치 크기, RoPE 비율 등)은 기본값이나 인자로 준다."""

    model_channels: int  # hidden 크기 D
    num_blocks: int
    num_heads: int
    mlp_ratio: float
    in_channels: int  # latent 채널 (패딩 마스크 채널 제외)
    out_channels: int
    crossattn_emb_channels: int  # cross-attn K/V 입력 크기
    patch_spatial: int = 2
    patch_temporal: int = 1
    concat_padding_mask: bool = True  # 입력에 패딩 마스크 채널 하나를 붙인다
    use_adaln_lora: bool = True
    adaln_lora_dim: int = 256
    rope_h_extrapolation_ratio: float = 1.0
    rope_w_extrapolation_ratio: float = 1.0
    rope_t_extrapolation_ratio: float = 1.0
    rope_theta: float = 10000.0
    rope_fps_modulation: bool = False  # True면 시간축 위치를 fps로 늘이고 줄인다
    rope_base_fps: float = 24.0
    extra_per_block_abs_pos_emb: bool = False  # 학습된 축별 절대 위치 임베딩을 블록마다 더한다
    extra_pos_len_t: int = 0
    extra_pos_len_h: int = 0
    extra_pos_len_w: int = 0
    norm_eps: float = 1e-6
    timestep_max_period: float = 10000.0
    llm_adapter: Optional[LLMAdapterConfig] = None

    def __post_init__(self):
        if self.model_channels % self.num_heads:
            raise ValueError("model_channels must be divisible by num_heads")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for split-half RoPE")
        if self.extra_per_block_abs_pos_emb and min(
            self.extra_pos_len_t, self.extra_pos_len_h, self.extra_pos_len_w
        ) <= 0:
            raise ValueError("extra_pos_len_* must be set when extra_per_block_abs_pos_emb is on")

    @property
    def head_dim(self) -> int:
        return self.model_channels // self.num_heads

    @property
    def mlp_hidden(self) -> int:
        return int(self.model_channels * self.mlp_ratio)

    @property
    def patch_volume(self) -> int:
        return self.patch_spatial * self.patch_spatial * self.patch_temporal


# 공개된 Cosmos-Predict2 체크포인트의 RoPE NTK 비율 (h, w, t). 가중치에 들어 있지 않다.
# 키: (in_channels, model_channels). in_channels 17은 video2world(조건 마스크 채널 1개 추가).
_KNOWN_ROPE_EXTRAPOLATION = {
    (16, 2048): (4.0, 4.0, 1.0),
    (16, 5120): (4.0, 4.0, 1.0),
    (17, 2048): (3.0, 3.0, 1.0),
    (17, 5120): (2.0, 2.0, 5.0 / 6.0),
}

_PREFIX_PROBE = "x_embedder.proj.1.weight"


def strip_state_dict_prefix(state_dict: Mapping[str, torch.Tensor], prefix: Optional[str] = None) -> dict:
    """체크포인트 키의 접두사(예: "net.")를 뗀다. prefix가 None이면 찾아낸다."""
    if prefix is None:
        hits = [k[: -len(_PREFIX_PROBE)] for k in state_dict if k.endswith(_PREFIX_PROBE)]
        if len(hits) != 1:
            raise KeyError(f"cannot locate '{_PREFIX_PROBE}' uniquely in state dict")
        prefix = hits[0]
    if not prefix:
        return dict(state_dict)
    return {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}


def _count_indexed(keys, head: str) -> int:
    pat = re.compile(re.escape(head) + r"(\d+)\.")
    idx = {int(m.group(1)) for k in keys if (m := pat.match(k))}
    if idx and idx != set(range(len(idx))):
        raise ValueError(f"non-contiguous indices under '{head}': {sorted(idx)}")
    return len(idx)


def _adapter_config_from_state_dict(sd: Mapping[str, torch.Tensor], head: str = "llm_adapter.") -> Optional[LLMAdapterConfig]:
    if head + "embed.weight" not in sd:
        return None
    vocab, target_dim = sd[head + "embed.weight"].shape
    q_w = sd[head + "blocks.0.cross_attn.q_proj.weight"]  # [inner, model_dim]
    model_dim = q_w.shape[1]
    head_dim = sd[head + "blocks.0.cross_attn.q_norm.weight"].shape[0]
    return LLMAdapterConfig(
        vocab_size=vocab,
        source_dim=sd[head + "blocks.0.cross_attn.k_proj.weight"].shape[1],
        target_dim=target_dim,
        model_dim=model_dim,
        num_layers=_count_indexed(sd.keys(), head + "blocks."),
        num_heads=model_dim // head_dim,
        mlp_ratio=sd[head + "blocks.0.mlp.0.weight"].shape[0] / model_dim,
        use_self_attn=(head + "blocks.0.self_attn.q_proj.weight") in sd,
        layer_norm=(head + "blocks.0.norm_cross_attn.bias") in sd,
    )


def config_from_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    *,
    patch_spatial: int = 2,
    patch_temporal: int = 1,
    concat_padding_mask: bool = True,
    rope_extrapolation: Optional[tuple] = None,
    **overrides,
) -> CosmosPredict2Config:
    """접두사를 뗀 state dict에서 설정을 만든다.

    패치 크기와 패딩 마스크 채널 유무는 가중치 모양만으로 구분되지 않아 인자로 받는다.
    rope_extrapolation=(h, w, t)를 주지 않으면 공개 체크포인트 표에서 찾는다.
    overrides는 나머지 필드를 덮어쓴다.
    """
    sd = state_dict
    x_w = sd["x_embedder.proj.1.weight"]  # [D, C_in_total * 패치 부피]
    dim = x_w.shape[0]
    vol = patch_spatial * patch_spatial * patch_temporal
    if x_w.shape[1] % vol or sd["final_layer.linear.weight"].shape[0] % vol:
        raise ValueError("patch size does not match x_embedder/final_layer shapes")
    in_channels = x_w.shape[1] // vol - int(concat_padding_mask)
    head_dim = sd["blocks.0.self_attn.q_norm.weight"].shape[0]
    use_lora = "blocks.0.adaln_modulation_self_attn.2.weight" in sd
    lora_dim = sd["blocks.0.adaln_modulation_self_attn.1.weight"].shape[0] if use_lora else 0

    if rope_extrapolation is None:
        rope_extrapolation = _KNOWN_ROPE_EXTRAPOLATION.get((in_channels, dim))
        if rope_extrapolation is None and in_channels == 16:
            rope_extrapolation = (4.0, 4.0, 1.0)
        if rope_extrapolation is None:
            raise ValueError(
                f"unknown RoPE extrapolation for in_channels={in_channels}, model_channels={dim}; "
                "pass rope_extrapolation=(h, w, t)"
            )
    rh, rw, rt = rope_extrapolation

    extra = "extra_pos_embedder.pos_emb_h" in sd
    fields = dict(
        model_channels=dim,
        num_blocks=_count_indexed(sd.keys(), "blocks."),
        num_heads=dim // head_dim,
        mlp_ratio=sd["blocks.0.mlp.layer1.weight"].shape[0] / dim,
        in_channels=in_channels,
        out_channels=sd["final_layer.linear.weight"].shape[0] // vol,
        crossattn_emb_channels=sd["blocks.0.cross_attn.k_proj.weight"].shape[1],
        patch_spatial=patch_spatial,
        patch_temporal=patch_temporal,
        concat_padding_mask=concat_padding_mask,
        use_adaln_lora=use_lora,
        adaln_lora_dim=lora_dim,
        rope_h_extrapolation_ratio=float(rh),
        rope_w_extrapolation_ratio=float(rw),
        rope_t_extrapolation_ratio=float(rt),
        extra_per_block_abs_pos_emb=extra,
        extra_pos_len_t=sd["extra_pos_embedder.pos_emb_t"].shape[0] if extra else 0,
        extra_pos_len_h=sd["extra_pos_embedder.pos_emb_h"].shape[0] if extra else 0,
        extra_pos_len_w=sd["extra_pos_embedder.pos_emb_w"].shape[0] if extra else 0,
        llm_adapter=_adapter_config_from_state_dict(sd),
    )
    fields.update(overrides)
    return CosmosPredict2Config(**fields)


# --------------------------------------------------------------------------- RoPE


def rope3d_axis_dims(head_dim: int) -> tuple:
    """head_dim을 (t, h, w) 축에 나눈다. h, w는 head_dim//6*2씩, 나머지가 t."""
    dh = head_dim // 6 * 2
    return head_dim - 2 * dh, dh, dh


def apply_rope_split_half(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """split-half RoPE. 쌍 (i, i + Dh/2)를 각도 i로 회전한다.

    x: [B, L, H, Dh], rope: [2, L, Dh/2] (cos, sin). 표가 fp32면 계산도 fp32로 하고
    결과만 x의 dtype으로 되돌린다.
    """
    half = x.shape[-1] // 2
    cos = rope[0].unsqueeze(1)  # [L, 1, Dh/2], 헤드 축으로 브로드캐스트
    sin = rope[1].unsqueeze(1)
    x1 = x[..., :half]
    x2 = x[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat((y1, y2), dim=-1).to(x.dtype)


class Rope3D(nn.Module):
    """(t, h, w) 3D RoPE 표 생성기. 파라미터가 없고, (T, H, W, fps, device)별로 캐시한다.

    표의 주파수 축은 [t 축 Dt/2개, h 축 Dh/2개, w 축 Dw/2개] 순서다.
    축마다 theta에 NTK 배율 ratio^(d/(d-2))를 곱한다.
    """

    def __init__(self, head_dim: int, extrapolation: tuple, theta: float = 10000.0,
                 fps_modulation: bool = False, base_fps: float = 24.0):
        super().__init__()
        self.head_dim = head_dim
        self.dims = rope3d_axis_dims(head_dim)  # (t, h, w)
        rh, rw, rt = extrapolation
        self.ratios = (rt, rh, rw)  # dims와 같은 (t, h, w) 순서
        self.theta = theta
        self.fps_modulation = fps_modulation
        self.base_fps = base_fps
        self._cache: dict = {}

    def _axis_freqs(self, dim: int, ratio: float) -> torch.Tensor:
        base = self.theta * ratio ** (dim / (dim - 2))
        expo = torch.arange(0, dim, 2)[: dim // 2].float() / dim
        return 1.0 / (base ** expo)

    def table(self, T: int, H: int, W: int, fps: Optional[float] = None) -> torch.Tensor:
        """[2, T*H*W, head_dim/2] fp32 (cos, sin)를 CPU에서 만든다."""
        ft, fh, fw = (self._axis_freqs(d, r) for d, r in zip(self.dims, self.ratios))
        pos = torch.arange(max(T, H, W), dtype=torch.float32)
        pos_t = pos[:T]
        if fps is not None and self.fps_modulation:
            pos_t = pos_t / fps * self.base_fps
        at = torch.outer(pos_t, ft)[:, None, None, :].expand(T, H, W, -1)
        ah = torch.outer(pos[:H], fh)[None, :, None, :].expand(T, H, W, -1)
        aw = torch.outer(pos[:W], fw)[None, None, :, :].expand(T, H, W, -1)
        ang = torch.cat((at, ah, aw), dim=-1).reshape(T * H * W, self.head_dim // 2)
        return torch.stack((ang.cos(), ang.sin()))

    def forward(self, T: int, H: int, W: int, device=None, fps=None) -> torch.Tensor:
        if isinstance(fps, torch.Tensor):
            if fps.numel() > 1 and bool(fps.min() != fps.max()):
                raise ValueError("non-uniform fps is not supported")
            fps = float(fps.reshape(-1)[0])
        key = (T, H, W, fps if self.fps_modulation else None, str(torch.device(device or "cpu")))
        hit = self._cache.get(key)
        if hit is None:
            hit = self.table(T, H, W, fps).to(device)
            self._cache[key] = hit
        return hit

    def clear_cache(self):
        self._cache.clear()


class AxisPosEmbed(nn.Module):
    """학습된 축별 절대 위치 임베딩(t + h + w)을 RMS로 정규화한다. 일부 체크포인트만 쓴다."""

    def __init__(self, dim: int, len_t: int, len_h: int, len_w: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.pos_emb_t = nn.Parameter(torch.empty(len_t, dim))
        self.pos_emb_h = nn.Parameter(torch.empty(len_h, dim))
        self.pos_emb_w = nn.Parameter(torch.empty(len_w, dim))

    def forward(self, T: int, H: int, W: int, dtype: torch.dtype) -> torch.Tensor:
        """[1, T*H*W, D]."""
        e = (self.pos_emb_t[:T].to(dtype)[:, None, None, :]
             + self.pos_emb_h[:H].to(dtype)[None, :, None, :]
             + self.pos_emb_w[:W].to(dtype)[None, None, :, :])
        dim = e.shape[-1]
        # 마지막 축 L2 노름을 fp32로 구해 RMS로 바꾼 뒤 eps를 더해 나눈다
        rms = torch.linalg.vector_norm(e, dim=-1, keepdim=True, dtype=torch.float32) * math.sqrt(1.0 / dim) + self.eps
        return (e / rms.to(dtype)).reshape(1, T * H * W, dim)


# --------------------------------------------------------------------------- 블록의 세 반쪽


def _adaln_projection(dim: int, chunks: int, lora_dim: int) -> nn.Sequential:
    """SiLU 뒤 선형 투영. LoRA 모드는 dim -> lora_dim -> chunks*dim 두 단. bias 없음."""
    if lora_dim:
        return nn.Sequential(nn.SiLU(), nn.Linear(dim, lora_dim, bias=False),
                             nn.Linear(lora_dim, chunks * dim, bias=False))
    return nn.Sequential(nn.SiLU(), nn.Linear(dim, chunks * dim, bias=False))


def _by_frame(x: torch.Tensor, frames: int) -> torch.Tensor:
    """[B, L, D] -> [B, F, L/F, D]. 변조 텐서가 프레임별([B, F, D])일 때 브로드캐스트용."""
    B, L, D = x.shape
    return x.view(B, frames, L // frames, D)


class _ResidualHalf(nn.Module):
    """반쪽 블록 공통부: AdaLN 변조(shift, scale, gate)와 residual 갱신."""

    def __init__(self, dim: int, lora_dim: int, eps: float):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.adaln_modulation = _adaln_projection(dim, 3, lora_dim)

    def modulation(self, emb: torch.Tensor, adaln_lora: Optional[torch.Tensor]):
        """emb [B, F, D] -> (shift, scale, gate) 각 [B, F, D]. F는 1 또는 프레임 수."""
        m = self.adaln_modulation(emb)
        if adaln_lora is not None:
            m = m + adaln_lora
        return m.chunk(3, dim=-1)

    def normalize(self, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor,
                  compute_dtype: torch.dtype) -> torch.Tensor:
        """LayerNorm(affine 없음) * (1 + scale) + shift, 그다음 계산 dtype으로 바꾼다."""
        B, L, D = x.shape
        h = _by_frame(F.layer_norm(x, (D,), eps=self.eps), shift.shape[1])
        h = h * (1 + scale.unsqueeze(2)) + shift.unsqueeze(2)
        return h.view(B, L, D).to(compute_dtype)

    @staticmethod
    def gated_residual(x: torch.Tensor, gate: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """x + gate * y. residual dtype(x의 dtype)으로 계산한다."""
        frames = gate.shape[1]
        out = torch.addcmul(_by_frame(x, frames), gate.unsqueeze(2).to(x.dtype),
                            _by_frame(y, frames).to(x.dtype))
        return out.view(x.shape)


class SelfAttentionHalf(_ResidualHalf):
    """x -> x + gate * O(SDPA(rope(qnorm(Q)), rope(knorm(K)), V)).

    forward(x [B, L, D], emb [B, F, D], adaln_lora [B, F, 3D] | None, rope [2, L, Dh/2]) -> [B, L, D]
    """

    def __init__(self, dim: int, num_heads: int, lora_dim: int, eps: float):
        super().__init__(dim, lora_dim, eps)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        inner = num_heads * self.head_dim
        self.q_proj = nn.Linear(dim, inner, bias=False)
        self.k_proj = nn.Linear(dim, inner, bias=False)
        self.v_proj = nn.Linear(dim, inner, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=eps)
        self.output_proj = nn.Linear(inner, dim, bias=False)

    def forward(self, x, emb, adaln_lora, rope):
        shift, scale, gate = self.modulation(emb, adaln_lora)
        h = self.normalize(x, shift, scale, emb.dtype)
        B, L, _ = h.shape
        heads = (B, L, self.num_heads, self.head_dim)
        q = apply_rope_split_half(self.q_norm(self.q_proj(h).view(heads)), rope)
        k = apply_rope_split_half(self.k_norm(self.k_proj(h).view(heads)), rope)
        v = self.v_proj(h).view(heads)
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        o = self.output_proj(o.transpose(1, 2).reshape(B, L, -1))
        return self.gated_residual(x, gate, o)


class CrossAttentionHalf(_ResidualHalf):
    """x -> x + gate * O(SDPA(qnorm(Q(x)), knorm(K(ctx)), V(ctx))). RoPE 없음.

    forward(x [B, L, D], emb [B, F, D], adaln_lora [B, F, 3D] | None, context [B, N, Dc]) -> [B, L, D]
    K/V는 context에만 의존하므로 `context_kv`로 따로 구해 넘길 수 있다(kv=(k, v)).
    """

    def __init__(self, dim: int, context_dim: int, num_heads: int, lora_dim: int, eps: float):
        super().__init__(dim, lora_dim, eps)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        inner = num_heads * self.head_dim
        self.q_proj = nn.Linear(dim, inner, bias=False)
        self.k_proj = nn.Linear(context_dim, inner, bias=False)
        self.v_proj = nn.Linear(context_dim, inner, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=eps)
        self.output_proj = nn.Linear(inner, dim, bias=False)

    def context_kv(self, context: torch.Tensor):
        """context [B, N, Dc] -> (k, v) 각 [B, N, H, Dh]. k는 RMSNorm 적용 후."""
        B, N, _ = context.shape
        heads = (B, N, self.num_heads, self.head_dim)
        return self.k_norm(self.k_proj(context).view(heads)), self.v_proj(context).view(heads)

    def forward(self, x, emb, adaln_lora, context, kv=None):
        shift, scale, gate = self.modulation(emb, adaln_lora)
        h = self.normalize(x, shift, scale, emb.dtype)
        B, L, _ = h.shape
        q = self.q_norm(self.q_proj(h).view(B, L, self.num_heads, self.head_dim))
        k, v = kv if kv is not None else self.context_kv(context)
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        o = self.output_proj(o.transpose(1, 2).reshape(B, L, -1))
        return self.gated_residual(x, gate, o)


class FeedForwardHalf(_ResidualHalf):
    """x -> x + gate * W2(GELU(W1(h))). GELU는 erf 버전. bias 없음.

    forward(x [B, L, D], emb [B, F, D], adaln_lora [B, F, 3D] | None) -> [B, L, D]
    """

    def __init__(self, dim: int, hidden: int, lora_dim: int, eps: float):
        super().__init__(dim, lora_dim, eps)
        self.layer1 = nn.Linear(dim, hidden, bias=False)
        self.layer2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x, emb, adaln_lora):
        shift, scale, gate = self.modulation(emb, adaln_lora)
        h = self.normalize(x, shift, scale, emb.dtype)
        return self.gated_residual(x, gate, self.layer2(F.gelu(self.layer1(h))))


_HALF_NAMES = ("self_attn", "cross_attn", "mlp")


def _rename_keys(state_dict: dict, old_head: str, new_head: str):
    for key in [k for k in state_dict if k.startswith(old_head)]:
        state_dict[new_head + key[len(old_head):]] = state_dict.pop(key)


def _block_load_pre_hook(module, state_dict, prefix, *unused):
    # 체크포인트 이름 adaln_modulation_<half>.* -> 내부 이름 <half>.adaln_modulation.*
    for half in _HALF_NAMES:
        _rename_keys(state_dict, f"{prefix}adaln_modulation_{half}.", f"{prefix}{half}.adaln_modulation.")


def _block_state_dict_post_hook(module, state_dict, prefix, local_metadata):
    # state_dict()는 체크포인트 이름으로 내보낸다
    for half in _HALF_NAMES:
        _rename_keys(state_dict, f"{prefix}{half}.adaln_modulation.", f"{prefix}adaln_modulation_{half}.")


class DiTBlock(nn.Module):
    """세 반쪽을 차례로 적용한다. state dict 키는 체크포인트 이름과 같다(훅으로 변환)."""

    def __init__(self, cfg: CosmosPredict2Config):
        super().__init__()
        lora = cfg.adaln_lora_dim if cfg.use_adaln_lora else 0
        d = cfg.model_channels
        self.self_attn = SelfAttentionHalf(d, cfg.num_heads, lora, cfg.norm_eps)
        self.cross_attn = CrossAttentionHalf(d, cfg.crossattn_emb_channels, cfg.num_heads, lora, cfg.norm_eps)
        self.mlp = FeedForwardHalf(d, cfg.mlp_hidden, lora, cfg.norm_eps)
        self.register_load_state_dict_pre_hook(_block_load_pre_hook)
        self.register_state_dict_post_hook(_block_state_dict_post_hook)

    def forward(self, x, emb, adaln_lora, context, rope, extra_pos=None):
        if extra_pos is not None:
            x = x + extra_pos
        x = self.self_attn(x, emb, adaln_lora, rope)
        x = self.cross_attn(x, emb, adaln_lora, context)
        return self.mlp(x, emb, adaln_lora)


# --------------------------------------------------------------------------- 입출력 층


class _Patchify(nn.Module):
    """[B, C, T, H, W] -> [B, T', H', W', C*pt*p*p]. 특징 순서는 (c, pt, ph, pw), c가 가장 바깥."""

    def __init__(self, patch_spatial: int, patch_temporal: int):
        super().__init__()
        self.p = patch_spatial
        self.pt = patch_temporal

    def forward(self, x):
        B, C, T, H, W = x.shape
        p, pt = self.p, self.pt
        x = x.view(B, C, T // pt, pt, H // p, p, W // p, p)
        x = x.permute(0, 2, 4, 6, 1, 3, 5, 7)
        return x.reshape(B, T // pt, H // p, W // p, C * pt * p * p)


class PatchEmbed(nn.Module):
    def __init__(self, in_channels_total: int, dim: int, patch_spatial: int, patch_temporal: int):
        super().__init__()
        feat = in_channels_total * patch_spatial * patch_spatial * patch_temporal
        self.proj = nn.Sequential(_Patchify(patch_spatial, patch_temporal), nn.Linear(feat, dim, bias=False))

    def forward(self, x):
        return self.proj(x)  # [B, T', H', W', D]


class TimestepSinusoid(nn.Module):
    """timestep [B, F] -> [B, F, D] fp32. 앞 절반이 cos, 뒤 절반이 sin."""

    def __init__(self, dim: int, max_period: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_period = max_period

    def forward(self, t):
        half = self.dim // 2
        idx = torch.arange(half, dtype=torch.float32, device=t.device)
        freqs = torch.exp(-math.log(self.max_period) * idx / half)
        ang = t.reshape(-1, 1).float() * freqs.unsqueeze(0)
        return torch.cat((torch.cos(ang), torch.sin(ang)), dim=-1).view(*t.shape, self.dim)


class TimestepMLP(nn.Module):
    """LoRA 모드: (블록 변조 입력 = 사인 임베딩 그대로, LoRA 항 = MLP 출력 [.., 3D]).
    일반 모드: (블록 변조 입력 = MLP 출력 [.., D], None)."""

    def __init__(self, dim: int, use_adaln_lora: bool):
        super().__init__()
        self.use_adaln_lora = use_adaln_lora
        self.linear_1 = nn.Linear(dim, dim, bias=not use_adaln_lora)
        self.linear_2 = nn.Linear(dim, 3 * dim if use_adaln_lora else dim, bias=False)

    def forward(self, s):
        h = self.linear_2(F.silu(self.linear_1(s)))
        if self.use_adaln_lora:
            return s, h
        return h, None


class FinalLayer(nn.Module):
    """LayerNorm(affine 없음) -> (shift, scale) 변조 -> 출력 선형층. LoRA 항은 앞 2D만 쓴다."""

    def __init__(self, dim: int, out_features: int, lora_dim: int, eps: float):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.adaln_modulation = _adaln_projection(dim, 2, lora_dim)
        self.linear = nn.Linear(dim, out_features, bias=False)

    def forward(self, x, emb, adaln_lora):
        m = self.adaln_modulation(emb)
        if adaln_lora is not None:
            m = m + adaln_lora[..., : 2 * self.dim]
        shift, scale = m.chunk(2, dim=-1)
        B, L, D = x.shape
        h = _by_frame(F.layer_norm(x, (D,), eps=self.eps), shift.shape[1])
        h = h * (1 + scale.unsqueeze(2)) + shift.unsqueeze(2)
        return self.linear(h.view(B, L, D))


# --------------------------------------------------------------------------- LLM 어댑터


def _rotate_pairs(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [B, H, N, Dh], cos/sin [N, Dh/2] (x와 같은 dtype). split-half 회전."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


def _bool_mask(mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if mask is None:
        return None
    mask = mask.to(torch.bool)
    return mask[:, None, None, :] if mask.ndim == 2 else mask


class AdapterAttention(nn.Module):
    """q/k에 head별 RMSNorm 뒤 RoPE. q는 query 위치, k는 key 쪽 위치로 회전한다."""

    def __init__(self, query_dim: int, context_dim: int, num_heads: int, head_dim: int, eps: float):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        inner = num_heads * head_dim
        self.q_proj = nn.Linear(query_dim, inner, bias=False)
        self.q_norm = nn.RMSNorm(head_dim, eps=eps)
        self.k_proj = nn.Linear(context_dim, inner, bias=False)
        self.k_norm = nn.RMSNorm(head_dim, eps=eps)
        self.v_proj = nn.Linear(context_dim, inner, bias=False)
        self.o_proj = nn.Linear(inner, query_dim, bias=False)

    def forward(self, x, context, rope_q, rope_k, mask=None):
        B, Nq, _ = x.shape
        Nk = context.shape[1]
        q = self.q_norm(self.q_proj(x).view(B, Nq, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(context).view(B, Nk, self.num_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(context).view(B, Nk, self.num_heads, self.head_dim).transpose(1, 2)
        q = _rotate_pairs(q, *rope_q)
        k = _rotate_pairs(k, *rope_k)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o_proj(o.transpose(1, 2).reshape(B, Nq, -1))


class AdapterBlock(nn.Module):
    def __init__(self, cfg: LLMAdapterConfig):
        super().__init__()
        d = cfg.model_dim

        def norm():
            return nn.LayerNorm(d) if cfg.layer_norm else nn.RMSNorm(d, eps=cfg.rms_eps)

        self.use_self_attn = cfg.use_self_attn
        if cfg.use_self_attn:
            self.norm_self_attn = norm()
            self.self_attn = AdapterAttention(d, d, cfg.num_heads, cfg.head_dim, cfg.rms_eps)
        self.norm_cross_attn = norm()
        self.cross_attn = AdapterAttention(d, cfg.source_dim, cfg.num_heads, cfg.head_dim, cfg.rms_eps)
        self.norm_mlp = norm()
        self.mlp = nn.Sequential(nn.Linear(d, cfg.mlp_hidden), nn.GELU(), nn.Linear(cfg.mlp_hidden, d))

    def forward(self, x, source, rope_t, rope_s, target_mask=None, source_mask=None):
        if self.use_self_attn:
            h = self.norm_self_attn(x)
            x = x + self.self_attn(h, h, rope_t, rope_t, target_mask)
        x = x + self.cross_attn(self.norm_cross_attn(x), source, rope_t, rope_s, source_mask)
        return x + self.mlp(self.norm_mlp(x))


class LLMAdapter(nn.Module):
    """토큰 id 임베딩을 query로, 텍스트 인코더 hidden state를 key/value로 쓰는 작은 트랜스포머."""

    def __init__(self, cfg: LLMAdapterConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.target_dim)
        if cfg.model_dim != cfg.target_dim:
            self.in_proj = nn.Linear(cfg.target_dim, cfg.model_dim)
        else:
            self.in_proj = nn.Identity()
        self.blocks = nn.ModuleList(AdapterBlock(cfg) for _ in range(cfg.num_layers))
        self.out_proj = nn.Linear(cfg.model_dim, cfg.target_dim)
        self.norm = nn.RMSNorm(cfg.target_dim, eps=cfg.rms_eps)
        self._rope_cache: dict = {}

    def rope(self, n: int, device, dtype):
        """위치 0..n-1의 (cos, sin) [n, Dh/2]. fp32로 만든 뒤 dtype으로 바꾼다."""
        key = (n, str(device), dtype)
        hit = self._rope_cache.get(key)
        if hit is None:
            hd = self.cfg.head_dim
            inv = 1.0 / (self.cfg.rope_theta ** (torch.arange(0, hd, 2, dtype=torch.int64).float() / hd))
            ang = torch.outer(torch.arange(n, dtype=torch.float32), inv)
            hit = (ang.cos().to(device, dtype), ang.sin().to(device, dtype))
            self._rope_cache[key] = hit
        return hit

    def forward(self, source, ids, target_mask=None, source_mask=None):
        """source [B, Ns, source_dim], ids [B, Nt] int -> [B, Nt, target_dim]."""
        x = self.in_proj(self.embed(ids).to(source.dtype))
        rope_t = self.rope(x.shape[1], x.device, x.dtype)
        rope_s = self.rope(source.shape[1], x.device, x.dtype)
        tm, sm = _bool_mask(target_mask), _bool_mask(source_mask)
        for blk in self.blocks:
            x = blk(x, source, rope_t, rope_s, tm, sm)
        return self.norm(self.out_proj(x))


# --------------------------------------------------------------------------- 전체 모델


class CosmosPredict2DiT(nn.Module):
    """forward(x [B, C, T, H, W], timesteps [B] 또는 [B, F], context [B, N, Dc]) -> [B, C_out, T, H, W].

    t5xxl_ids를 주면 context를 LLM 어댑터의 입력(텍스트 인코더 hidden state)으로 보고
    어댑터 출력을 cross-attention 입력으로 쓴다.
    """

    def __init__(self, cfg: CosmosPredict2Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.model_channels
        lora = cfg.adaln_lora_dim if cfg.use_adaln_lora else 0
        in_total = cfg.in_channels + int(cfg.concat_padding_mask)
        self.x_embedder = PatchEmbed(in_total, d, cfg.patch_spatial, cfg.patch_temporal)
        self.t_embedder = nn.ModuleList([TimestepSinusoid(d, cfg.timestep_max_period),
                                         TimestepMLP(d, cfg.use_adaln_lora)])
        self.t_embedding_norm = nn.RMSNorm(d, eps=cfg.norm_eps)
        self.pos_embedder = Rope3D(
            cfg.head_dim,
            (cfg.rope_h_extrapolation_ratio, cfg.rope_w_extrapolation_ratio, cfg.rope_t_extrapolation_ratio),
            theta=cfg.rope_theta, fps_modulation=cfg.rope_fps_modulation, base_fps=cfg.rope_base_fps,
        )
        if cfg.extra_per_block_abs_pos_emb:
            self.extra_pos_embedder = AxisPosEmbed(d, cfg.extra_pos_len_t, cfg.extra_pos_len_h,
                                                   cfg.extra_pos_len_w, eps=1e-6)
        self.blocks = nn.ModuleList(DiTBlock(cfg) for _ in range(cfg.num_blocks))
        self.final_layer = FinalLayer(d, cfg.patch_volume * cfg.out_channels, lora, cfg.norm_eps)
        if cfg.llm_adapter is not None:
            self.llm_adapter = LLMAdapter(cfg.llm_adapter)

    @property
    def dtype(self) -> torch.dtype:
        return self.x_embedder.proj[1].weight.dtype

    # ---- 블록 루프 밖의 준비 단계

    def encode_context(self, text_embeds, ids, weights=None):
        """LLM 어댑터 경로. 출력이 pad_to_tokens보다 짧으면 0 토큰으로 채운다(마스크 없이 어텐션에 들어간다)."""
        out = self.llm_adapter(text_embeds.to(self.dtype), ids)
        if weights is not None:
            weights = weights.to(out.dtype)
            out = out * (weights.unsqueeze(-1) if weights.ndim == 2 else weights)
        short = self.cfg.llm_adapter.pad_to_tokens - out.shape[1]
        if short > 0:
            out = F.pad(out, (0, 0, 0, short))
        return out

    def embed_input(self, x, padding_mask=None):
        """[B, C, T, H, W] -> (토큰 [B, L, D], 격자 (T', H', W'))."""
        p, pt = self.cfg.patch_spatial, self.cfg.patch_temporal
        pad = ((-x.shape[4]) % p, (-x.shape[3]) % p, (-x.shape[2]) % pt)
        if any(pad):
            # 패치 크기의 배수가 아니면 원형으로 채운다
            x = F.pad(x, (0, pad[0], 0, pad[1], 0, pad[2]), mode="circular")
        B, _, T, H, W = x.shape
        if self.cfg.concat_padding_mask:
            if padding_mask is None:
                mask = x.new_zeros(B, 1, T, H, W)
            else:
                mask = F.interpolate(padding_mask.to(x.dtype), size=(H, W), mode="nearest")
                mask = mask.unsqueeze(2).expand(B, 1, T, H, W)
            x = torch.cat((x, mask), dim=1)
        tok = self.x_embedder(x)
        grid = tuple(tok.shape[1:4])
        return tok.reshape(B, -1, tok.shape[-1]), grid

    def embed_timestep(self, timesteps, dtype):
        """-> (블록 변조 입력 [B, F, D], AdaLN-LoRA 항 [B, F, 3D] 또는 None)."""
        if timesteps.ndim == 1:
            timesteps = timesteps.unsqueeze(1)
        emb, lora = self.t_embedder[1](self.t_embedder[0](timesteps).to(dtype))
        return self.t_embedding_norm(emb), lora

    def unpatchify(self, y, grid):
        """[B, L, p*p*pt*C] (특징 순서 ph, pw, pt, c) -> [B, C, T'*pt, H'*p, W'*p]."""
        p, pt, c = self.cfg.patch_spatial, self.cfg.patch_temporal, self.cfg.out_channels
        T, H, W = grid
        B = y.shape[0]
        y = y.view(B, T, H, W, p, p, pt, c).permute(0, 7, 1, 6, 2, 4, 3, 5)
        return y.reshape(B, c, T * pt, H * p, W * p)

    # ---- 본체

    def forward(self, x, timesteps, context, fps=None, padding_mask=None, t5xxl_ids=None, t5xxl_weights=None):
        dtype = self.dtype
        T0, H0, W0 = x.shape[2:]
        if t5xxl_ids is not None:
            context = self.encode_context(context, t5xxl_ids, t5xxl_weights)
        context = context.to(dtype)

        tokens, grid = self.embed_input(x.to(dtype), padding_mask)
        rope = self.pos_embedder(*grid, device=tokens.device, fps=fps)
        extra = self.extra_pos_embedder(*grid, dtype) if self.cfg.extra_per_block_abs_pos_emb else None
        emb, lora = self.embed_timestep(timesteps, dtype)
        if emb.shape[1] not in (1, grid[0]):
            raise ValueError(f"timesteps carry {emb.shape[1]} frames but latent has {grid[0]}")

        # fp16이면 residual 스트림만 fp32로 둔다(값이 커서 fp16 범위를 넘는다)
        if tokens.dtype == torch.float16:
            tokens = tokens.float()
        for blk in self.blocks:
            tokens = blk(tokens, emb, lora, context, rope, extra)

        y = self.final_layer(tokens.to(dtype), emb, lora)
        return self.unpatchify(y, grid)[:, :, :T0, :H0, :W0]


def build_model(state_dict: Mapping[str, torch.Tensor], *, dtype: Optional[torch.dtype] = None,
                device=None, **config_kwargs) -> CosmosPredict2DiT:
    """체크포인트 state dict(접두사 유무 무관)로 모델을 만들고 strict 로드한다.

    meta 장치에서 만든 뒤 텐서를 그대로 붙이므로(assign) 초기화 비용이 없다.
    config_kwargs는 config_from_state_dict로 넘어간다.
    """
    sd = strip_state_dict_prefix(state_dict)
    cfg = config_from_state_dict(sd, **config_kwargs)
    with torch.device("meta"):
        model = CosmosPredict2DiT(cfg)
    model.load_state_dict(sd, strict=True, assign=True)
    if dtype is not None or device is not None:
        model = model.to(device=device, dtype=dtype)
    return model.eval()
