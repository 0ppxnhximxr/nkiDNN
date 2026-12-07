"""MOSS-Image DiT의 독립 PyTorch 구현(우리 기준 구현).

의존성은 torch뿐이다(safetensors는 체크포인트를 파일에서 직접 읽을 때만). 가중치는 공식 체크포인트
이름 그대로 읽는다(`load_official_state_dict`). 공식 구현(HF `OpenMOSS-Team/MOSS-Image-Base`의
`pipeline_moss_image.py`, `MOSSImageTransformer`)과 같은 계산을 우리 모듈 경계로 다시 썼다.

모듈 경계는 나중에 NKI 융합 커널로 바꿀 단위다.

- 결합 블록 = `JointAttentionHalf` -> `GluFeedForwardHalf`. 두 반쪽 모두
  `h = RMSNorm(x)·(1 + scale) + shift`, `x = x + gate·f(h)`이고, (shift, scale, gate)는 42개 블록이
  함께 쓰는 변조 6벡터(`SharedModulation`)에서 온다.
- 텍스트 경로 = 선형층(4096 -> D, bias) -> 텍스트 블록 2개(`TextBlock`: 변조·gate 없음, 모든 선형층에
  bias, 합친 qkv, 따로 저장된 up/gate). 타임스텝과 무관해 프롬프트당 한 번만 계산하면 된다.
- RoPE는 4축 (r, f, h, w) × 축당 head_dim/8 밴드, split-half 짝(i, i + head_dim/2)이다.
  이미지 토큰의 f 좌표는 그 샘플의 실제 텍스트 길이 L이다. r축(짝 [0, 16))은 늘 회전이 없다.
- 시퀀스는 [이미지 H·W | 텍스트 L]이다. 샘플마다 따로 돌고(마스크로 텍스트 패딩을 잘라 실제 길이로),
  마지막 층은 이미지 토큰만 쓴다.

정밀도는 가중치 dtype을 따르고, 공식 구현과 같은 자리에서 dtype을 바꾼다(그래서 FP32에서도
BF16에서도 같은 연산 순서다):

- 타임스텝 사인 임베딩은 float64 -> float32, 그다음 가중치 dtype으로 MLP. MLP 출력은 float32로 받고
  변조 선형층에는 가중치 dtype으로 넣는다(변조 벡터는 가중치 dtype).
- RMSNorm은 통계를 float32로 하고 결과를 입력 dtype으로 반올림한 뒤 가중치를 곱한다.
- RoPE 주파수는 CPU float32로 만들고(체크포인트의 `rope.bands`는 쓰지 않는다), 위상·sin·cos는
  float32, 표는 활성값 dtype으로 바꿔 쓴다. 회전도 활성값 dtype의 원소 연산이다.
- 나머지(잔차, 변조 곱, 선형층, q/k 정규화 출력, SDPA, SiTU, gate 곱)는 가중치 dtype이다.

공식과의 대조: `scripts/remote/moss_model_equiv.py`. 샘플러: `moss_schedule`, `sample_euler_cfg`
(공식 `MOSSImageScheduler` + diffusers `FlowMatchEulerDiscreteScheduler.step`과 같은 계산,
`scripts/remote/moss_sampler_check.py`).

K2 트랙(어텐션 점수 범위)용 관측 지점: 블록마다 `attn.q_tap`, `attn.k_tap`(nn.Identity)이
SDPA에 들어가는 q, k [B, heads, N, head_dim](정규화·RoPE 뒤)를 받는다. forward hook을 걸어 읽는다.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "MossImageConfig",
    "config_from_state_dict",
    "official_to_ours",
    "ours_to_official",
    "load_official_checkpoint",
    "build_model",
    "RMSNorm",
    "situ",
    "rope_bands",
    "rope_coordinates",
    "rope_table",
    "apply_rope_split_half",
    "SharedModulation",
    "JointAttentionHalf",
    "GluFeedForwardHalf",
    "JointBlock",
    "TextBlock",
    "TextPath",
    "FinalLayer",
    "MossImageDiT",
    "moss_sigmas",
    "moss_schedule",
    "sample_euler_cfg",
]


# --------------------------------------------------------------------------- 설정


@dataclass(frozen=True)
class MossImageConfig:
    dim: int = 3072
    ffn_dim: int = 8192
    num_heads: int = 24
    num_layers: int = 42
    text_dim: int = 4096
    text_blocks: int = 2
    freq_dim: int = 256
    latent_channels: int = 128
    rope_base: float = 10000.0
    timestep_base: float = 10000.0
    norm_eps: float = 1e-6
    situ_gate_beta: float = 4.0     # SiTU의 β_g (가중치가 아니라 상수)
    situ_hidden_beta: float = 25.0  # SiTU의 β_u

    def __post_init__(self):
        if self.dim % self.num_heads:
            raise ValueError("dim must be divisible by num_heads")
        if self.head_dim % 8:
            raise ValueError("head_dim must be divisible by 8 (4 RoPE axes x split-half pairs)")
        if self.freq_dim % 2:
            raise ValueError("freq_dim must be even")

    @property
    def head_dim(self) -> int:
        return self.dim // self.num_heads

    @property
    def rope_bands_per_axis(self) -> int:
        return self.head_dim // 8


def _count_indexed(keys, head: str) -> int:
    pat = re.compile(re.escape(head) + r"(\d+)\.")
    idx = {int(m.group(1)) for k in keys if (m := pat.match(k))}
    if idx and idx != set(range(len(idx))):
        raise ValueError(f"non-contiguous indices under '{head}': {sorted(idx)}")
    return len(idx)


def config_from_state_dict(sd: Mapping[str, torch.Tensor], **overrides) -> MossImageConfig:
    """공식 이름의 state dict에서 설정을 만든다. 상수(RoPE·타임스텝 base, eps, SiTU β)는 기본값이다."""
    dim, latent = sd["video_embedder.weight"].shape
    head_dim = sd["layers.0.q_norm.weight"].shape[0]
    fields = dict(
        dim=dim,
        ffn_dim=sd["layers.0.proj.ffn_up_gate.weight"].shape[0] // 2,
        num_heads=dim // head_dim,
        num_layers=_count_indexed(sd.keys(), "layers."),
        text_dim=sd["text_embedder.proj.weight"].shape[1],
        text_blocks=_count_indexed(sd.keys(), "text_embedder.blocks."),
        freq_dim=sd["time_embedding.0.weight"].shape[1],
        latent_channels=latent,
    )
    fields.update(overrides)
    return MossImageConfig(**fields)


# --------------------------------------------------------------------------- 체크포인트 이름 대응

# (공식 이름, 우리 이름). 정규식 그룹 \1은 블록 번호.
_NAME_MAP = (
    (r"video_embedder\.(weight|bias)", r"patch_embed.\1"),
    (r"text_embedder\.proj\.(weight|bias)", r"text.proj.\1"),
    (r"text_embedder\.blocks\.(\d+)\.norm1\.weight", r"text.blocks.\1.attn.norm.weight"),
    (r"text_embedder\.blocks\.(\d+)\.qkv\.(weight|bias)", r"text.blocks.\1.attn.qkv.\2"),
    (r"text_embedder\.blocks\.(\d+)\.q_norm\.weight", r"text.blocks.\1.attn.q_norm.weight"),
    (r"text_embedder\.blocks\.(\d+)\.k_norm\.weight", r"text.blocks.\1.attn.k_norm.weight"),
    (r"text_embedder\.blocks\.(\d+)\.proj\.(weight|bias)", r"text.blocks.\1.attn.out.\2"),
    (r"text_embedder\.blocks\.(\d+)\.norm2\.weight", r"text.blocks.\1.ffn.norm.weight"),
    (r"text_embedder\.blocks\.(\d+)\.ffn_(up|gate|down)\.(weight|bias)", r"text.blocks.\1.ffn.\2.\3"),
    (r"time_embedding\.0\.(weight|bias)", r"modulation.time_in.\1"),
    (r"time_embedding\.2\.(weight|bias)", r"modulation.time_out.\1"),
    (r"shared_block_modulation\.(weight|bias)", r"modulation.block.\1"),
    (r"video_head_modulation\.(weight|bias)", r"modulation.final.\1"),
    (r"layers\.(\d+)\.norm1\.weight", r"blocks.\1.attn.norm.weight"),
    (r"layers\.(\d+)\.q_norm\.weight", r"blocks.\1.attn.q_norm.weight"),
    (r"layers\.(\d+)\.k_norm\.weight", r"blocks.\1.attn.k_norm.weight"),
    (r"layers\.(\d+)\.proj\.(q|k|v|o)\.weight", r"blocks.\1.attn.\2.weight"),
    (r"layers\.(\d+)\.norm2\.weight", r"blocks.\1.ffn.norm.weight"),
    (r"layers\.(\d+)\.proj\.ffn_up_gate\.weight", r"blocks.\1.ffn.up_gate.weight"),
    (r"layers\.(\d+)\.proj\.ffn_down\.weight", r"blocks.\1.ffn.down.weight"),
    (r"final_norm_video\.weight", r"final.norm.weight"),
    (r"final_linear_video\.weight", r"final.linear.weight"),
)
_DERIVED_KEYS = ("rope.bands",)  # 공식 구현도 무시하고 다시 만드는 상수


def _inverse(pattern: str, template: str):
    """(공식 정규식, 우리 틀) -> (우리 정규식, 공식 틀)."""
    groups = []

    def grp(m):
        groups.append(m.group(0))
        return f"\\{len(groups)}"

    # 공식 쪽 그룹을 차례대로 번호로 바꾼 틀
    off_template = re.sub(r"\([^)]*\)", grp, pattern).replace("\\.", ".")
    ours_pattern = re.escape(template)
    for i, g in enumerate(groups, 1):
        ours_pattern = ours_pattern.replace(re.escape(f"\\{i}"), g)
    return ours_pattern, off_template


_NAME_MAP_INV = tuple(_inverse(p, t) for p, t in _NAME_MAP)


def _rename(key: str, table) -> Optional[str]:
    for pat, tmpl in table:
        m = re.fullmatch(pat, key)
        if m:
            return m.expand(tmpl)
    return None


def official_to_ours(sd: Mapping[str, torch.Tensor]) -> dict:
    """공식 이름 -> 우리 이름. 모르는 키가 있으면 KeyError(조용히 버리지 않는다)."""
    out, unknown = {}, []
    for k, v in sd.items():
        if k in _DERIVED_KEYS:
            continue
        nk = _rename(k, _NAME_MAP)
        if nk is None:
            unknown.append(k)
        else:
            out[nk] = v
    if unknown:
        raise KeyError(f"unknown checkpoint keys: {unknown[:8]}{' ...' if len(unknown) > 8 else ''}")
    return out


def ours_to_official(sd: Mapping[str, torch.Tensor]) -> dict:
    out, unknown = {}, []
    for k, v in sd.items():
        nk = _rename(k, _NAME_MAP_INV)
        if nk is None:
            unknown.append(k)
        else:
            out[nk] = v
    if unknown:
        raise KeyError(f"unknown model keys: {unknown[:8]}")
    return out


def load_official_checkpoint(transformer_dir, dtype: Optional[torch.dtype] = None) -> dict:
    """공식 `transformer/` 폴더(샤드 safetensors + index)를 공식 이름의 state dict로 읽는다(CPU)."""
    from safetensors.torch import load_file
    d = Path(transformer_dir)
    index = d / "diffusion_pytorch_model.safetensors.index.json"
    files = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() \
        else ["diffusion_pytorch_model.safetensors"]
    sd = {}
    for f in files:
        sd.update(load_file(str(d / f)))
    if dtype is not None:
        sd = {k: (v if k in _DERIVED_KEYS else v.to(dtype)) for k, v in sd.items()}
    return sd


# --------------------------------------------------------------------------- 공통 연산


class RMSNorm(nn.Module):
    """y = (x·rsqrt(mean(x²) + eps))를 입력 dtype으로 반올림한 뒤 · weight. 통계는 float32."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight


def situ(hidden: torch.Tensor, gate: torch.Tensor, gate_beta: float = 4.0, hidden_beta: float = 25.0):
    """SiTU(u, g) = β_g·tanh(g/β_g)·σ(g) · β_u·tanh(u/β_u). 원소 연산마다 입력 dtype으로 반올림된다."""
    g = gate_beta * torch.tanh(gate / gate_beta) * torch.sigmoid(gate)
    u = hidden_beta * torch.tanh(hidden / hidden_beta)
    return g * u


class Tap(nn.Identity):
    """관측 지점. 값을 바꾸지 않는다(forward hook을 걸어 읽는다)."""


# --------------------------------------------------------------------------- RoPE


def rope_bands(head_dim: int, base: float) -> torch.Tensor:
    """축당 밴드 주파수 [head_dim/8] float32. 학습 코드처럼 CPU float32로 만든다."""
    n = head_dim // 8
    exponent = torch.arange(n, dtype=torch.float32) / n
    return 1 / (base ** exponent)


def rope_coordinates(height: int, width: int, text_length: int, device=None) -> torch.Tensor:
    """토큰별 (r, f, h, w) 좌표 [H·W + L, 4] float32.

    이미지 토큰: r = 0, f = L(실제 텍스트 길이), h = 행 − (H−1)/2, w = 열 − (W−1)/2.
    텍스트 토큰 j: r = 0, f = j, h = w = 0.
    """
    rows = torch.arange(height, device=device, dtype=torch.float32)
    cols = torch.arange(width, device=device, dtype=torch.float32)
    img = torch.zeros(height, width, 4, device=device, dtype=torch.float32)
    img[..., 1] = float(text_length)
    img[..., 2] = (rows - (height - 1) / 2)[:, None]
    img[..., 3] = (cols - (width - 1) / 2)[None, :]
    txt = torch.zeros(text_length, 4, device=device, dtype=torch.float32)
    txt[:, 1] = torch.arange(text_length, device=device, dtype=torch.float32)
    return torch.cat((img.reshape(height * width, 4), txt), 0)


def rope_table(height: int, width: int, text_length: int, head_dim: int, base: float, device=None):
    """split-half RoPE 표 (cos, sin), 각 [H·W + L, head_dim/2] float32.

    짝 i(0 <= i < head_dim/2)의 각도 = 좌표[i // B] × 밴드[i % B], B = head_dim/8(축 우선).
    위상과 sin·cos는 device에서 계산한다(공식 구현도 입력 장치에서 한다).
    """
    bands = rope_bands(head_dim, base).to(device)
    angles = (rope_coordinates(height, width, text_length, device)[:, :, None] * bands).flatten(1)
    return angles.cos(), angles.sin()


def apply_rope_split_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [B, N, heads, Dh]의 짝 (i, i + Dh/2)를 회전한다. cos, sin [N, Dh/2]는 x와 같은 dtype이어야 한다.

    y_i = x_i·cos_i − x_{i+Dh/2}·sin_i,  y_{i+Dh/2} = x_{i+Dh/2}·cos_i + x_i·sin_i (원소 연산마다 반올림).
    """
    half = x.shape[-1] // 2
    c = cos[:, None, :]
    s = sin[:, None, :]
    a, b = x[..., :half], x[..., half:]
    return torch.cat((a * c - b * s, b * c + a * s), -1)


# --------------------------------------------------------------------------- 변조


class SharedModulation(nn.Module):
    """타임스텝 -> (블록 변조 [B, 6, D], 마지막 층 변조 [B, 2, D]).

    블록 6벡터 순서는 (shift_a, scale_a, gate_a, shift_f, scale_f, gate_f), 마지막 층은 (shift, scale).
    time MLP(Linear -> SiLU -> Linear) 뒤 변조 선형층에는 SiLU가 없다.
    """

    def __init__(self, cfg: MossImageConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        self.time_in = nn.Linear(cfg.freq_dim, d)
        self.time_out = nn.Linear(d, d)
        self.block = nn.Linear(d, 6 * d)
        self.final = nn.Linear(d, 2 * d)

    def sinusoid(self, times: torch.Tensor) -> torch.Tensor:
        """times [B] -> [B, freq_dim] float32. float64로 계산하고 [cos, sin] 순서."""
        half = self.cfg.freq_dim // 2
        freq = self.cfg.timestep_base ** (-torch.arange(half, device=times.device, dtype=torch.float64) / half)
        phase = times.double()[:, None] * freq
        return torch.cat((phase.cos(), phase.sin()), -1).float()

    def forward(self, timestep, batch: int, device=None):
        times = torch.as_tensor(timestep, device=device, dtype=torch.float32).reshape(-1).expand(batch)
        emb = self.sinusoid(times)
        h = self.time_out(F.silu(self.time_in(emb.to(self.time_in.weight.dtype)))).float()
        block = self.block(h.to(self.block.weight.dtype)).view(batch, 6, -1)
        final = self.final(h.to(self.final.weight.dtype)).view(batch, 2, -1)
        return block, final


# --------------------------------------------------------------------------- 결합 블록의 두 반쪽


def _sdpa_heads(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    """[B, N, heads, Dh] 셋 -> SDPA -> [B, N, heads·Dh]. q, k는 v의 dtype으로 맞춘다."""
    o = F.scaled_dot_product_attention(q.transpose(1, 2).to(v.dtype), k.transpose(1, 2).to(v.dtype),
                                       v.transpose(1, 2))
    return o.transpose(1, 2).flatten(2)


class JointAttentionHalf(nn.Module):
    """x -> x + gate_a · W_o SDPA(RoPE(qnorm(W_q h)), RoPE(knorm(W_k h)), W_v h),
    h = RMSNorm(x)·(1 + scale_a) + shift_a. 선형층에 bias가 없다. 이미지·텍스트 토큰을 같이 다룬다.

    forward(x [1, N, D], cos, sin [N, Dh/2](활성값 dtype), shift, scale, gate [1, 1, D]) -> [1, N, D]
    """

    def __init__(self, dim: int, num_heads: int, eps: float):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm = RMSNorm(dim, eps)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps)
        self.k_norm = RMSNorm(self.head_dim, eps)
        self.q_tap = Tap()
        self.k_tap = Tap()

    def qkv(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """정규화·RoPE 뒤 q, k와 v, 각 [B, N, heads, Dh]."""
        B, N, _ = h.shape
        heads = (B, N, self.num_heads, self.head_dim)
        q = apply_rope_split_half(self.q_norm(self.q(h).view(heads)), cos, sin)
        k = apply_rope_split_half(self.k_norm(self.k(h).view(heads)), cos, sin)
        v = self.v(h).view(heads)
        return q, k, v

    def forward(self, x, cos, sin, shift, scale, gate):
        h = (self.norm(x) * (1 + scale) + shift).to(self.q.weight.dtype)
        q, k, v = self.qkv(h, cos, sin)
        o = _sdpa_heads(self.q_tap(q), self.k_tap(k), v)
        return x + self.o(o) * gate


class GluFeedForwardHalf(nn.Module):
    """x -> x + gate_f · W_down SiTU(u, g), [u | g] = W_ug h, h = RMSNorm(x)·(1 + scale_f) + shift_f.

    W_ug [2·hidden, D]의 출력 앞 절반이 u(hidden), 뒤 절반이 g(gate)다. bias 없음.
    """

    def __init__(self, dim: int, hidden: int, eps: float, gate_beta: float, hidden_beta: float):
        super().__init__()
        self.gate_beta = gate_beta
        self.hidden_beta = hidden_beta
        self.norm = RMSNorm(dim, eps)
        self.up_gate = nn.Linear(dim, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x, shift, scale, gate):
        h = self.norm(x) * (1 + scale) + shift
        u, g = self.up_gate(h.to(self.up_gate.weight.dtype)).chunk(2, -1)
        return x + self.down(situ(u, g, self.gate_beta, self.hidden_beta)) * gate


class JointBlock(nn.Module):
    """결합 블록 하나. modulation [1, 6, D]는 모든 블록이 같이 쓴다."""

    def __init__(self, cfg: MossImageConfig):
        super().__init__()
        self.attn = JointAttentionHalf(cfg.dim, cfg.num_heads, cfg.norm_eps)
        self.ffn = GluFeedForwardHalf(cfg.dim, cfg.ffn_dim, cfg.norm_eps, cfg.situ_gate_beta, cfg.situ_hidden_beta)

    def forward(self, x, cos, sin, modulation):
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = (m[:, None] for m in modulation.unbind(1))
        x = self.attn(x, cos, sin, shift_a, scale_a, gate_a)
        return self.ffn(x, shift_f, scale_f, gate_f)


# --------------------------------------------------------------------------- 텍스트 경로


class TextAttentionHalf(nn.Module):
    """x -> x + W_out SDPA(RoPE(qnorm(q)), RoPE(knorm(k)), v) + b_out, [q|k|v] = W_qkv RMSNorm(x) + b_qkv."""

    def __init__(self, dim: int, num_heads: int, eps: float):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm = RMSNorm(dim, eps)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.q_norm = RMSNorm(self.head_dim, eps)
        self.k_norm = RMSNorm(self.head_dim, eps)
        self.q_tap = Tap()
        self.k_tap = Tap()

    def forward(self, x, cos, sin):
        B, N, _ = x.shape
        heads = (B, N, self.num_heads, self.head_dim)
        q, k, v = self.qkv(self.norm(x)).chunk(3, -1)
        q = apply_rope_split_half(self.q_norm(q.reshape(heads)), cos, sin)
        k = apply_rope_split_half(self.k_norm(k.reshape(heads)), cos, sin)
        o = _sdpa_heads(self.q_tap(q), self.k_tap(k), v.reshape(heads))
        return x + self.out(o)


class TextFeedForwardHalf(nn.Module):
    """x -> x + W_down SiTU(W_up h + b_up, W_gate h + b_gate) + b_down, h = RMSNorm(x)."""

    def __init__(self, dim: int, hidden: int, eps: float, gate_beta: float, hidden_beta: float):
        super().__init__()
        self.gate_beta = gate_beta
        self.hidden_beta = hidden_beta
        self.norm = RMSNorm(dim, eps)
        self.up = nn.Linear(dim, hidden)
        self.gate = nn.Linear(dim, hidden)
        self.down = nn.Linear(hidden, dim)

    def forward(self, x):
        h = self.norm(x)
        return x + self.down(situ(self.up(h), self.gate(h), self.gate_beta, self.hidden_beta))


class TextBlock(nn.Module):
    """텍스트 블록. 변조와 gate가 없는 pre-norm 블록, 모든 선형층에 bias."""

    def __init__(self, cfg: MossImageConfig):
        super().__init__()
        self.attn = TextAttentionHalf(cfg.dim, cfg.num_heads, cfg.norm_eps)
        self.ffn = TextFeedForwardHalf(cfg.dim, cfg.ffn_dim, cfg.norm_eps, cfg.situ_gate_beta, cfg.situ_hidden_beta)

    def forward(self, x, cos, sin):
        return self.ffn(self.attn(x, cos, sin))


class TextPath(nn.Module):
    """텍스트 인코더 출력(실제 길이 L만) [1, L, text_dim] -> 텍스트 토큰 [1, L, D]. 타임스텝과 무관하다."""

    def __init__(self, cfg: MossImageConfig):
        super().__init__()
        self.proj = nn.Linear(cfg.text_dim, cfg.dim)
        self.blocks = nn.ModuleList([TextBlock(cfg) for _ in range(cfg.text_blocks)])

    def forward(self, context, cos, sin):
        x = self.proj(context.to(self.proj.weight.dtype))
        for blk in self.blocks:
            x = blk(x, cos, sin)
        return x


class FinalLayer(nn.Module):
    """이미지 토큰만: RMSNorm·(1 + scale) + shift -> Linear(D -> latent, bias 없음)."""

    def __init__(self, cfg: MossImageConfig):
        super().__init__()
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.linear = nn.Linear(cfg.dim, cfg.latent_channels, bias=False)

    def forward(self, x, shift, scale):
        h = self.norm(x.to(self.norm.weight.dtype)) * (1 + scale) + shift
        return self.linear(h.to(self.linear.weight.dtype))


# --------------------------------------------------------------------------- 모델


class MossImageDiT(nn.Module):
    """MOSS-Image DiT. forward는 공식 `MOSSImageTransformer.forward`와 같은 입출력이다.

    forward(latents [B, C, H, W], timestep (스칼라 또는 [B]), context [B, S, text_dim],
            context_mask [B, S] bool | None, skip_layers=()) -> [B, C, H, W]
    """

    def __init__(self, cfg: MossImageConfig):
        super().__init__()
        self.cfg = cfg
        self.patch_embed = nn.Linear(cfg.latent_channels, cfg.dim)
        self.text = TextPath(cfg)
        self.modulation = SharedModulation(cfg)
        self.blocks = nn.ModuleList([JointBlock(cfg) for _ in range(cfg.num_layers)])
        self.final = FinalLayer(cfg)

    # ---- 가중치

    def load_official_state_dict(self, sd: Mapping[str, torch.Tensor], strict: bool = True, assign: bool = False):
        """공식 이름의 state dict를 읽는다. assign=True면 텐서를 복사하지 않고 그대로 쓴다
        (공식 모듈과 파라미터를 같이 쓸 때. 이때 이 모듈은 meta 장치에서 만든다)."""
        return self.load_state_dict(official_to_ours(sd), strict=strict, assign=assign)

    def official_state_dict(self) -> dict:
        return ours_to_official(self.state_dict())

    @property
    def dtype(self) -> torch.dtype:
        return self.patch_embed.weight.dtype

    # ---- 통과의 조각(실행기가 따로 부르고 기억할 수 있게 나눠 둔다)

    def rope(self, height: int, width: int, text_length: int, device=None):
        """(cos, sin) [H·W + L, Dh/2] float32."""
        return rope_table(height, width, text_length, self.cfg.head_dim, self.cfg.rope_base, device)

    def text_tokens(self, context: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """context [1, L, text_dim](패딩 없음), 텍스트 구간의 RoPE 표(활성값 dtype) -> [1, L, D]."""
        return self.text(context, cos, sin)

    def forward_sample(self, latents: torch.Tensor, context: torch.Tensor, block_mod: torch.Tensor,
                       final_mod: torch.Tensor, skip_layers: Sequence[int] = ()) -> torch.Tensor:
        """샘플 하나: latents [1, C, H, W], context [1, L, text_dim](패딩 없음),
        block_mod [1, 6, D], final_mod [1, 2, D] -> [1, C, H, W]."""
        _, _, height, width = latents.shape
        hw = height * width
        tokens = latents.flatten(2).transpose(1, 2)
        video = self.patch_embed(tokens.to(self.patch_embed.weight.dtype).contiguous())
        cos, sin = self.rope(height, width, context.shape[1], latents.device)
        cos, sin = cos.to(video.dtype), sin.to(video.dtype)
        text = self.text_tokens(context, cos[hw:], sin[hw:])
        x = torch.cat((video, text), 1)
        skip = frozenset(skip_layers)
        for i, blk in enumerate(self.blocks):
            if i not in skip:
                x = blk(x, cos, sin, block_mod)
        out = self.final(x[:, :hw], final_mod[:, 0, None], final_mod[:, 1, None])
        return out.transpose(1, 2).reshape(1, -1, height, width)

    def forward(self, latents, timestep, context, context_mask=None, skip_layers: Sequence[int] = ()):
        if latents.ndim != 4 or latents.shape[1] != self.cfg.latent_channels:
            raise ValueError("latents must be [B, latent_channels, H, W]")
        batch = latents.shape[0]
        if context.ndim != 3 or context.shape[0] != batch:
            raise ValueError("context must be [B, S, text_dim]")
        skip_layers = tuple(skip_layers or ())
        if any(type(i) is not int or not 0 <= i < self.cfg.num_layers for i in skip_layers):
            raise ValueError(f"skip_layers must be block indices in [0, {self.cfg.num_layers})")
        if context_mask is None:
            context_mask = torch.ones(context.shape[:2], dtype=torch.bool, device=latents.device)
        block_mod, final_mod = self.modulation(timestep, batch, latents.device)
        outs = []
        for i in range(batch):
            ctx = context[i:i + 1, context_mask[i].bool()]
            if ctx.shape[1] == 0:
                raise ValueError("each sample needs at least one valid text token")
            outs.append(self.forward_sample(latents[i:i + 1], ctx, block_mod[i:i + 1], final_mod[i:i + 1],
                                            skip_layers))
        return torch.cat(outs)


def build_model(cfg: MossImageConfig, device=None, dtype: Optional[torch.dtype] = None) -> MossImageDiT:
    """device='meta'면 메모리를 잡지 않는다(뒤에 load_official_state_dict(..., assign=True))."""
    with torch.device(device or "cpu"):
        m = MossImageDiT(cfg)
    if dtype is not None and device != "meta":
        m = m.to(dtype)
    return m.eval().requires_grad_(False)


# --------------------------------------------------------------------------- 샘플러


def _shifted_grid(count: int, shift: float, train_steps: int) -> torch.Tensor:
    """σ = s·v / (1 + (s − 1)·v), v = linspace(1, s/(T + s − 1), count). float32(CPU)."""
    v = torch.linspace(1, shift / (train_steps + shift - 1), count)
    return shift * v / (1 + (shift - 1) * v)


def moss_sigmas(num_steps: int = 50, shift: float = 5.0, training_shift: float = 1.0,
                train_steps: int = 1000) -> torch.Tensor:
    """추론 σ [S'] float32: shift 격자를 학습 격자(training_shift, train_steps개)의 가장 가까운 점으로
    맞추고 연속 중복을 지운다(같은 거리면 작은 쪽). S' <= num_steps."""
    if num_steps < 1 or shift <= 0 or training_shift <= 0:
        raise ValueError("steps and shifts must be positive")
    want = _shifted_grid(num_steps, shift, train_steps)
    grid = _shifted_grid(train_steps, training_shift, train_steps).flip(0)  # 오름차순
    hi = torch.searchsorted(grid, want).clamp(max=train_steps - 1)
    lo = (hi - 1).clamp(min=0)
    pick = torch.where((want - grid[lo]).abs() <= (grid[hi] - want).abs(), lo, hi)
    return torch.unique_consecutive(grid[pick])


def moss_schedule(num_steps: int = 50, shift: float = 5.0, training_shift: float = 1.0,
                  train_steps: int = 1000, device=None):
    """(timesteps [S'] = σ·train_steps, sigmas [S' + 1] = σ와 끝의 0), float32, device에서."""
    s = moss_sigmas(num_steps, shift, training_shift, train_steps).to(dtype=torch.float32, device=device)
    timesteps = s * train_steps
    sigmas = torch.cat([s, torch.zeros(1, device=s.device)])
    return timesteps, sigmas


ModelFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple], torch.Tensor]


@torch.no_grad()
def sample_euler_cfg(model_fn: ModelFn, latents: torch.Tensor, cond: tuple, uncond: Optional[tuple],
                     num_steps: int = 50, guidance: float = 3.0, uncond_skip_layers: Sequence[int] = (22,),
                     skip_range: tuple = (0.0, 1.0), shift: float = 5.0, step_callback=None) -> torch.Tensor:
    """Flow matching Euler + CFG. 공식 파이프라인과 같은 계산 순서다.

    model_fn(x, t, context, mask, skip_layers) -> 속도 예측. cond, uncond = (context, mask).
    스텝마다 조건 예측 c, 비조건 예측 u(skip_range 안의 스텝이면 uncond_skip_layers를 건너뛴 통과)를
    float32로 받아 v = u + g·(c − u), x <- x + (σ_{i+1} − σ_i)·v. latents는 float32로 다룬다.
    guidance == 1이면 비조건 통과를 하지 않는다.
    """
    timesteps, sigmas = moss_schedule(num_steps, shift, device=latents.device)
    x = latents.to(torch.float32)
    n = len(timesteps)
    skip = tuple(uncond_skip_layers or ())
    for i, t in enumerate(timesteps):
        active = skip_range[0] <= i / n < skip_range[1]
        pred = model_fn(x, t, cond[0], cond[1], ()).float()
        if guidance != 1.0:
            u = model_fn(x, t, uncond[0], uncond[1], skip if (skip and active) else ()).float()
            pred = u + guidance * (pred - u)
        x = x.to(torch.float32) + (sigmas[i + 1] - sigmas[i]) * pred
        if step_callback is not None:
            step_callback(i, t, x)
    return x
