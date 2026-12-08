"""텍스트 인코더(Qwen3.5 언어 모델 텍스트 경로) Trn2 실행기. 첫 경로(T-T3): 끝까지 도는 것과 정확성 기준선.

기준 구현은 `nkidnn.models.qwen35_text`다(같은 식, 같은 가중치 이름). 여기서는 그 계산을 장치에서 부품으로 잇는다.

배치와 정밀도
- 잔차 스트림은 특징 우선 [D, T] fp32다(스펙 판정 34). T는 버킷 길이(128의 배수, 오른쪽 채움).
- 가중치는 bf16, 0 중심 RMSNorm의 (1 + w)는 fp32 벡터다(판정 21). 행렬곱 입력은 bf16, 누산은 fp32.
- 임베딩 표는 호스트에 두고 토큰 행을 꺼내 올린다(판정 20). 장치에는 언어 모델만 있다.
- 채운 토큰은 GDN의 g, β를 0으로 만든다(판정 19). 우리 커널(gdn="ours", 기본)은 g, β에 valid(유효 1, 채움 0)를
  곱하고, nkilib 경로(gdn="nkilib")는 a, b를 −1e4로 바꾼다(값이 같다). 다른 단계는 causal이거나 토큰별이라 채움이
  유효 토큰에 닿지 않는다.

층 하나 = 호출 묶음 하나(커널과 컴파일러 경로 함수를 차례로 부른다)

    단계                                   부품
    입력 RMSNorm(1+w)                      컴파일러 경로
    투영 GDN [qkv|z|a|b], attn [q|gate|k|v]  우리 gemm_fm(특징 우선 입출력, 행을 128의 배수로 채움).
                                             proj_norm="fused"면 정규화와 투영을 attn_front_fm(x_norm="rms", 특징 우선
                                             v만, 행을 256의 배수로 채움) 하나로(T-T5a, 기본 아님)
    FFN 앞 RMSNorm(1+w)                    컴파일러 경로(nkilib mlp가 토큰 우선 입력을 받는다)
    conv1d + SiLU, q·k L2 정규화, β, g,     우리 gdn_fused_fm 하나(특징 우선 입출력, 핵심은 fp32 청크 계산, T-T6).
      채운 토큰, GDN 핵심,                   gdn_conv="nkilib"이면 conv1d만 nkilib gdn_conv1d_prefill로.
      gated RMSNorm × silu(z)                gdn="nkilib"이면 예전 경로: nkilib conv1d + 컴파일러 경로 앞 단계(전치
                                             포함) + nkilib gdn_cte + 컴파일러 경로 뒤 단계
    q/k RMSNorm(1+w), 부분 RoPE, v 전치     컴파일러 경로
    full attention                         nkilib attention_cte(causal, GQA, q·k·출력은 특징 우선, v는 토큰 우선)
    출력 × sigmoid(gate)                   컴파일러 경로
    W_out·W_o + 잔차(fp32)                 우리 attn_back_fm(gate 벡터 1)
    FFN SwiGLU                             nkilib mlp(PREFILL, 토큰 우선 입출력), 앞뒤 전치와 잔차 덧셈은 컴파일러 경로
    마지막 RMSNorm(1+w)                    컴파일러 경로

컴파일러 경로 함수는 모델의 크기(head 수, head 크기 등)를 실행기 설정에서 받는다. 커널은 모델을 모른다.
호스트가 하는 일은 토큰 행 꺼내기(색인), 채움 자리 만들기, 출력 내려받기뿐이다. 층의 계산은 모두 장치에서 한다.

버킷 길이가 바뀌면 컴파일러 경로 RMSNorm의 특징 축 합 순서가 바뀌어(T 128 대 256에서 확인, 512 대 1024는 비트
동일) 유효 토큰의 bf16 반올림이 몇 ulp 달라질 수 있다. 채움 자체는 유효 토큰에 닿지 않는다(같은 버킷에서 채운
토큰 번호를 바꾸거나 a, b 중립화를 꺼도 비트 동일, te_check bucket).
"""

from __future__ import annotations

import os
import time
from collections import OrderedDict
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from nkidnn.models import qwen35_text as qt

__all__ = ["TeRunner", "bucket_for", "DEFAULT_BUCKETS"]

DEFAULT_BUCKETS = (128, 256, 512, 1024, 2048, 4096)
P = 128
# nkilib 커널은 격자를 LNC로 명시해 부른다(vllm-neuron과 같은 계약). 성능 잠금 안에서 격자 없이 부른 것과 시간과
# 출력이 같았다(S 512·4096, gdn_cte·gdn_conv1d_prefill·attention_cte·mlp, te_grid_probe.py). 우리 커널은 격자 없이 부른다.
LNC = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))

# eager로 부르는 커널: 이름 -> (모듈, 속성, nkilib 격자 여부). TorchNeuron eager 호출은 커널에 없는 키워드 인자를
# 조용히 버리므로(V 리뷰어 칩 재현) 모두 block_gen.checked_kernel(인자 이름 검사)로 감싸 부른다. 부를 때마다 모듈
# 속성을 읽는다(검사 스크립트가 바꿔 끼운 변형을 따르게).
EAGER_KERNELS = {
    "gemm_fm": ("nkidnn.kernels.gemm", "gemm_fm", False),
    "attn_front_fm": ("nkidnn.kernels.attn_proj", "attn_front_fm", False),
    "attn_back_fm": ("nkidnn.kernels.attn_proj", "attn_back_fm", False),
    "gdn_conv1d_prefill": ("nkilib.experimental.gdn.gdn_conv1d", "gdn_conv1d_prefill", True),
    "gdn_cte": ("nkilib.experimental.gdn.gdn_cte", "gdn_cte", True),
    "attention_cte": ("nkilib.core.attention.attention_cte", "attention_cte", True),
    "mlp": ("nkilib.core.mlp.mlp", "mlp", True),
}
_CHECKED = {}


def checked(kernel, grid: bool = False):
    """kernel(grid면 nkilib 격자 kernel[LNC])을 checked_kernel로 감싼 것. 커널 객체마다 한 번 만들어 둔다(격자 색인은
    부를 때마다 새 객체를 만들므로 감싼 것이 그 객체를 쥐어 인자 검사 기록의 id가 다시 쓰이지 않게 한다)."""
    from nkidnn.kernels.block_gen import checked_kernel
    key = (id(kernel), grid)
    ent = _CHECKED.get(key)
    if ent is None or ent[0] is not kernel:
        ent = _CHECKED[key] = (kernel, checked_kernel(kernel[LNC] if grid else kernel))
    return ent[1]


def eager_kernel(name: str):
    """EAGER_KERNELS의 이름 -> 인자 이름 검사를 거쳐 부르는 커널."""
    import importlib
    mod, attr, grid = EAGER_KERNELS[name]
    return checked(getattr(importlib.import_module(mod), attr), grid)


def bucket_for(L: int, buckets: Sequence[int]) -> int:
    for b in sorted(buckets):
        if b >= L:
            return b
    raise ValueError(f"length {L} exceeds the largest bucket {max(buckets)}")


def _i16(t: torch.Tensor) -> np.ndarray:
    return t.contiguous().view(torch.int16).numpy()


def _bf16(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a)).view(torch.bfloat16)


def gemm_tiles(w: torch.Tensor) -> torch.Tensor:
    """nn.Linear weight [d_out, d_in] bf16 -> gemm_fm의 타일 배치(arrange_weight(w.T)). d_out은 128의 배수로 0 채움."""
    from nkidnn.kernels.gemm import arrange_weight
    d_out, d_in = w.shape
    pad = (-d_out) % P
    if pad:
        w = torch.cat([w, w.new_zeros(pad, d_in)], 0)
    return _bf16(arrange_weight(_i16(w.t().contiguous())))


def one_thread(fn):
    """fn()을 torch 스레드 하나로 부른다(스레드 수는 프로세스 설정이라 이 호출 동안만 1로 둔다).

    T-T5a 측정: 호스트가 붐비면(부하 평균 24~32, vCPU 12) torch의 여러 스레드 CPU 연산(색인, 복사)은 1~32 MiB에서
    7~19 ms를 스레드끼리 기다렸고, 한 스레드면 0.01~3.7 ms였다(새 메모리를 처음 만지는 시간은 따로다)."""
    nt = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return fn()
    finally:
        torch.set_num_threads(nt)


def front_tiles(w: torch.Tensor) -> torch.Tensor:
    """입력 투영 weight [d_out, d_in] bf16 -> attn_front_fm v(특징 우선)의 타일 배치(attn_tile_weight).
    d_out은 256의 배수로 0 채움(attn_front_fm은 출력 타일 수가 짝수여야 한다)."""
    from nkidnn.kernels.attn_proj import attn_tile_weight
    d_out, d_in = w.shape
    pad = (-d_out) % (2 * P)
    if pad:
        w = torch.cat([w, w.new_zeros(pad, d_in)], 0)
    return _bf16(attn_tile_weight(_i16(w.contiguous())))


def back_tiles(w: torch.Tensor) -> torch.Tensor:
    """출력 투영 weight [D, F] bf16 -> attn_back_fm의 타일 배치(attn_tile_weight)."""
    from nkidnn.kernels.attn_proj import attn_tile_weight
    return _bf16(attn_tile_weight(_i16(w)))


# --------------------------------------------------------------------------- 컴파일러 경로 함수


def _rms(x, scale, eps):
    """x [D, T] fp32, scale [D] fp32 -> 정규화(fp32) 뒤 bf16 한 번 반올림."""
    return (x * torch.rsqrt(x.pow(2).mean(0, keepdim=True) + eps) * scale[:, None]).to(torch.bfloat16)


def glue_rms_fm(x, scale, eps: float):
    return _rms(x, scale, eps)


def glue_rms_tm(x, scale, eps: float):
    """-> [1, T, D] bf16(토큰 우선, nkilib mlp 입력)."""
    return _rms(x, scale, eps).t().contiguous().unsqueeze(0)


def glue_final(x, scale, eps: float):
    """-> [T, D] bf16."""
    return _rms(x, scale, eps).t().contiguous()


def glue_embed(rows):
    """임베딩 행 [T, D] bf16(호스트에서 꺼내 올린 것) -> 잔차 [D, T] fp32(정확한 변환)."""
    return rows.t().float().contiguous()


def glue_ffn_add(x, m):
    """x [D, T] fp32 + mlp 출력 [1, T, D] bf16."""
    return x + m[0].t().float()


def glue_gdn_prep(conv, a, b, valid, a_log, dt_bias, hk: int, hv: int, dk: int, dv: int):
    """conv [1, C, T] bf16(q|k|v 채널), a, b [hv, T] bf16, valid [T] fp32(1 유효, 0 채움).

    반환(nkilib gdn_cte 입력): q, k [1, hk, T, dk] fp32(L2 정규화), v [1, hv, T, dv] fp32,
    g, β [1, hv, T] fp32. 채운 토큰은 a, b = −1e4(g = 0, β = 0)."""
    T = conv.shape[-1]
    c = conv[0]
    kd = hk * dk
    q = c[:kd].float().view(hk, dk, T)
    k = c[kd:2 * kd].float().view(hk, dk, T)
    v = c[2 * kd:].float().view(hv, dv, T)
    q = q * torch.rsqrt((q * q).sum(1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt((k * k).sum(1, keepdim=True) + 1e-6)
    pad = valid[None, :] < 0.5
    neg = torch.full_like(a, qt.PAD_NEG)
    a = torch.where(pad, neg, a)
    b = torch.where(pad, neg, b)
    beta = torch.sigmoid(b).float()
    g = -torch.exp(a_log)[:, None] * F.softplus(a.float() + dt_bias[:, None])
    return (q.transpose(1, 2).contiguous().unsqueeze(0), k.transpose(1, 2).contiguous().unsqueeze(0),
            v.transpose(1, 2).contiguous().unsqueeze(0), g.contiguous().unsqueeze(0),
            beta.contiguous().unsqueeze(0))


def glue_gdn_post(o, z, w, eps: float):
    """o [1, hv, T, dv] fp32(gdn_cte 출력), z [hv*dv, T] bf16, w [dv] bf16 -> y [hv*dv, T] bf16.

    head별 RMS 정규화(fp32) -> bf16 -> × w(bf16) -> × silu(z)(fp32) -> bf16."""
    of = o[0]
    hv, T, dv = of.shape
    y = (of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + eps)).to(torch.bfloat16)
    y = w * y
    zt = z.view(hv, dv, T).transpose(1, 2).float()
    y = (y.float() * F.silu(zt)).to(torch.bfloat16)
    return y.transpose(1, 2).reshape(hv * dv, T).contiguous()


def glue_attn_prep(q, k, v, q_scale, k_scale, cos, sin, eps: float, hq: int, hkv: int, dh: int, rot: int):
    """q [hq*dh, T], k·v [hkv*dh, T] bf16(특징 우선), cos·sin [rot/2, T] fp32.

    반환(nkilib attention_cte 입력): q [hq, dh, T], k [hkv, dh, T] bf16(특징 우선), v [hkv, T, dh] bf16.
    q·k: head별 0 중심 RMSNorm(fp32) -> bf16 -> 앞 rot 차원 split-half RoPE(fp32) -> bf16."""
    T = q.shape[-1]
    half = rot // 2

    def norm_rope(x, heads, scale):
        xf = x.float().view(heads, dh, T)
        xn = (xf * torch.rsqrt(xf.pow(2).mean(1, keepdim=True) + eps) * scale[None, :, None])
        xn = xn.to(torch.bfloat16).float()
        x1, x2, rest = xn[:, :half], xn[:, half:rot], xn[:, rot:]
        c, s = cos[None], sin[None]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s, rest], 1).to(torch.bfloat16).contiguous()

    vt = v.view(hkv, dh, T).transpose(1, 2).contiguous()
    return norm_rope(q, hq, q_scale), norm_rope(k, hkv, k_scale), vt


def glue_attn_post(o, gate):
    """o [hq, dh, T] bf16(attention_cte, tp_out), gate [hq*dh, T] bf16 -> o ⊙ sigmoid(gate) [hq*dh, T] bf16."""
    return o.reshape(gate.shape) * torch.sigmoid(gate)


GLUE = {
    "embed": glue_embed, "rms_fm": glue_rms_fm, "rms_tm": glue_rms_tm, "final": glue_final, "ffn_add": glue_ffn_add,
    "gdn_prep": glue_gdn_prep, "gdn_post": glue_gdn_post, "attn_prep": glue_attn_prep, "attn_post": glue_attn_post,
}


# --------------------------------------------------------------------------- 실행기


class _Ref:
    """캐시 키 안의 객체 참조. 객체를 강하게 쥐고 동일성으로 비교한다: 키가 살아 있는 동안 그 객체도 살아 있으므로
    id가 다른 객체에 다시 쓰여 예전 결과가 적중하는 일이 없다."""
    __slots__ = ("obj",)

    def __init__(self, obj):
        self.obj = obj

    def __hash__(self):
        return id(self.obj)

    def __eq__(self, other):
        return isinstance(other, _Ref) and other.obj is self.obj


class TeRunner:
    """언어 모델을 장치(논리 코어 하나)에 올리고 토큰 열 하나를 버킷 길이로 채워 돌린다.

    compile_glue=False면 컴파일러 경로 함수를 장치 eager로 부른다(디버깅용). only_layers면 그 층만 올린다(진단용).
    gdn: "ours"(gdn_fused_fm) 또는 "nkilib"(예전 경로). 올린 뒤에도 gdn_impl을 바꿔 같은 가중치로 번갈아 잴 수 있다.
    gdn_conv: "fused"(conv1d도 gdn_fused_fm 안에서) 또는 "nkilib"(gdn_conv1d_prefill). gdn="ours"일 때만 뜻이 있다.
    gdn_rstd: gdn_fused_fm의 rsqrt 방식("lnexp": ScalarE ln·exp, "gpsimd": GpSimd rsqrt 1 ULP).
    gdn_kernel은 부를 커널 객체다(검사가 소스를 고친 변형으로 바꿔 끼운다).
    proj_norm: 층 입력 RMSNorm과 투영. "compiler"(기본: 컴파일러 경로 RMSNorm + gemm_fm), "fused"(attn_front_fm
    x_norm="rms", T-T5a에서 재 보고 채택하지 않았다: 128토큰에서 느리고 긴 프롬프트 품질 구간이 나빠졌다), "both"(두
    가중치 배치를 다 올리고 proj_norm_impl로 고른다. 같은 세션 번갈아 재기용, 처음은 compiler).
    cache_size: 결과 캐시(토큰 열과 버킷 -> last_hidden_state) 최근 몇 개. 0이면 끈다. 캐시는 forward를 기본
    인자로 부를 때만 쓰고, 키에 경로 선택(gdn, proj_norm 등)과 커널 객체(강한 참조)가 들어간다.
    warm_ids: 적재 때 한 번 계산해 캐시에 고정해 둘 토큰 열들(예: 기본 부정 프롬프트). 밀려나지 않는다(pin).

    캐시의 정책: 키에는 가중치가 없다. 올린 가중치(self.layers 등), 경로 함수(GLUE, runner._glue), gdn_kernel이 아닌
    커널, nkilib 모듈 속성을 제자리에서 바꾸면 예전 결과가 적중한다. 그런 것을 바꾸면 clear_cache()를 부르거나
    실행기를 다시 만든다(LoRA 등). 가중치를 다시 올리는 공개 경로는 없다(가중치는 __init__에서만 올린다)."""

    def __init__(self, path, device: str = "neuron", buckets: Sequence[int] = DEFAULT_BUCKETS,
                 compile_glue: bool = True, state: Optional[dict] = None, cfg: Optional[qt.Qwen35TextConfig] = None,
                 only_layers: Optional[Sequence[int]] = None, gdn: str = "ours", gdn_conv: str = "fused",
                 gdn_rstd: str = "lnexp", proj_norm: str = "compiler", cache_size: int = 8,
                 warm_ids: Optional[Sequence[Sequence[int]]] = None):
        import torch_neuronx  # noqa: F401  (neuron 장치 등록)
        from nkilib.experimental.gdn.gdn_cte_utils import build_mask_pack
        from nkidnn.kernels.gdn import gdn_consts, gdn_fused_fm

        t0 = time.time()
        if state is None:
            cfg, state = qt.load_weights(path, torch.bfloat16)
        if gdn not in ("ours", "nkilib") or gdn_conv not in ("fused", "nkilib") or gdn_rstd not in ("lnexp", "gpsimd"):
            raise ValueError(f"bad GDN options: gdn={gdn!r} (ours|nkilib), gdn_conv={gdn_conv!r} (fused|nkilib), "
                             f"gdn_rstd={gdn_rstd!r} (lnexp|gpsimd)")
        if gdn == "ours" and cfg.lin_k_dim != cfg.lin_v_dim:
            raise ValueError(f"gdn='ours' needs lin_k_dim == lin_v_dim (got {cfg.lin_k_dim}, {cfg.lin_v_dim}); "
                             "use gdn='nkilib'")
        if proj_norm not in ("fused", "compiler", "both"):
            raise ValueError(f"proj_norm must be fused|compiler|both, got {proj_norm!r}")
        self.cfg = cfg
        self.device = torch.device(device)
        self.buckets = tuple(sorted(buckets))
        self.compile_glue = compile_glue
        self.gdn_impl = gdn
        self.gdn_conv = gdn_conv
        self.gdn_rstd = gdn_rstd
        self.gdn_kernel = gdn_fused_fm
        self.proj_norm = proj_norm
        self.proj_norm_impl = "fused" if proj_norm == "fused" else "compiler"
        self.cache_size = int(cache_size)
        self._cache = OrderedDict()
        self._pinned = {}
        self.cache_hits = 0
        self._glue = {}
        self.embed_table = state["embed_tokens.weight"]           # 호스트(판정 20)
        self._embed_bufs = {}                                     # 버킷 -> 호스트 행 버퍼 [T, D]
        dev = self.device
        c = cfg
        if c.lin_k_dim > P or c.lin_v_dim > P:
            raise ValueError("GDN kernels need head dims <= 128")
        self.final_scale = (1.0 + state["norm.weight"].float()).to(dev)
        self.ones_gate = torch.ones(1, c.hidden, dtype=torch.float32).to(dev)
        self.mask_pack = torch.from_numpy(np.ascontiguousarray(build_mask_pack(), dtype=np.float32)).to(dev)
        self.gdn_consts = torch.from_numpy(gdn_consts()).to(dev)
        self.zero_row = torch.zeros(1, c.hidden, dtype=torch.float32).to(dev)    # attn_front_fm shift(없음)
        want_front = proj_norm in ("fused", "both")
        want_gemm = proj_norm in ("compiler", "both")
        self.layers = []
        nbytes = 0
        for i in range(c.layers):
            if only_layers is not None and i not in only_layers:
                self.layers.append(None)                            # 진단용: 고른 층만 올린다
                continue
            p = f"layers.{i}."
            d = {"type": c.layer_types[i],
                 "n1": 1.0 + state[p + "input_layernorm.weight"].float(),
                 "n1_row": (1.0 + state[p + "input_layernorm.weight"].float()).reshape(1, -1).contiguous(),
                 "n2": 1.0 + state[p + "post_attention_layernorm.weight"].float(),
                 "wg": state[p + "mlp.gate_proj.weight"].t().contiguous(),
                 "wu": state[p + "mlp.up_proj.weight"].t().contiguous(),
                 "wd": state[p + "mlp.down_proj.weight"].t().contiguous()}
            if d["type"] == "linear_attention":
                a = p + "linear_attn."
                w_in = torch.cat([state[a + "in_proj_qkv.weight"], state[a + "in_proj_z.weight"],
                                  state[a + "in_proj_a.weight"], state[a + "in_proj_b.weight"]], 0)
                if want_gemm:
                    d["w_in"] = gemm_tiles(w_in)
                if want_front:
                    d["w_in_front"] = front_tiles(w_in)
                d["conv"] = state[a + "conv1d.weight"].reshape(state[a + "conv1d.weight"].shape[0], -1).contiguous()
                d["a_log"] = state[a + "A_log"].float()
                d["dt_bias"] = state[a + "dt_bias"].float()
                d["norm_w"] = state[a + "norm.weight"].contiguous()
                d["a_log_col"] = d["a_log"].reshape(-1, 1).contiguous()          # gdn_fused_fm: head = partition
                d["dt_bias_col"] = d["dt_bias"].reshape(-1, 1).contiguous()
                d["norm_w_col"] = d["norm_w"].float().reshape(-1, 1).contiguous()
                d["w_out"] = back_tiles(state[a + "out_proj.weight"])
            else:
                a = p + "self_attn."
                wq, wgate = qt.split_q_gate_rows(state[a + "q_proj.weight"], c.heads, c.head_dim)
                w_in = torch.cat([wq, wgate, state[a + "k_proj.weight"], state[a + "v_proj.weight"]], 0)
                if want_gemm:
                    d["w_in"] = gemm_tiles(w_in)
                if want_front:
                    d["w_in_front"] = front_tiles(w_in)
                d["q_scale"] = 1.0 + state[a + "q_norm.weight"].float()
                d["k_scale"] = 1.0 + state[a + "k_norm.weight"].float()
                d["w_o"] = back_tiles(state[a + "o_proj.weight"])
            for k, v in list(d.items()):
                if torch.is_tensor(v):
                    d[k] = v.to(dev)
                    nbytes += v.numel() * v.element_size()
            self.layers.append(d)
        self.device_weight_bytes = nbytes
        self.load_seconds = time.time() - t0
        self._rope = {}
        kd = c.lin_k_heads * c.lin_k_dim
        vd = c.lin_v_heads * c.lin_v_dim
        self._gdn_rows = (2 * kd + vd, vd, c.lin_v_heads)        # qkv 행 수, z 행 수, a·b 행 수
        self._attn_rows = (c.heads * c.head_dim, c.kv_heads * c.head_dim)
        self.pin(warm_ids or ())
        self.warm_seconds = time.time() - t0 - self.load_seconds

    # ---------------------------------------------------------------- 도우미

    def glue(self, name):
        if name not in self._glue:
            fn = GLUE[name]
            if self.compile_glue:
                fn = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
            self._glue[name] = fn
        return self._glue[name]

    def rope(self, T: int):
        if T not in self._rope:
            cos, sin = qt.rope_tables(T, self.cfg.rotary_dim, self.cfg.rope_theta)
            half = self.cfg.rotary_dim // 2
            self._rope[T] = (cos[:, :half].t().contiguous().to(self.device),
                             sin[:, :half].t().contiguous().to(self.device))
        return self._rope[T]

    def _sync(self):
        torch.neuron.synchronize()

    def _cache_key(self, ids: torch.Tensor, bucket: Optional[int]):
        T = bucket or bucket_for(ids.shape[0], self.buckets)
        return (T, tuple(int(t) for t in ids.tolist()), self.gdn_impl, self.gdn_conv, self.gdn_rstd,
                self.proj_norm_impl, _Ref(self.gdn_kernel))

    def pin(self, ids_list):
        """토큰 열마다 지금 경로로 계산해 캐시에 고정한다(밀려나지 않는다). 기본 버킷이다."""
        for w_ids in ids_list:
            key = self._cache_key(torch.as_tensor(w_ids).reshape(-1), None)
            self._pinned[key] = self.forward(w_ids, use_cache=False)   # 호출자에게 준 적 없는 텐서다

    def clear_cache(self, pinned: bool = True):
        """캐시를 비운다. 가중치나 경로를 바꾼 뒤 부른다(고정한 항목도 비운다. 다시 고정하려면 pin).
        pinned=False면 최근 항목만 비운다."""
        self._cache.clear()
        if pinned:
            self._pinned.clear()

    def gather_rows(self, ids_p: torch.Tensor) -> torch.Tensor:
        """임베딩 표에서 토큰 행 [T, D] bf16을 꺼낸다(호스트 색인, 판정 20). 버킷마다 잡아 둔 버퍼에 한 스레드로 쓴다.

        T-T5a 측정(4096토큰, 32 MiB): 새 출력 텐서는 첫 접촉 page fault만 약 15 ms였고, torch의 여러 스레드 색인은
        호스트가 붐비면(부하 평균 29, vCPU 12) 128토큰에서도 4~19 ms를 기다렸다. 한 스레드로 버퍼에 쓰면 128토큰
        0.05 ms, 512토큰 0.24 ms, 4096토큰 2.4~3.7 ms다(one_thread). 돌려준 버퍼는 다음 호출이 덮어쓴다. forward는
        올리기가 끝난 뒤(내려받기에서 기다린다) 돌아오므로 괜찮다.
        inference_mode 안에서 부른다(forward가 그렇게 한다). 밖에서 직접 부르면 forward가 잡아 둔 버퍼(inference
        텐서)에 제자리로 쓰게 되어 RuntimeError가 난다."""
        T = ids_p.shape[0]
        buf = self._embed_bufs.get(T)
        if buf is None:
            buf = self._embed_bufs[T] = torch.empty(T, self.embed_table.shape[1], dtype=self.embed_table.dtype)
        return one_thread(lambda: torch.index_select(self.embed_table, 0, ids_p, out=buf))

    def _proj(self, lw, src, tm, name):
        """층 입력 -> 투영 [F, T] bf16. proj_norm_impl "fused"면 src는 잔차 x(fp32)이고 RMSNorm(1+w)까지 한 커널,
        "compiler"면 src는 이미 정규화한 bf16 xn이다."""
        if self.proj_norm_impl == "fused":
            def run():
                out = eager_kernel("attn_front_fm")(src, lw["n1_row"], self.zero_row, wv_t=lw["w_in_front"],
                                                    v_layout="feature", layout="global", x_norm="rms", eps=self.cfg.eps)
                return out[0] if isinstance(out, (list, tuple)) else out
            return tm(f"{name}(attn_front_fm rms)", run)
        return tm(f"{name}(gemm_fm)", lambda: eager_kernel("gemm_fm")(src, lw["w_in"], w_layout="tiles"))

    # ---------------------------------------------------------------- 층

    def _gdn_mixer(self, lw, xn, valid, tm):
        c = self.cfg
        nqkv, nz, nab = self._gdn_rows
        proj = self._proj(lw, xn, tm, "gdn_proj")
        z = proj[nqkv:nqkv + nz]
        a = proj[nqkv + nz:nqkv + nz + nab]
        b = proj[nqkv + nz + nab:nqkv + nz + 2 * nab]
        if self.gdn_impl == "ours" and self.gdn_conv == "fused":
            y = tm("gdn(ours gdn_fused_fm, conv fused)", lambda: checked(self.gdn_kernel)(
                proj[:nqkv], z, a, b, valid.reshape(1, -1), lw["a_log_col"], lw["dt_bias_col"], lw["norm_w_col"],
                self.gdn_consts, n_k_heads=c.lin_k_heads, conv_w=lw["conv"], scale=c.lin_k_dim ** -0.5, l2_eps=1e-6,
                eps=c.eps, rstd_mode=self.gdn_rstd))
            return y, "w_out"
        conv = tm("gdn_conv1d(nkilib)", lambda: eager_kernel("gdn_conv1d_prefill")(proj[:nqkv].unsqueeze(0),
                                                                                    lw["conv"])[0])
        if self.gdn_impl == "ours":
            y = tm("gdn(ours gdn_fused_fm)", lambda: checked(self.gdn_kernel)(
                conv[0], z, a, b, valid.reshape(1, -1), lw["a_log_col"], lw["dt_bias_col"], lw["norm_w_col"],
                self.gdn_consts, n_k_heads=c.lin_k_heads, scale=c.lin_k_dim ** -0.5, l2_eps=1e-6, eps=c.eps,
                rstd_mode=self.gdn_rstd))
            return y, "w_out"
        q, k, v, g, beta = tm("gdn_prep(compiler)", lambda: self.glue("gdn_prep")(
            conv, a, b, valid, lw["a_log"], lw["dt_bias"], c.lin_k_heads, c.lin_v_heads, c.lin_k_dim, c.lin_v_dim))
        o = tm("gdn_core(nkilib gdn_cte)", lambda: eager_kernel("gdn_cte")(q, k, v, g, beta, scale=c.lin_k_dim ** -0.5,
                                                                           mask_pack=self.mask_pack)[0])
        return tm("gdn_post(compiler)", lambda: self.glue("gdn_post")(o, z, lw["norm_w"], c.eps)), "w_out"

    def _attn_mixer(self, lw, xn, T, tm):
        c = self.cfg
        nq, nkv = self._attn_rows
        proj = self._proj(lw, xn, tm, "attn_proj")
        q, gate = proj[:nq], proj[nq:2 * nq]
        k, v = proj[2 * nq:2 * nq + nkv], proj[2 * nq + nkv:2 * nq + 2 * nkv]
        cos, sin = self.rope(T)
        qn, kn, vt = tm("attn_prep(compiler)", lambda: self.glue("attn_prep")(
            q, k, v, lw["q_scale"], lw["k_scale"], cos, sin, c.eps, c.heads, c.kv_heads, c.head_dim, c.rotary_dim))
        o = tm("attention(nkilib attention_cte)", lambda: eager_kernel("attention_cte")(
            qn, kn, vt, scale=c.head_dim ** -0.5, causal_mask=True, tp_q=False, tp_k=False, tp_out=True))
        if isinstance(o, (list, tuple)):
            o = o[0]
        return tm("attn_post(compiler)", lambda: self.glue("attn_post")(o, gate)), "w_o"

    def _mlp(self, lw, hn, tm):
        from nkilib.core.utils.common_types import ActFnType, ComputationMode, NormType
        out = tm("ffn(nkilib mlp)", lambda: eager_kernel("mlp")(
            hn, lw["wg"], lw["wu"], lw["wd"], activation_fn=ActFnType.SiLU, normalization_type=NormType.NO_NORM,
            mode=ComputationMode.PREFILL))
        return out[0] if isinstance(out, (list, tuple)) else out

    # ---------------------------------------------------------------- 통과

    @torch.inference_mode()
    def forward(self, ids, bucket: Optional[int] = None, layer_outputs: bool = False, timing: Optional[dict] = None,
                layers: Optional[int] = None, x_in: Optional[torch.Tensor] = None, start: int = 0,
                pad_ids=0, neutral_pad: bool = True, capture: Optional[dict] = None, use_cache: bool = True):
        """ids [L] -> last_hidden_state [L, D] bf16(CPU).

        결과 캐시: 나머지 인자가 기본값일 때만 쓴다(use_cache=False면 건너뛴다). 캐시는 호출자에게 준 적 없는 자기
        사본만 갖는다: 처음 계산한 출력은 복사해서 넣고, 적중하면 넣어 둔 것의 복사본을 돌려준다(둘 다 한 스레드
        복사, 4096토큰에서 약 15 ms). 그래서 돌려받은 텐서를 어떤 경로로 고쳐도(.data, numpy 뷰 포함) 캐시는 그대로다.
        적중한 출력은 새로 계산한 출력과 바이트 단위로 같다. 캐시가 알아채지 못하는 것은 가중치와 경로의 변경이다
        (클래스 문서의 정책: clear_cache()).
        돌려주는 출력은 inference 텐서가 아닌 보통 텐서다(inference_mode 밖에서도 제자리로 고칠 수 있다).

        bucket: 채울 길이(None이면 bucket_for). layer_outputs면 (출력, [임베딩, 층별 잔차] CPU fp32 [n, L, D]).
        timing(dict)을 주면 부품마다 동기화하고 호스트 시간을 더해 넣는다(동기화가 시간을 늘린다).
        layers·x_in·start: 층 일부만 돌린다(x_in [L, D]를 start번 층의 입력으로, 진단용).
        pad_ids: 채운 자리의 토큰 번호(정수 하나 또는 길이 T − L 열). neutral_pad=False면 채운 토큰의 a, b를
        그대로 둔다(누출 검사용: causal이므로 유효 토큰은 비트까지 같아야 한다).
        capture(dict)를 주면 부품마다 마지막 출력을 이름으로 넣는다(진단용)."""
        c = self.cfg
        dev = self.device
        ids = torch.as_tensor(ids).reshape(-1)
        L = ids.shape[0]
        T = bucket or bucket_for(L, self.buckets)
        if T < L or T % P:
            raise ValueError(f"bucket {T} for length {L}")
        plain = (use_cache and not layer_outputs and timing is None and layers is None and x_in is None and start == 0
                 and isinstance(pad_ids, int) and pad_ids == 0 and neutral_pad and capture is None)
        key = self._cache_key(ids, bucket) if plain else None
        if plain:
            ent = self._pinned.get(key)
            if ent is None and key in self._cache:
                self._cache.move_to_end(key)
                ent = self._cache[key]
            if ent is not None:
                self.cache_hits += 1
                with torch.inference_mode(False):            # 보통 텐서로 돌려준다(아래 내려받기와 같게)
                    return one_thread(ent.clone)             # 붐비는 호스트에서 여러 스레드 복사는 7~11 ms를 기다렸다

        def tm(name, fn):
            if timing is None:
                r = fn()
                if capture is not None:
                    capture[name] = r
                return r
            self._sync()
            t0 = time.perf_counter()
            r = fn()
            self._sync()
            timing[name] = timing.get(name, 0.0) + time.perf_counter() - t0
            return r

        if isinstance(pad_ids, int):
            fill = torch.full((T - L,), pad_ids, dtype=ids.dtype)
        else:
            fill = torch.as_tensor(pad_ids, dtype=ids.dtype).reshape(-1)[:T - L]
            if fill.shape[0] != T - L:
                raise ValueError("pad_ids length")
        ids_p = torch.cat([ids, fill])
        valid = torch.zeros(T, dtype=torch.float32)
        valid[:L] = 1.0
        if not neutral_pad:
            valid[:] = 1.0

        def upload():
            if x_in is not None:
                x0 = torch.zeros(T, c.hidden, dtype=torch.float32)
                x0[:L] = x_in.float()
                return x0.t().contiguous().to(dev), valid.to(dev)
            return self.glue("embed")(self.gather_rows(ids_p).to(dev)), valid.to(dev)
        x, valid_d = tm("embed+upload(host)", upload)
        outs = [x.t()[:L].float().cpu()] if layer_outputs else None
        stop = c.layers if layers is None else start + layers
        for i in range(start, stop):
            lw = self.layers[i]
            if self.proj_norm_impl == "fused":
                xn = x                                   # RMSNorm은 투영 커널(attn_front_fm) 안에서
            else:
                xn = tm("norm1(compiler)", lambda: self.glue("rms_fm")(x, lw["n1"], c.eps))
            if lw["type"] == "linear_attention":
                y, wk = self._gdn_mixer(lw, xn, valid_d, tm)
            else:
                y, wk = self._attn_mixer(lw, xn, T, tm)
            x = tm("out_proj+residual(attn_back_fm)", lambda: eager_kernel("attn_back_fm")(
                x, y, self.ones_gate, lw[wk], o_layout="global"))
            hn = tm("norm2+transpose(compiler)", lambda: self.glue("rms_tm")(x, lw["n2"], c.eps))
            m = self._mlp(lw, hn, tm)
            x = tm("ffn_residual+transpose(compiler)", lambda: self.glue("ffn_add")(x, m))
            if layer_outputs:
                outs.append(x.t()[:L].float().cpu())
        if layers is not None:
            out = x.t()[:L].float().cpu()
            return (out, torch.stack(outs)) if layer_outputs else out
        y = tm("final_norm(compiler)", lambda: self.glue("final")(x, self.final_scale, c.eps))

        def download():
            # inference_mode 밖에서 내려받아 보통 텐서로 돌려준다(호출자가 제자리로 고칠 수 있게. 캐시는 따로 복사한다)
            ys = y[:L]                                       # 뷰는 inference_mode 안에서 만든다
            with torch.inference_mode(False):
                o = ys.cpu()
                return o.clone() if o.is_inference() else o    # 장치가 CPU면 .cpu()가 복사하지 않는다
        out = tm("download(host)", download)
        if plain and self.cache_size > 0 and key not in self._pinned:
            # 캐시는 자기 사본을 갖는다(돌려줄 out은 호출자 것이다). 4096토큰 32 MiB 복사는 새 메모리 첫 접촉으로 약 15 ms
            self._cache[key] = one_thread(out.clone)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return (out, torch.stack(outs)) if layer_outputs else out

    __call__ = forward
