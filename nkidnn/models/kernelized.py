"""자체 DiT 구현의 블록 절반을 NKI 융합 커널로 바꿔 끼운다.

기준 구현(cosmos_predict2.py)은 토큰 우선 [B, L, D]로 흐르고 커널은 특징 우선 [D, B*L]로
받는다. 모든 절반이 커널이 되기 전까지는 커널을 부르는 절반마다 앞뒤로 배치를 바꾼다.
세 절반이 다 커널이 되면 잔차 스트림을 특징 우선으로 유지하고 이 변환을 없앤다.
"""

import math

import torch
from torch import nn

from nkidnn.kernels.attention import attention_fm, choose_score_max, qk_norm_score_bound
from nkidnn.kernels.block_gen import checked_kernel
from nkidnn.kernels.ffn import ffn_half_fm
from nkidnn.models.cosmos_predict2 import apply_rope_split_half

# eager 호출의 키워드 인자 이름을 커널 서명과 대조한다(TorchNeuron eager는 커널에 없는 키워드 인자를 조용히 버린다).
# 호출과 출력은 그대로다(KernelDiT와 같은 방식).
attention_fm, ffn_half_fm = checked_kernel(attention_fm), checked_kernel(ffn_half_fm)

P = 128
LN2 = math.log(2.0)


def tile_weight(w: torch.Tensor) -> torch.Tensor:
    """nn.Linear.weight [d_out, d_in] -> 커널용 [d_out/128, 128, d_in/128, 128].

    kernels.ffn.ffn_tile_weight와 같은 배치의 torch 판이다: w_t[o, p, k, i] = W[o*128+i, k*128+p].
    """
    d_out, d_in = w.shape
    assert d_out % P == 0 and d_in % P == 0, "d_out and d_in must be multiples of 128"
    return w.reshape(d_out // P, P, d_in // P, P).permute(0, 3, 2, 1).contiguous()


def to_feature_major(x: torch.Tensor) -> torch.Tensor:
    """[B, L, D] -> [D, B*L]. 샘플 b의 토큰이 [b*L, (b+1)*L) 구간에 온다."""
    B, L, D = x.shape
    return x.reshape(B * L, D).transpose(0, 1).contiguous()


def to_token_major(x_T: torch.Tensor, batch: int) -> torch.Tensor:
    """[D, B*L] -> [B, L, D]."""
    D, T = x_T.shape
    return x_T.transpose(0, 1).reshape(batch, T // batch, D)


class KernelFeedForwardHalf(nn.Module):
    """FeedForwardHalf를 ffn_half_fm 커널로 실행한다.

    변조 벡터(shift, scale, gate)는 토큰과 무관한 작은 계산이라 기준 구현의 것을 그대로 쓴다.
    선형층 가중치는 커널 배치로 한 번 타일링해 버퍼로 들고, 원래 가중치는 버린다.
    """

    def __init__(self, half: nn.Module):
        super().__init__()
        self.adaln_modulation = half.adaln_modulation
        self.eps = half.eps
        self.register_buffer("w1_t", tile_weight(half.layer1.weight.detach()), persistent=False)
        self.register_buffer("w2_t", tile_weight(half.layer2.weight.detach()), persistent=False)

    def forward(self, x, emb, adaln_lora):
        m = self.adaln_modulation(emb)
        if adaln_lora is not None:
            m = m + adaln_lora
        shift, scale, gate = m.chunk(3, dim=-1)                 # 각 [B, F, D]
        B, L, D = x.shape
        if shift.shape[1] != 1:
            raise NotImplementedError("per-frame modulation (video) is not wired to the kernel yet")
        f32 = torch.float32
        out_T = ffn_half_fm(
            to_feature_major(x),
            (1 + scale).reshape(B, D).to(f32).contiguous(),
            shift.reshape(B, D).to(f32).contiguous(),
            gate.reshape(B, D).to(f32).contiguous(),
            self.w1_t,
            self.w2_t,
            eps=self.eps,
        )
        return to_token_major(out_T, B)


def attention_core(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, score_max, den_log=None) -> torch.Tensor:
    """q [B, Lq, H, dh], k와 v [B, Lk, H, dh] -> 어텐션 출력 [B, Lq, H*dh]. attention_fm 커널로 계산한다.

    커널은 배치를 head에 접어 받는다: q와 k는 [B*H*dh, L](샘플, head, 특징 순), v는 [Lk, B*H*dh].
    den_log에 리스트를 주면 빠른 경로의 softmax 분모를 같이 받아 (log 최소, log 최대)를 덧붙인다.
    분모의 log는 "query의 최대 점수 - C'"에서 그 값 + ln(Lk) 사이라서, 상수 C가 얼마나 여유
    있는지 보는 검증용 수치다. 이 모드는 커널이 따로 컴파일되고 4~5% 느리다.
    """
    B, Lq, H, dh = q.shape
    Lk = k.shape[1]
    q_T = q.permute(0, 2, 3, 1).reshape(B * H * dh, Lq).contiguous()
    k_T = k.permute(0, 2, 3, 1).reshape(B * H * dh, Lk).contiguous()
    v_t = v.permute(1, 0, 2, 3).reshape(Lk, B * H * dh).contiguous()
    if den_log is not None and score_max is not None:
        o_T, den = attention_fm(q_T, k_T, v_t, B * H, score_max=score_max, check=True)
        log_den = den.float().log()
        den_log.append((log_den.amin().item(), log_den.amax().item()))
    else:
        o_T = attention_fm(q_T, k_T, v_t, B * H, score_max=score_max)
    return o_T.reshape(B, H, dh, Lq).permute(0, 3, 1, 2).reshape(B, Lq, H * dh)


class KernelSelfAttentionHalf(nn.Module):
    """SelfAttentionHalf의 SDPA만 attention_fm 커널로 바꾼다.

    정규화, QKV 투영, QK 정규화, RoPE, 출력 투영은 아직 기준 구현의 PyTorch 연산이다.
    이 부분이 커널(attn_proj)로 바뀌면 배치 변환과 함께 없어진다.
    """

    def __init__(self, half: nn.Module, score_max, check: bool = False):
        super().__init__()
        # 이름을 half로 두면 nn.Module.half() 메서드에 가려진다.
        self.ref = half
        self.score_max = score_max
        self.den_log = [] if check else None

    def forward(self, x, emb, adaln_lora, rope):
        h = self.ref
        shift, scale, gate = h.modulation(emb, adaln_lora)
        hn = h.normalize(x, shift, scale, emb.dtype)
        B, L, _ = hn.shape
        heads = (B, L, h.num_heads, h.head_dim)
        q = apply_rope_split_half(h.q_norm(h.q_proj(hn).view(heads)), rope)
        k = apply_rope_split_half(h.k_norm(h.k_proj(hn).view(heads)), rope)
        v = h.v_proj(hn).view(heads)
        o = h.output_proj(attention_core(q, k, v, self.score_max, self.den_log))
        return h.gated_residual(x, gate, o)


class KernelCrossAttentionHalf(nn.Module):
    """CrossAttentionHalf의 SDPA만 attention_fm 커널로 바꾼다."""

    def __init__(self, half: nn.Module, score_max, check: bool = False):
        super().__init__()
        self.ref = half
        self.score_max = score_max
        self.den_log = [] if check else None

    def forward(self, x, emb, adaln_lora, context, kv=None):
        h = self.ref
        shift, scale, gate = h.modulation(emb, adaln_lora)
        hn = h.normalize(x, shift, scale, emb.dtype)
        B, L, _ = hn.shape
        q = h.q_norm(h.q_proj(hn).view(B, L, h.num_heads, h.head_dim))
        k, v = kv if kv is not None else h.context_kv(context)
        o = h.output_proj(attention_core(q, k, v, self.score_max, self.den_log))
        return h.gated_residual(x, gate, o)


def _score_bounds(halves, rope_split_half: bool):
    """블록별 점수 상한. QK 정규화 가중치에서 나온다."""
    bounds = []
    for h in halves:
        w_q = h.q_norm.weight.detach().float().cpu().tolist()
        w_k = h.k_norm.weight.detach().float().cpu().tolist()
        bounds.append(qk_norm_score_bound(w_q, w_k, h.head_dim, rope_split_half=rope_split_half))
    return bounds


def block_score_max(bounds, window: float = 59.0, step: float = 8 * LN2):
    """블록별 점수 상한 -> 블록별 score_max(빠른 경로 상수). None이면 일반 경로다.

    빠른 경로의 조건은 "모든 query의 최대 점수가 C - 60 이상"이다. C가 클수록 이 여유가 줄어들므로
    블록마다 자기 상한에 맞는 상수를 쓴다. 다만 score_max는 커널의 컴파일 시점 상수라서 값이 다르면
    커널이 하나씩 더 컴파일된다. 그래서 상한을 step 간격으로 올림해 상수 종류를 몇 개로 줄인다
    (step은 ln2의 배수로 둔다. 커널이 C를 ln2 배수로 올림하므로 손해가 없다).
    올림한 상수가 window를 넘는 블록은 일반 경로를 쓴다. window는 query의 최대 점수가 0 이상이라는
    가정에서 59까지 안전하다. 그 가정을 믿지 않으려면 window를 줄인다.
    """
    out = []
    for b in bounds:
        c = math.ceil(b / step) * step
        out.append(c if choose_score_max(c, window) is not None else None)
    return out


def shared_score_max(bounds, window: float = 59.0):
    """블록별 상한 -> 빠른 경로 블록이 상수 하나를 같이 쓰는 설정. 커널을 종류당 하나만 컴파일한다.

    상수가 가장 큰 블록에 맞춰지므로 상한이 작은 블록은 여유를 잃는다. 컴파일 시간을 줄여야 하는
    측정용이고, 기본값은 block_score_max다.
    """
    fast = [b for b in bounds if choose_score_max(b, window) is not None]
    shared = max(fast) if fast else None
    return [shared if choose_score_max(b, window) is not None else None for b in bounds]


def attach_kernels(model: nn.Module, halves=("mlp",), general_path: str = "kernel",
                   constants: str = "block", window: float = 59.0, check: bool = False) -> nn.Module:
    """모델의 블록에서 지정한 절반을 커널 판으로 바꾼다. 모델은 이미 장치와 dtype이 정해져 있어야 한다.

    constants: "block"이면 블록마다 자기 상한을 올림한 상수, "shared"면 종류당 상수 하나.
    window: 상수가 이 값을 넘는 블록은 일반 경로(정확한 query별 최대값)를 쓴다.
    general_path="stock"이면 일반 경로가 필요한 블록을 기준 구현 그대로 둔다(측정용).
    check=True면 빠른 경로의 softmax 분모 범위를 기록한다(attention_margins로 읽는다).
    """
    assert general_path in ("kernel", "stock") and constants in ("block", "shared")
    pick = block_score_max if constants == "block" else shared_score_max
    if "self_attn" in halves:
        cs = pick(_score_bounds([b.self_attn for b in model.blocks], rope_split_half=True), window)
        for block, c in zip(model.blocks, cs):
            if c is None and general_path == "stock":
                continue
            block.self_attn = KernelSelfAttentionHalf(block.self_attn, c, check)
    if "cross_attn" in halves:
        cs = pick(_score_bounds([b.cross_attn for b in model.blocks], rope_split_half=False), window)
        for block, c in zip(model.blocks, cs):
            if c is None and general_path == "stock":
                continue
            block.cross_attn = KernelCrossAttentionHalf(block.cross_attn, c, check)
    if "mlp" in halves:
        for block in model.blocks:
            block.mlp = KernelFeedForwardHalf(block.mlp)
    return model


def kernel_summary(model: nn.Module) -> dict:
    """어느 블록이 어느 경로를 쓰는지 요약한다(기록용)."""
    out = {}
    for name in ("self_attn", "cross_attn"):
        cs = [getattr(getattr(b, name), "score_max", "stock") for b in model.blocks]
        if any(c != "stock" for c in cs):
            consts = sorted({round(c, 3) for c in cs if c not in (None, "stock")})
            out[name] = {"score_max_values": consts,
                         "score_max_per_block": [c if c in (None, "stock") else round(c, 2) for c in cs],
                         "general_path_blocks": [i for i, c in enumerate(cs) if c is None],
                         "stock_blocks": [i for i, c in enumerate(cs) if c == "stock"]}
    return out


def attention_margins(model: nn.Module) -> dict:
    """check=True로 돌린 뒤, 블록별 softmax 분모 log의 최소·최대를 모은다.

    빠른 경로의 조건은 log 분모가 -60 이상이다. 최소값이 -60에서 얼마나 떨어져 있는지가 여유다.
    """
    out = {}
    for name in ("self_attn", "cross_attn"):
        rows = []
        for i, b in enumerate(model.blocks):
            log = getattr(getattr(b, name), "den_log", None)
            if log:
                rows.append({"block": i, "score_max": round(getattr(b, name).score_max, 2), "calls": len(log),
                             "log_den_min": round(min(lo for lo, _ in log), 2),
                             "log_den_max": round(max(hi for _, hi in log), 2)})
        if rows:
            out[name] = {"worst_log_den_min": min(r["log_den_min"] for r in rows), "per_block": rows}
    return out
