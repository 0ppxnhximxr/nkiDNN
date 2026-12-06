"""자체 DiT 구현의 블록 절반을 NKI 융합 커널로 바꿔 끼운다.

기준 구현(cosmos_predict2.py)은 토큰 우선 [B, L, D]로 흐르고 커널은 특징 우선 [D, B*L]로
받는다. 모든 절반이 커널이 되기 전까지는 커널을 부르는 절반마다 앞뒤로 배치를 바꾼다.
세 절반이 다 커널이 되면 잔차 스트림을 특징 우선으로 유지하고 이 변환을 없앤다.
"""

import torch
from torch import nn

from nkidnn.kernels.ffn import ffn_half_fm

P = 128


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


def attach_kernels(model: nn.Module, halves=("mlp",)) -> nn.Module:
    """모델의 블록에서 지정한 절반을 커널 판으로 바꾼다. 모델은 이미 장치와 dtype이 정해져 있어야 한다."""
    for block in model.blocks:
        if "mlp" in halves:
            block.mlp = KernelFeedForwardHalf(block.mlp)
    return model
