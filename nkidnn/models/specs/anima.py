"""Anima(Cosmos-Predict2 계열 DiT) 블록 명세.

블록 구성(`nkidnn/models/cosmos_predict2.py`와 같다): 셀프 어텐션 절반(LayerNorm, q·k head별 RMSNorm,
split-half RoPE), 크로스 어텐션 절반(RoPE 없음, 융합 커널 `cross_half_fm`), FFN 절반(GELU erf).
선형층에 bias가 없고, LayerNorm에 affine이 없고, eps는 셋 다 `cfg.norm_eps`(1e-6)이다. softmax scale은
1/sqrt(head_dim)이라 None(커널 기본값)으로 둔다. 크로스 context는 0으로 채운 512토큰이고 마스크를 쓰지
않는다. 블록 수는 28이다(가중치에서 센 값).

잔차 dtype의 회귀 기준은 "bf16"이다(지금 `KernelDiT` 구성과 같다). "fp32" 구성은 `anima_block("fp32")`.
가중치 배치·변조·RoPE 표 같은 배선은 명세 기반 실행기 태스크에서 이 파일에 더한다.
"""

import dataclasses

from nkidnn.spec import AttnHalf, BlockSpec, FfnHalf

ANIMA_NUM_BLOCKS = 28

ANIMA_BLOCK = BlockSpec(dim=2048, residual="bf16", halves=(
    AttnHalf(kind="self", heads=16, kv_heads=16, head_dim=128, norm="layer", norm_eps=1e-6,
             qk_norm="rms", qk_norm_eps=1e-6, rope="split_half", qkv_bias=False, out_bias=False,
             key_mask=False, softmax_scale=None, fused=False),
    AttnHalf(kind="cross", heads=16, kv_heads=16, head_dim=128, norm="layer", norm_eps=1e-6,
             qk_norm="rms", qk_norm_eps=1e-6, rope="none", qkv_bias=False, out_bias=False,
             key_mask=False, softmax_scale=None, fused=True),
    FfnHalf(norm="layer", norm_eps=1e-6, hidden=8192, kind="plain", act="gelu", act_params=(), bias=False),
))


def anima_block(residual="bf16"):
    """잔차 dtype만 바꾼 Anima 블록 명세."""
    return dataclasses.replace(ANIMA_BLOCK, residual=residual)


def block_spec_from_config(cfg, residual="bf16", fused_cross=True):
    """기준 구현의 설정(`CosmosPredict2Config`)에서 블록 명세를 만든다. torch를 import하지 않는다.

    cfg에서 읽는 것: model_channels, num_heads, head_dim, mlp_hidden, norm_eps.
    """
    eps = float(cfg.norm_eps)
    common = dict(heads=cfg.num_heads, kv_heads=cfg.num_heads, head_dim=cfg.head_dim, norm="layer",
                  norm_eps=eps, qk_norm="rms", qk_norm_eps=eps, qkv_bias=False, out_bias=False,
                  key_mask=False, softmax_scale=None)
    return BlockSpec(dim=cfg.model_channels, residual=residual, halves=(
        AttnHalf(kind="self", rope="split_half", fused=False, **common),
        AttnHalf(kind="cross", rope="none", fused=fused_cross, **common),
        FfnHalf(norm="layer", norm_eps=eps, hidden=cfg.mlp_hidden, kind="plain", act="gelu",
                act_params=(), bias=False),
    ))
