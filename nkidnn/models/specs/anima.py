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


# ---------------------------------------------------------------- 이미 아는 구성의 계획 칸(계획기 표에 등록)
#
# 명세 층(nkidnn/spec/measured.py)이 이 모듈을 import하지 않도록, 여기서 measured.register_known_rung으로 올린다.
# 키는 planner.shape_key: (명세 키, 샘플당 토큰, 배치, lnc, context 길이).

# 배치 2 bf16 Anima a2 블록의 칸: relaxed(n_hn 1, 커널 하나)와 split(호출 둘)의 블록 시간을 --perf 한 번에 번갈아 재서
# 빠른 쪽(scripts/remote/spec_block_check.py compile + rung-time).
KNOWN_B2_RUNG = "split"
KNOWN_B2_WHY = (
    "2026-12-08 L, Trn2 논리 코어 2, nrtpy device, --perf, 8라운드 x 20회 번갈아: relaxed 8.802 ms(커널 하나), "
    "split 8.725 ms(셀프 절반 3.900 + 크로스·FFN 4.825). split이 0.87% 빠르다. split의 값은 두 NEFF 시간의 합이라 "
    "호출 전환 비용(호출당 약 0.03 ms, 블록의 0.3%)이 빠져 있다. 그것을 더해도 split이 빠르다")
_FAIL = ("default fails: NCC_EGCA111 (2026-12-07 L-T2 nki.execute; 2026-12-08 K2 원인 규명: cross_half_fm이 "
         "SBUF 97~99%를 계획해 이웃 절반 버퍼와 겹친다)")


def _register_known_rungs():
    from nkidnn.spec import measured
    a16 = anima_block("bf16").key()
    measured.register_known_rung((a16, 4096, 2, 2, 512), KNOWN_B2_RUNG, _FAIL + "; " + KNOWN_B2_WHY)
    measured.register_known_rung((a16, 4160, 1, 2, 512), "relaxed",
                                 _FAIL + "; relaxed(n_hn 1) compiles (K2). split 대비 시간은 재지 않았다")


_register_known_rungs()
