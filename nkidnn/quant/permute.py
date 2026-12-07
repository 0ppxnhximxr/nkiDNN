"""모델 안의 특징 순서를 바꾼다. 결과는 같고(합의 순서만 달라진다) 커널이 보는 특징의 자리만 바뀐다.

FP8 커널의 보호 특징(정밀도를 두 배로 하는 특징)은 앞쪽 특징 타일에 있어야 한다. 어느 특징이 중요한지는
모델이 정하므로, 가중치를 올리기 전에 중요한 특징이 앞에 오도록 순서를 바꿔 둔다.

- 잔차 스트림: 모든 블록이 같은 순서를 쓴다. 잔차를 읽는 가중치(LayerNorm 뒤의 선형층)는 열을, 잔차에
  쓰는 가중치(패치 임베딩, 각 절반의 출력 선형층)는 행을, 특징별 변조 벡터를 만드는 가중치는 행을 바꾼다.
  LayerNorm은 affine이 없어 순서와 무관하다.
- FFN 은닉 특징: 블록마다 따로다. 첫 층의 행과 둘째 층의 열을 같이 바꾼다(활성 함수는 원소별이다).

Cosmos-Predict2 계열(nkidnn/models/cosmos_predict2.py)의 모듈 이름을 따른다.
"""

import torch


def _rows(linear, idx):
    linear.weight.data = linear.weight.data[idx.to(linear.weight.device)].contiguous()
    if linear.bias is not None:
        linear.bias.data = linear.bias.data[idx.to(linear.bias.device)].contiguous()


def _cols(linear, idx):
    linear.weight.data = linear.weight.data[:, idx.to(linear.weight.device)].contiguous()


def _chunked(perm, chunks):
    """[chunks*D] 벡터의 각 D 구간 안에서 perm을 적용하는 색인."""
    d = perm.numel()
    return torch.cat([perm + c * d for c in range(chunks)])


def permute_residual(model, perm):
    """잔차 스트림의 특징 순서를 바꾼다: 새 특징 i = 옛 특징 perm[i]. 모델을 제자리에서 고친다.

    모델의 입출력(패치)은 그대로다. per-block 위치 임베딩(extra_pos_embedder)은 지원하지 않는다.
    """
    perm = torch.as_tensor(perm, dtype=torch.long)
    d = perm.numel()
    assert torch.equal(torch.sort(perm).values, torch.arange(d)), "perm is not a permutation"
    cfg = model.cfg
    if cfg.extra_per_block_abs_pos_emb:
        raise NotImplementedError("extra per-block position embedding")
    _rows(model.x_embedder.proj[1], perm)
    if cfg.use_adaln_lora:
        _rows(model.t_embedder[1].linear_2, _chunked(perm, 3))      # adaln_lora [B, 3D]
    for blk in model.blocks:
        for half in (blk.self_attn, blk.cross_attn, blk.mlp):
            _rows(half.adaln_modulation[-1], _chunked(perm, 3))     # (shift, scale, gate) [3D]
        for lin in (blk.self_attn.q_proj, blk.self_attn.k_proj, blk.self_attn.v_proj, blk.cross_attn.q_proj,
                    blk.mlp.layer1):
            _cols(lin, perm)
        for lin in (blk.self_attn.output_proj, blk.cross_attn.output_proj, blk.mlp.layer2):
            _rows(lin, perm)
    fl = model.final_layer
    _rows(fl.adaln_modulation[-1], _chunked(perm, 2))               # (shift, scale) [2D]
    _cols(fl.linear, perm)
    return model


def permute_hidden(mlp, perm):
    """FFN 절반 하나의 은닉 특징 순서를 바꾼다: 새 은닉 특징 i = 옛 은닉 특징 perm[i]."""
    perm = torch.as_tensor(perm, dtype=torch.long)
    assert torch.equal(torch.sort(perm).values, torch.arange(perm.numel())), "perm is not a permutation"
    _rows(mlp.layer1, perm)
    _cols(mlp.layer2, perm)
    return mlp


def importance_order(importance):
    """중요도 벡터 -> 큰 것부터의 순서(permute_*에 넘길 perm). 동점은 원래 순서를 지킨다."""
    return torch.argsort(torch.as_tensor(importance, dtype=torch.float64), descending=True, stable=True)


def orders_from_importance(importance, residual_layers=None):
    """층별 중요도(FP8Sim.save_importance의 dict) -> (잔차 특징의 순서, {블록 번호: 은닉 특징의 순서}).

    잔차 특징은 LayerNorm 뒤의 층들이 같이 쓰므로 그 층들의 중요도를 층마다 합이 1이 되게 맞춰 더한다
    (FP8Sim이 미리 정한 보호 특징을 고르는 규칙과 같다). 은닉 특징은 블록의 둘째 FFN 층 것 그대로다.
    residual_layers: 잔차 순서를 정할 때 볼 층의 접미사들. None이면 LayerNorm 뒤의 층 전부다. FP8로 내린
    층만 넣으면 그 층들에 더 맞는 순서가 된다(FFN만 FP8이면 ("mlp.layer1",)).
    """
    from nkidnn.quant.fp8 import LN_FED
    wanted = LN_FED if residual_layers is None else tuple(residual_layers)
    shared, hidden = None, {}
    for name, v in importance.items():
        v = v.double()
        if name.endswith(wanted):
            shared = v / v.sum() if shared is None else shared + v / v.sum()
        elif name.endswith("mlp.layer2"):
            hidden[int(name.split(".")[1])] = importance_order(v)
    return (None if shared is None else importance_order(shared)), hidden


def apply_orders(model, residual=None, hidden=None):
    """모델에 순서를 적용한다(없는 것은 건너뛴다)."""
    if residual is not None:
        permute_residual(model, residual)
    for i, perm in (hidden or {}).items():
        permute_hidden(model.blocks[i].mlp, perm)
    return model
