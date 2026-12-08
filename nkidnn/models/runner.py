"""DiT 전체를 NKI 융합 커널만으로 실행한다.

기준 구현(cosmos_predict2.CosmosPredict2DiT)에서 가중치를 꺼내 커널 배치로 한 번 정리해 두고,
블록마다 커널 7개를 부른다. 잔차 스트림은 처음부터 끝까지 특징 우선 [D, B*L]이다.

    셀프 어텐션 절반:  attn_front_fm -> attention_fm -> attn_back_fm
    크로스 어텐션 절반: attn_front_fm(q만) -> attention_fm -> attn_back_fm
    FFN 절반:          ffn_half_fm

커널 밖에 남는 것은 토큰과 무관하거나 한 번만 하는 일이다: 패치 임베딩, 타임스텝 임베딩과
변조 벡터, RoPE 표, 프롬프트당 한 번 계산하는 크로스 어텐션 K/V, 마지막 층.
"""

import math
import os
import threading

import numpy as np
import torch
from torch import nn

from nkidnn.kernels.attention import attention_fm
from nkidnn.kernels.attn_proj import attn_back_fm, attn_front_fm, attn_qk_row_order, attn_v_group
from nkidnn.kernels.block import (cross_half_chain_fm, dit_block_fm, dit_block_fused_fm, dit_block_fused_fp8_fm,
                                  embed_fp32_fm, self_half_fm)
from nkidnn.kernels.cross_half import cross_half_fits, cross_half_fm, cross_round_score_max
from nkidnn.kernels.ffn import ffn_half_fm
from nkidnn.kernels.ffn_fp8 import (FP8_MAX, ffn_fp8_unpack_sums, ffn_half_fp8_fm, fp8_quantize, fp8_tile_weight,
                                    vec_columns)
from nkidnn.kernels.gemm import gemm_fm
from nkidnn.models.kernelized import _score_bounds, block_score_max, shared_score_max, tile_weight
from nkidnn.kernels.block_gen import checked_kernel

# 커널 호출의 인자 이름을 서명과 대조한다(TorchNeuron eager는 커널에 없는 키워드 인자를 조용히 버린다). 호출과 출력은
# 그대로이고, 같은 (커널, 인자 꼴)은 한 번만 본다.
(attention_fm, attn_back_fm, attn_front_fm, cross_half_chain_fm, dit_block_fm, dit_block_fused_fm,
 dit_block_fused_fp8_fm, embed_fp32_fm, self_half_fm, cross_half_fm, ffn_half_fm, ffn_half_fp8_fm, gemm_fm) = (
    checked_kernel(k) for k in (attention_fm, attn_back_fm, attn_front_fm, cross_half_chain_fm, dit_block_fm,
                                dit_block_fused_fm, dit_block_fused_fp8_fm, embed_fp32_fm, self_half_fm,
                                cross_half_fm, ffn_half_fm, ffn_half_fp8_fm, gemm_fm))

P = 128

# torch.compile의 백엔드 등록과 첫 그래프 컴파일은 스레드에 안전하지 않다. 장치마다 스레드를 두는
# MultiCoreDiT에서 두 실행기가 동시에 처음 컴파일하면 "duplicate name: neuron"으로 죽는다.
_COMPILE_LOCK = threading.Lock()


def tile_v_weight_token_major(w: torch.Tensor) -> torch.Tensor:
    """v_proj.weight [F, D] -> 토큰 우선 V용 [F/G, 128, D/128, G]. attn_proj.attn_tile_v_weight_tm의 torch 판."""
    f, d = w.shape
    g = attn_v_group(f)
    assert d % P == 0, "d_in must be a multiple of 128"
    return w.reshape(f // g, g, d // P, P).permute(0, 3, 2, 1).contiguous()


def permute_tiled_rows(w_t: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    """tile_weight(W) [F/128, 128, D/128, 128] -> tile_weight(W[order]). 가중치 행(출력 특징) 순서만 바꾼다."""
    ft, p, kt, _ = w_t.shape
    rows = w_t.permute(0, 3, 1, 2).reshape(ft * p, p, kt)          # [행 = o*128 + i, p, k]
    rows = rows.index_select(0, order)
    return rows.reshape(ft, p, p, kt).permute(0, 2, 3, 1).contiguous()


class _ContextKV(nn.Module):
    """크로스 어텐션의 K, V. 프롬프트에만 의존하므로 프롬프트당 한 번 계산한다.

    512토큰짜리 작은 계산이라 PyTorch 연산으로 두고, 결과를 attention_fm이 받는 배치로 낸다.
    """

    def __init__(self, half: nn.Module):
        super().__init__()
        self.k_proj, self.v_proj, self.k_norm = half.k_proj, half.v_proj, half.k_norm
        self.num_heads, self.head_dim = half.num_heads, half.head_dim

    def forward(self, context):
        B, N, _ = context.shape
        heads = (B, N, self.num_heads, self.head_dim)
        feats = self.num_heads * self.head_dim
        k = self.k_norm(self.k_proj(context).view(heads))
        v = self.v_proj(context).view(heads)
        k_T = k.permute(0, 2, 3, 1).reshape(B * feats, N).contiguous()
        v_t = v.permute(1, 0, 2, 3).reshape(N, B * feats).contiguous()
        return k_T, v_t


class KernelDiT(nn.Module):
    """forward(x [B, C, 1, H, W], timesteps [B], context [B, N, Dc]) -> [B, C_out, 1, H, W].

    ref는 CPU에 있는 기준 모델이다. 만든 뒤 .to("neuron")으로 옮긴다. ref의 블록 가중치는
    커널 배치의 버퍼로 옮겨지고 ref.blocks는 비워진다.
    """

    def __init__(self, ref: nn.Module, window: float = 59.0, constants: str = "block", chain: str = "none",
                 compile_edges: bool = False, fused_cross: bool = False, kernel_edges: bool = False,
                 fp8_ffn=None, attention: str = "fm", residual: str = "bf16"):
        super().__init__()
        if residual not in ("bf16", "fp32"):
            raise ValueError("residual must be 'bf16' or 'fp32'")
        # 잔차 스트림을 HBM에 어떤 dtype으로 둘지. "fp32"면 커널들이 잔차를 반올림 없이 읽고 쓴다(커널은 x_T의
        # dtype을 따른다). 잔차 값이 커서 bf16 저장의 반올림이 통과 오차의 절반을 만든다. forward_cpu 경로에서만 된다.
        self.residual = residual
        if residual == "fp32" and not kernel_edges:
            raise NotImplementedError("residual='fp32' is wired to kernel_edges=True (forward_cpu) only")
        if attention not in ("fm", "a2"):
            raise ValueError("attention must be 'fm' or 'a2'")
        # 블록 커널 안의 셀프 어텐션: "fm"(attention_fm) 또는 "a2"(attention2_fm). 융합 블록 커널에서만 바뀐다.
        self.attention = attention
        if chain not in ("none", "half", "block"):
            raise ValueError("chain must be 'none', 'half' or 'block'")
        self.chain = chain      # 커널을 몇 개씩 한 NEFF로 묶어 부를지: 따로 / 절반 단위 / 블록 단위
        # 크로스 어텐션 절반을 융합 커널(cross_half_fm) 하나로 할지, 앞단·어텐션·뒷단 세 커널로 할지.
        self.fused_cross = fused_cross
        # 블록 앞뒤 단계(임베딩·변조, 마지막 층)를 각각 그래프 하나로 컴파일할지. 작은 연산 수십 개가
        # 하나씩 나가는 대신 NEFF 둘이 된다.
        self.compile_edges = compile_edges
        self._edge_fns = None
        self._edge_ready = [False, False]
        self._rope_cache = {}
        # 블록 앞뒤 단계를 커널로 한다(forward_cpu). 패치 자르기와 패치 풀기는 CPU에서 하고(입출력이 어차피
        # CPU를 거친다), 패치 임베딩은 gemm_fm, 마지막 층(LayerNorm·변조·선형층)은 attn_front_fm 하나로 한다.
        # 타임스텝에만 의존하는 것(타임스텝 임베딩, 블록별 변조 벡터, 마지막 층 변조)은 타임스텝 값으로 기억해 둔다.
        self.kernel_edges = kernel_edges
        # FFN 절반을 FP8 행렬곱 커널(ffn_half_fp8_fm)로 한다. None이면 BF16 커널. dict로 주는 설정:
        #   fmt        "e4m3"(기본)
        #   n_prot1, n_prot2, prot_mode   보호 특징(커널 인자 그대로). 보호할 특징이 앞쪽에 오도록 모델의
        #              특징 순서를 미리 바꿔 둔 뒤(nkidnn/quant/permute.py) 실행기를 만든다.
        #   g_amax     블록별 은닉 활성값의 크기(리스트나 숫자). 은닉값의 FP8 배율을 정한다. 없으면 배율 1
        #              (240을 넘는 값은 커널이 자른다).
        #   center     True면 두 층의 입력에서 토큰과 무관한 벡터 m을 빼고 반올림하고, m의 몫(원래 가중치 x m)은
        #              bias로 더한다. m은 update_ffn_center가 직전 통과의 토큰 합으로 정한다(처음에는 0).
        #              가중치 반올림 오차 x 토큰 평균이라는 체계적 오차를 없앤다. 지금은 m의 몫을 호스트
        #              CPU에서 계산한다(품질 검증용. 느리다).
        #   center_auto  기본 True: 통과가 끝날 때마다 그 통과의 토큰 합으로 m을 다시 정한다(직전 스텝의 평균을
        #              빼는 방식). False면 update_ffn_center를 직접 불러야 한다.
        # 가중치는 텐서마다 2의 거듭제곱 배율 하나로 가까운 FP8 값에 맞춘다. 이미 FP8 격자 위의 값이면
        # (보정 반올림한 가중치) 그대로 실린다.
        self.fp8_ffn = None if fp8_ffn is None else dict(fp8_ffn)
        self._ff_scales = []        # 블록별 (가중치 배율 s_w1, s_w2, 은닉 배율 s2)
        self._ffv_cache = {}
        self._ff_center = bool(self.fp8_ffn and self.fp8_ffn.get("center"))
        self._ff_w_cpu = []         # center: 블록별 원래 가중치 (W1, W2) float32, 평균의 몫을 계산한다
        self._ff_m = None           # center: 지금 빼고 있는 벡터와 그 몫 (m1, b1, m2, b2), CPU float32
        self._ff_s1 = None          # 직전 통과가 쓴 첫 층 입력 배율 [N]
        self._ff_sums = []          # 직전 통과에서 블록별로 받은 토큰 합(장치 텐서)
        self._tmod_fn = None
        self._tmod_cache = {}
        self.tmod_misses = 0
        cfg = ref.cfg
        if cfg.extra_per_block_abs_pos_emb:
            raise NotImplementedError("extra per-block position embedding is not wired to the kernels yet")
        self.num_heads, self.head_dim = cfg.num_heads, cfg.head_dim
        self.num_blocks = len(ref.blocks)
        feats = cfg.num_heads * cfg.head_dim
        order = torch.tensor(attn_qk_row_order(feats, cfg.head_dim))
        self._qk_order = order
        self._ca_wq_paired = {}     # 융합 커널이 못 받는 입력에서 세 커널 경로로 돌 때 쓰는 q 가중치(짝 배치)
        self._lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))

        pick = block_score_max if constants == "block" else shared_score_max
        self.c_self = pick(_score_bounds([b.self_attn for b in ref.blocks], rope_split_half=True), window)
        self.c_cross = pick(_score_bounds([b.cross_attn for b in ref.blocks], rope_split_half=False), window)

        mod_w1, mod_w2 = [], []
        for i, blk in enumerate(ref.blocks):
            sa, ca, ff = blk.self_attn, blk.cross_attn, blk.mlp
            for half in (sa, ca, ff):
                proj = half.adaln_modulation
                if len(proj) != 3:
                    raise NotImplementedError("modulation without AdaLN-LoRA is not wired to the kernels yet")
                mod_w1.append(proj[1].weight.detach())
                mod_w2.append(proj[2].weight.detach())
            buf = {
                "sa_wq": tile_weight(sa.q_proj.weight.detach()[order]),
                "sa_wk": tile_weight(sa.k_proj.weight.detach()[order]),
                "sa_wv": tile_v_weight_token_major(sa.v_proj.weight.detach()),
                "sa_qn": sa.q_norm.weight.detach().float(),
                "sa_kn": sa.k_norm.weight.detach().float(),
                "sa_wo": tile_weight(sa.output_proj.weight.detach()),
                # 융합 커널은 RoPE가 없어 q 가중치의 행 순서를 바꾸지 않는다.
                "ca_wq": tile_weight(ca.q_proj.weight.detach() if fused_cross else ca.q_proj.weight.detach()[order]),
                "ca_qn": ca.q_norm.weight.detach().float(),
                "ca_wo": tile_weight(ca.output_proj.weight.detach()),
            }
            if self.fp8_ffn is None:
                buf["ff_w1"] = tile_weight(ff.layer1.weight.detach())
                buf["ff_w2"] = tile_weight(ff.layer2.weight.detach())
            else:
                fmt = self.fp8_ffn.get("fmt", "e4m3")
                if self.fp8_ffn.get("prot_mode", "both") != "x" and (self.fp8_ffn.get("n_prot1") or
                                                                     self.fp8_ffn.get("n_prot2")):
                    raise NotImplementedError("only prot_mode='x' is wired to the runner")
                hi1, s_w1 = fp8_quantize(ff.layer1.weight.detach().float().numpy(), fmt)
                hi2, s_w2 = fp8_quantize(ff.layer2.weight.detach().float().numpy(), fmt)
                # torch에는 이 FP8 형식이 없어 비트를 uint8로 넘긴다(커널이 다시 해석한다).
                buf["ff_w1q"] = torch.from_numpy(fp8_tile_weight(hi1).view(np.uint8))
                buf["ff_w2q"] = torch.from_numpy(fp8_tile_weight(hi2).view(np.uint8))
                g_amax = self.fp8_ffn.get("g_amax")
                if isinstance(g_amax, (list, tuple)):
                    g_amax = g_amax[i]
                s2 = 1.0 if not g_amax else 2.0 ** math.floor(math.log2(FP8_MAX[fmt] / float(g_amax)))
                self._ff_scales.append((s_w1, s_w2, s2))
                self._ff_hidden = hi1.shape[0]
                if self._ff_center:
                    self._ff_w_cpu.append((ff.layer1.weight.detach().float().clone(),
                                           ff.layer2.weight.detach().float().clone()))
            if fused_cross:
                if self.c_cross[i] is None:
                    raise NotImplementedError("cross_half_fm has only the constant-offset path; this block needs "
                                              "the per-query maximum (use fused_cross=False)")
                # 실행 중 입력으로 넘기는 exp 오프셋 -C'(C를 ln2 배수로 올린 값).
                buf["ca_cb"] = torch.tensor([-cross_round_score_max(self.c_cross[i])], dtype=torch.float32)
            for name, tensor in buf.items():
                self.register_buffer(f"b{i}_{name}", tensor.contiguous(), persistent=False)
        # 변조 벡터는 블록 3절반 x 블록 수만큼 있다. 가중치를 쌓아 두고 행렬곱 두 번으로 한꺼번에 구한다.
        self.register_buffer("mod_w1", torch.stack(mod_w1), persistent=False)     # [3N, lora, D]
        self.register_buffer("mod_w2", torch.stack(mod_w2), persistent=False)     # [3N, 3D, lora]
        self.eps = ref.blocks[0].mlp.eps
        self.context_kv = nn.ModuleList(_ContextKV(blk.cross_attn) for blk in ref.blocks)

        if kernel_edges:
            emb_w = ref.x_embedder.proj[1].weight.detach()                    # [D, 패치 특징 수]
            # 패딩 마스크 채널은 늘 0이라 그 특징의 가중치 열은 결과에 기여하지 않는다. 실제 채널의 특징만 쓴다
            # (특징 순서는 채널이 가장 바깥이라 실제 채널 것이 앞쪽에 연속으로 있다).
            self._patch_feats = cfg.in_channels * cfg.patch_spatial * cfg.patch_spatial * cfg.patch_temporal
            assert emb_w.shape[1] >= self._patch_feats
            self.register_buffer("edge_embed_w", emb_w.t()[: self._patch_feats].contiguous(), persistent=False)  # [d_in, d_out]
            self._patch_index = {}
            fin = ref.final_layer.linear.weight.detach()                      # [출력 특징 수, D]
            self.final_features = fin.shape[0]
            rows = -(-fin.shape[0] // (2 * P)) * 2 * P                        # attn_front_fm은 F/128이 짝수여야 한다
            padded = torch.zeros(rows, fin.shape[1], dtype=fin.dtype)
            padded[:fin.shape[0]] = fin
            self.register_buffer("edge_final_w", tile_weight(padded).contiguous(), persistent=False)
            self._patchify = ref.x_embedder.proj[0]                           # 파라미터가 없는 모듈이라 CPU 텐서에 그대로 쓴다

        ref.blocks = nn.ModuleList()          # 블록 가중치는 위 버퍼로 옮겼다
        self.ref = ref

    # ---- 커널 밖의 준비 단계

    def modulation(self, emb, lora):
        """emb [B, 1, D], lora [B, 1, 3D] -> ((1+scale), shift, gate) 각 [3N, B, D] float32.

        순서는 블록 i의 (셀프, 크로스, FFN)이 3i, 3i+1, 3i+2다.
        """
        if emb.shape[1] != 1:
            raise NotImplementedError("per-frame modulation (video) is not wired to the kernels yet")
        s = torch.nn.functional.silu(emb[:, 0])                       # [B, D]
        h = torch.matmul(self.mod_w1, s.transpose(0, 1))              # [3N, lora, B]
        m = torch.matmul(self.mod_w2, h).transpose(1, 2)              # [3N, B, 3D]
        m = m + lora[:, 0]
        shift, scale, gate = m.float().chunk(3, dim=-1)
        return (1 + scale).contiguous(), shift.contiguous(), gate.contiguous()

    def ffn_fp8_vectors(self, scale1p, shift, gate):
        """FFN 절반들의 변조 벡터 [N, B, D](CPU float32) -> 커널의 묶음 벡터 [N, 128, NV] float32.

        ffn_fp8_pack_vectors와 같은 배치를 블록 전체에 한 번에 만든다. 첫 층 입력의 배율 s1은
        |LN(x)| <= sqrt(D)에서 나오는 상한으로 정한다(넘칠 수 없다. FP8 버퍼는 넘치면 inf가 된다).
        """
        fmt = self.fp8_ffn.get("fmt", "e4m3")
        N, B, D = scale1p.shape
        H = self._ff_hidden
        s_w1 = torch.tensor([s[0] for s in self._ff_scales], dtype=torch.float32)
        s_w2 = torch.tensor([s[1] for s in self._ff_scales], dtype=torch.float32)
        s2 = torch.tensor([s[2] for s in self._ff_scales], dtype=torch.float32)
        m1 = b1 = m2 = b2 = None
        if self._ff_center:
            if self._ff_m is None or self._ff_m[0].shape != scale1p.shape:
                self._ff_m = (torch.zeros(N, B, D), torch.zeros(N, B, H), torch.zeros(N, B, H), torch.zeros(N, B, D))
            m1, b1, m2, b2 = self._ff_m
            shift = shift - m1                 # 첫 층 입력에서 m1을 뺀다(bias에 접힌다)
        bound = (math.sqrt(D) * 1.001 * scale1p.abs() + shift.abs()).amax(dim=(1, 2))        # [N]
        s1 = torch.exp2(torch.floor(torch.log2(FP8_MAX[fmt] / bound)))
        self._ff_s1 = s1

        def per_feature(v):          # [N, B, n] -> [N, 128, B * n/128], 열 = b * 타일 수 + 타일
            n = v.shape[-1] // P
            return v.reshape(N, B, n, P).permute(0, 3, 1, 2).reshape(N, P, B * n)

        def per_block(v, n):         # [N] -> [N, 128, n/128] (샘플과 무관한 벡터)
            return v.reshape(N, 1, 1).expand(N, P, n // P)

        parts = {"a1_scale": per_feature(scale1p * s1[:, None, None]), "a1_bias": per_feature(shift * s1[:, None, None]),
                 "o2_scale": per_feature(gate / (s_w2 * s2)[:, None, None]),
                 "o1_scale": per_block(1.0 / (s_w1 * s1), H), "a2_scale": per_block(s2, H)}
        if self._ff_center:
            # y1·o1_scale = W1·(h - m1)이므로 W1·m1을 그대로 더한다. 은닉값에서는 m2를 빼고, 출력에는 gate·W2·m2를 더한다.
            parts.update(o1_bias=per_feature(b1), a2_sub=per_feature(m2), o2_bias=per_feature(gate * b2))
        cols, nv = vec_columns(D // P, H // P, B, self._ff_center, self._ff_center, self._ff_center)
        out = torch.cat([parts[name] for name in cols], dim=2).contiguous()
        assert out.shape == (N, P, nv)
        return out

    def _ffn_vectors_for(self, key, scale1p, shift, gate):
        """블록 변조 벡터 [3N, B, D](장치) -> FFN 묶음 벡터(장치). key가 있으면 타임스텝별로 기억한다."""
        if self._ff_center:
            key = None                         # 빼는 벡터가 통과마다 바뀔 수 있어 기억하지 않는다
        hit = self._ffv_cache.get(key) if key is not None else None
        if hit is not None:
            return hit
        cpu = [t.float().cpu()[2::3] for t in (scale1p, shift, gate)]      # FFN 절반은 3i+2번째
        vecs = self.ffn_fp8_vectors(*cpu).to(scale1p.device)
        if key is not None:
            self._ffv_cache[key] = vecs
        return vecs

    def update_ffn_center(self, tokens_per_sample):
        """직전 통과의 토큰 합으로 FFN 두 층에서 뺄 벡터 m과 그 몫을 다시 정한다(fp8_ffn의 center).

        커널의 첫 층 합은 (h - m1_전)·s1의 합이라 배율을 되돌리고 m1_전을 더해 h의 평균을 얻는다. 둘째 층
        합은 은닉값 g의 합 그대로다. 몫 W1·m1, W2·m2는 원래 가중치로 CPU에서 계산한다.
        """
        if not self._ff_center or not self._ff_sums:
            return
        D, H = self._ff_w_cpu[0][0].shape[1], self._ff_hidden
        m1_old = self._ff_m[0]
        m1s, b1s, m2s, b2s = [], [], [], []
        for i, sums in enumerate(self._ff_sums):
            h_sum, g_sum = ffn_fp8_unpack_sums(sums.float().cpu().numpy(), D, H)
            m1 = torch.from_numpy(h_sum) / (tokens_per_sample * self._ff_s1[i]) + m1_old[i]
            m2 = torch.from_numpy(g_sum) / tokens_per_sample
            w1, w2 = self._ff_w_cpu[i]
            m1s.append(m1)
            b1s.append(m1 @ w1.t())
            m2s.append(m2)
            b2s.append(m2 @ w2.t())
        self._ff_m = tuple(torch.stack(v) for v in (m1s, b1s, m2s, b2s))
        self._ff_sums = []                 # 같은 합으로 두 번 갱신하지 않게 비운다

    def prepare_context(self, context):
        """context [B, N, Dc] -> 블록별 (k_T, v). 프롬프트가 바뀔 때만 다시 부른다."""
        context = context.to(self.ref.dtype)
        return [kv(context) for kv in self.context_kv]

    def _paired_cross_wq(self, i):
        """블록 i의 크로스 q 가중치를 짝 배치(attn_front_fm이 받는 행 순서)로. 처음 쓸 때 만들어 둔다."""
        if i not in self._ca_wq_paired:
            w = getattr(self, f"b{i}_ca_wq")
            self._ca_wq_paired[i] = permute_tiled_rows(w.cpu(), self._qk_order).to(w.device)
        return self._ca_wq_paired[i]

    # ---- 본체

    def _head(self, x, timesteps):
        """블록 앞 단계: 패치 임베딩, 타임스텝 임베딩, 변조 벡터. -> (x_T [D, B*L], 1+scale, shift, gate, emb, lora)."""
        ref = self.ref
        dtype = ref.dtype
        tokens, _ = ref.embed_input(x.to(dtype))
        B, L, D = tokens.shape
        emb, lora = ref.embed_timestep(timesteps, dtype)
        scale1p, shift, gate = self.modulation(emb, lora)
        x_T = tokens.reshape(B * L, D).transpose(0, 1).contiguous()
        return x_T, scale1p, shift, gate, emb, lora

    def _tail(self, x_T, emb, lora, batch: int, grid, crop):
        """블록 뒤 단계: 마지막 층과 패치 풀기. x_T [D, B*L] -> [B, C_out, T, H, W]."""
        ref = self.ref
        tokens = x_T.transpose(0, 1).reshape(batch, -1, x_T.shape[0])
        y = ref.final_layer(tokens.to(ref.dtype), emb, lora)
        return ref.unpatchify(y, grid)[:, :, :crop[0], :crop[1], :crop[2]]

    def _edge(self, which, *args):
        """블록 앞(0) 또는 뒤(1) 단계를 부른다. 컴파일하는 경우 만들기와 첫 호출은 잠금 안에서 한다."""
        if not self.compile_edges:
            return (self._head, self._tail)[which](*args)
        if self._edge_ready[which]:
            return self._edge_fns[which](*args)
        with _COMPILE_LOCK:
            if self._edge_fns is None:
                opts = dict(backend="neuron", fullgraph=True, dynamic=False)
                self._edge_fns = (torch.compile(self._head, **opts), torch.compile(self._tail, **opts))
            out = self._edge_fns[which](*args)
            self._edge_ready[which] = True
        return out

    def _rope_T(self, grid, device):
        """RoPE 표 [2, dh/2, L] fp32. 격자가 같으면 다시 만들지 않는다."""
        key = (tuple(grid), str(device))
        if key not in self._rope_cache:
            rope = self.ref.pos_embedder(*grid, device=device, fps=None)         # [2, L, dh/2] fp32
            self._rope_cache[key] = rope.transpose(1, 2).float().contiguous()
        return self._rope_cache[key]

    def forward(self, x, timesteps, context=None, context_kv=None):
        # 컴파일된 그래프는 텐서의 장치가 아니라 스레드의 "현재 장치"에서 실행된다(기본값 0).
        # 다른 논리 코어에 올린 실행기도 제 장치에서 돌도록 통과 동안 현재 장치를 맞춘다.
        neuron = getattr(torch, "neuron", None)
        if neuron is not None and x.device.type == "neuron":
            with neuron.device(x.device.index or 0):
                return self._forward(x, timesteps, context, context_kv)
        return self._forward(x, timesteps, context, context_kv)

    def _forward(self, x, timesteps, context=None, context_kv=None):
        cfg = self.ref.cfg
        B = x.shape[0]
        crop = tuple(x.shape[2:])
        p, pt = cfg.patch_spatial, cfg.patch_temporal
        grid = (-(-crop[0] // pt), -(-crop[1] // p), -(-crop[2] // p))
        x_T, scale1p, shift, gate, emb, lora = self._edge(0, x, timesteps)       # x_T [D, B*L]
        if context_kv is None:
            context_kv = self.prepare_context(context)
        x_T = self._blocks(x_T, B, grid, scale1p, shift, gate, context_kv)
        return self._edge(1, x_T, emb, lora, B, grid, crop)

    def _blocks(self, x_T, B, grid, scale1p, shift, gate, context_kv, tkey=None):
        """블록 전체. x_T [D, B*L] -> [D, B*L]. tkey는 타임스텝별로 기억할 것의 열쇠(없으면 매번 만든다)."""
        ff_vecs = self._ffn_vectors_for(tkey, scale1p, shift, gate) if self.fp8_ffn is not None else None
        f8 = self.fp8_ffn or {}
        ff_kw = dict(ff_n_prot1=f8.get("n_prot1", 0), ff_n_prot2=f8.get("n_prot2", 0),
                     ff_prot_mode=f8.get("prot_mode", "both"), ff_fmt=f8.get("fmt", "e4m3"))
        self._ff_sums = []
        rope_T = self._rope_T(grid, x_T.device)
        heads = B * self.num_heads
        # 융합 크로스 커널은 프롬프트 K/V를 SBUF에 통째로 둔다. context가 길어 들어가지 않으면 이 호출은
        # 세 커널 경로로 돈다(커널이 assert로 멈추게 두지 않는다).
        n_ctx = context_kv[0][0].shape[1]
        # fp32 잔차는 재적재·출력 칸이 커서 SBUF 계획이 다르다(판정은 커널의 계획 함수와 같아야 한다).
        x_bytes = 4 if x_T.dtype == torch.float32 else 2
        fused = self.fused_cross and cross_half_fits(x_T.shape[0], self.num_heads * self.head_dim, self.head_dim,
                                                     n_ctx, B, cores=self._lnc, x_bytes=x_bytes)
        self.last_cross_path = "fused" if fused else "three-kernel"

        for i in range(self.num_blocks):
            g = lambda name: getattr(self, f"b{i}_{name}")  # noqa: E731
            j = 3 * i
            k_T, v_t = context_kv[i]
            sa = (scale1p[j], shift[j], gate[j])
            ca = (scale1p[j + 1], shift[j + 1], gate[j + 1])
            ff = (scale1p[j + 2], shift[j + 2], gate[j + 2])
            hd = self.head_dim
            # 세 커널 경로가 받는 q 가중치는 짝 배치다. 융합용(행 순서 그대로)으로 올려 둔 경우에만 바꿔 온다.
            ca_wq = None if fused else (self._paired_cross_wq(i) if self.fused_cross else g("ca_wq"))
            if self.chain == "block" and ff_vecs is not None:
                if not fused:
                    raise NotImplementedError("the FP8 FFN block kernel is wired to the fused cross half only")
                x_T = dit_block_fused_fp8_fm(x_T, *sa, g("sa_wq"), g("sa_wk"), g("sa_wv"), g("sa_qn"), g("sa_kn"),
                                             rope_T, g("sa_wo"), *ca, g("ca_wq"), g("ca_qn"), g("ca_wo"), k_T, v_t,
                                             g("ca_cb"), g("ff_w1q"), g("ff_w2q"), ff_vecs[i], heads, head_dim=hd,
                                             self_score_max=self.c_self[i], eps=self.eps, batch=B,
                                             ff_center=self._ff_center, attn=self.attention, **ff_kw)
                if self._ff_center:
                    x_T, sums = x_T
                    self._ff_sums.append(sums)
                continue
            if self.chain == "block":
                self_args = (x_T, *sa, g("sa_wq"), g("sa_wk"), g("sa_wv"), g("sa_qn"), g("sa_kn"), rope_T, g("sa_wo"))
                ffn_args = (*ff, g("ff_w1"), g("ff_w2"))
                if fused:
                    x_T = dit_block_fused_fm(*self_args, *ca, g("ca_wq"), g("ca_qn"), g("ca_wo"), k_T, v_t, g("ca_cb"),
                                             *ffn_args, heads, head_dim=hd, self_score_max=self.c_self[i],
                                             eps=self.eps, attn=self.attention)
                else:
                    x_T = dit_block_fm(*self_args, *ca, ca_wq, g("ca_qn"), k_T, v_t, g("ca_wo"),
                                       *ffn_args, heads, head_dim=hd, self_score_max=self.c_self[i],
                                       cross_score_max=self.c_cross[i], eps=self.eps)
                continue

            # 셀프 어텐션 절반
            if self.chain == "half":
                x_T = self_half_fm(x_T, *sa, g("sa_wq"), g("sa_wk"), g("sa_wv"), g("sa_qn"), g("sa_kn"), rope_T,
                                   g("sa_wo"), heads, head_dim=hd, score_max=self.c_self[i], eps=self.eps)
            else:
                q, k, v = attn_front_fm(x_T, sa[0], sa[1], g("sa_wq"), g("sa_wk"), g("sa_wv"),
                                        g("sa_qn"), g("sa_kn"), rope_T, head_dim=hd, eps=self.eps)
                o = attention_fm(q, k, v, heads, score_max=self.c_self[i])
                x_T = attn_back_fm(x_T, o, sa[2], g("sa_wo"))

            # 크로스 어텐션 절반
            if fused:
                x_T = cross_half_fm(x_T, *ca, g("ca_wq"), g("ca_qn"), g("ca_wo"), k_T, v_t, g("ca_cb"),
                                    head_dim=hd, eps=self.eps)
            elif self.chain == "half":
                x_T = cross_half_chain_fm(x_T, *ca, ca_wq, g("ca_qn"), k_T, v_t, g("ca_wo"), heads,
                                          head_dim=hd, score_max=self.c_cross[i], eps=self.eps)
            else:
                q = attn_front_fm(x_T, ca[0], ca[1], wq_t=ca_wq, q_norm_w=g("ca_qn"), head_dim=hd, eps=self.eps)
                # 출력이 하나뿐인 커널은 PyTorch 쪽에서 튜플이 아니라 텐서 하나로 돌아온다.
                if isinstance(q, (tuple, list)):
                    q = q[0]
                o = attention_fm(q, k_T, v_t, heads, score_max=self.c_cross[i])
                x_T = attn_back_fm(x_T, o, ca[2], g("ca_wo"))

            # FFN 절반
            if ff_vecs is not None:
                if self._ff_center:
                    raise NotImplementedError("fp8_ffn center is wired to chain='block' only")
                x_T = ffn_half_fp8_fm(x_T, g("ff_w1q"), g("ff_w2q"), ff_vecs[i], batch=B, eps=self.eps,
                                      fmt=ff_kw["ff_fmt"], n_prot1=ff_kw["ff_n_prot1"], n_prot2=ff_kw["ff_n_prot2"],
                                      prot_mode=ff_kw["ff_prot_mode"])
            else:
                x_T = ffn_half_fm(x_T, *ff, g("ff_w1"), g("ff_w2"), eps=self.eps)

        if self._ff_center and f8.get("center_auto", True):
            self.update_ffn_center(x_T.shape[1] // B)
        return x_T

    # ---- 블록 앞뒤 단계를 커널로 하는 경로

    def _tmod(self, timesteps):
        """타임스텝에만 의존하는 것: 블록별 (1+scale, shift, gate) [3N, B, D]와 마지막 층의 (1+scale, shift) [B, D]."""
        ref = self.ref
        emb, lora = ref.embed_timestep(timesteps, ref.dtype)
        scale1p, shift, gate = self.modulation(emb, lora)
        fl = ref.final_layer
        m = fl.adaln_modulation(emb)
        if lora is not None:
            m = m + lora[..., : 2 * fl.dim]
        f_shift, f_scale = m[:, 0].float().chunk(2, dim=-1)
        return scale1p, shift, gate, (1 + f_scale).contiguous(), f_shift.contiguous()

    def timestep_modulation(self, timesteps):
        """timesteps(CPU 텐서 [B]) -> _tmod 결과. 같은 타임스텝이면 기억해 둔 것을 돌려준다."""
        key = tuple(float(t) for t in timesteps)
        hit = self._tmod_cache.get(key)
        if hit is not None:
            return hit
        self.tmod_misses += 1
        dev = self.mod_w1.device
        t_dev = timesteps.to(dev, torch.float32).contiguous()
        if self.compile_edges:
            with _COMPILE_LOCK:
                if self._tmod_fn is None:
                    self._tmod_fn = torch.compile(self._tmod, backend="neuron", fullgraph=True, dynamic=False)
                out = self._tmod_fn(t_dev)
        else:
            out = self._tmod(t_dev)
        self._tmod_cache[key] = tuple(out)
        if self.fp8_ffn is not None and not self._ff_center:
            self._ffn_vectors_for(key, out[0], out[1], out[2])      # FFN 묶음 벡터도 같이 만들어 둔다
        return self._tmod_cache[key]

    def patchify_cpu(self, x):
        """x [B, C, T, H, W] (CPU) -> (패치 [패치 특징 수, B*L] 특징 우선, 격자, 원래 크기). embed_input의 선형층 앞부분.

        자르는 순서는 기준 구현의 _Patchify를 번호 텐서에 한 번 적용해 색인으로 만들어 두고, 그다음부터는
        색인 한 번으로 끝낸다(크기별로 기억).
        """
        cfg = self.ref.cfg
        crop = tuple(x.shape[2:])
        p, pt = cfg.patch_spatial, cfg.patch_temporal
        pad = ((-x.shape[4]) % p, (-x.shape[3]) % p, (-x.shape[2]) % pt)
        if any(pad):
            x = torch.nn.functional.pad(x, (0, pad[0], 0, pad[1], 0, pad[2]), mode="circular")
        B = x.shape[0]
        key = tuple(x.shape[1:])
        if key not in self._patch_index:
            numbers = torch.arange(x[0].numel()).reshape(1, *key)
            tok = self._patchify(numbers)                                # [1, T', H', W', 특징]
            grid = tuple(tok.shape[1:4])
            self._patch_index[key] = (tok.reshape(-1, tok.shape[-1]).t().contiguous().reshape(-1), grid)
        index, grid = self._patch_index[key]
        # 색인은 float32에서 한다(CPU의 bf16 연산은 느리다: 같은 색인이 0.31 ms 대 0.68 ms). 자료형은 올릴 때 바꾼다.
        patches = x.reshape(B, -1).index_select(1, index).reshape(B, self._patch_feats, -1)      # [B, 특징, L]
        return patches.permute(1, 0, 2).reshape(self._patch_feats, -1), grid, crop

    def forward_cpu(self, x, timesteps, context_kv):
        """x [B, C, T, H, W], timesteps [B] (CPU 텐서) -> [B, C_out, T, H, W] (CPU float32). kernel_edges=True일 때 쓴다."""
        dev = self.mod_w1.device
        dtype = self.ref.dtype
        B = x.shape[0]
        patches_T, grid, crop = self.patchify_cpu(x)
        neuron = getattr(torch, "neuron", None)
        if neuron is None or dev.type != "neuron":
            raise RuntimeError("forward_cpu needs the runner on a neuron device")
        with neuron.device(dev.index or 0):
            scale1p, shift, gate, f_s1p, f_shift = self.timestep_modulation(timesteps)
            embed = embed_fp32_fm if self.residual == "fp32" else gemm_fm
            x_T = embed(patches_T.to(dev, dtype).contiguous(), self.edge_embed_w)             # [D, B*L]
            if isinstance(x_T, (tuple, list)):
                x_T = x_T[0]
            x_T = self._blocks(x_T, B, grid, scale1p, shift, gate, context_kv,
                               tkey=tuple(float(t) for t in timesteps))
            # 블록을 지난 잔차의 dtype이 고른 것과 같아야 한다(커널은 x_T의 dtype을 따르므로 어디선가 바뀌면 여기서 잡힌다)
            want = torch.float32 if self.residual == "fp32" else dtype
            if x_T.dtype != want:
                raise RuntimeError(f"residual stream is {x_T.dtype}, expected {want}")
            self.last_residual_dtype = x_T.dtype
            y_T = attn_front_fm(x_T, f_s1p, f_shift, wv_t=self.edge_final_w, layout="global", v_layout="feature",
                                eps=self.ref.final_layer.eps)                                  # [패딩한 특징, B*L]
            if isinstance(y_T, (tuple, list)):
                y_T = y_T[0]
            y = y_T.cpu()                                   # bf16 그대로 내려받는다(장치에서 float로 바꾸면 전송량이 두 배다)
        # 필요한 행만 잘라낸 뒤 float로 바꾼다(전체를 먼저 바꾸면 0.42 ms, 자른 뒤면 0.01 ms).
        y = y[: self.final_features].float().t().reshape(B, -1, self.final_features)
        return self.ref.unpatchify(y, grid)[:, :, :crop[0], :crop[1], :crop[2]]


    def summary(self) -> dict:
        def one(cs):
            return {"score_max_values": sorted({round(c, 3) for c in cs if c is not None}),
                    "general_path_blocks": [i for i, c in enumerate(cs) if c is None]}
        return {"self_attn": one(self.c_self), "cross_attn": one(self.c_cross)}
