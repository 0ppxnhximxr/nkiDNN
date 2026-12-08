"""Anima(Cosmos-Predict2 계열) 모델 배선: 명세 기반 실행기(nkidnn/models/spec_runner.py)가 쓰는 가중치·변조·RoPE·
프롬프트 K/V·앞뒤 단계를 기준 구현(nkidnn/models/cosmos_predict2.py)에서 만든다.

모델에 대한 지식(모듈 이름, AdaLN-LoRA 변조 식, (shift, scale, gate) 순서, 3D RoPE, 크로스 context K/V, 패치
자르기·풀기, 마지막 층)은 이 파일에만 있다. 실행기와 커널은 모델을 모른다.

텐서는 지금 실행기(KernelDiT(chain="block", fused_cross=True, attention="a2", kernel_edges=True,
compile_edges=True))가 만드는 것과 같은 연산 순서로 만든다. 블록 커널(block_gen_fm)이 dit_block_fused_fm과 같은
바이트를 내므로(L-T2 칩 대조) 통과 출력도 같아야 한다(L-T4 칩 대조). 같은 연산을 옮겨 적은 것이고 runner.py를
import하지 않는다(그 파일은 회귀 기준이라 고치지 않고, 나중에 지울 수 있게 의존하지 않는다).
"""

import dataclasses
import os

import torch
import torch.nn.functional as F
from torch import nn

from nkidnn.kernels.attn_proj import attn_front_fm, attn_qk_row_order, attn_v_group
from nkidnn.kernels.block import embed_fp32_fm
from nkidnn.kernels.block_gen import kcall
from nkidnn.kernels.cross_half import cross_round_score_max
from nkidnn.kernels.gemm import gemm_fm
from nkidnn.models.kernelized import _score_bounds, block_score_max, shared_score_max, tile_weight
from nkidnn.models.spec_runner import _COMPILE_LOCK, Pass
from nkidnn.models.specs.anima import block_spec_from_config

P = 128

# torch.compile의 백엔드 등록과 첫 그래프 컴파일은 스레드에 안전하지 않다(장치마다 스레드를 두는 MultiCoreDiT에서
# 두 배선이 동시에 처음 컴파일하면 "duplicate name: neuron"으로 죽는다). 실행기와 같은 잠금(_COMPILE_LOCK)을 쓴다.


# ---------------------------------------------------------------- 컴파일러 경로의 절반(순수 torch, 실행기가 컴파일한다)
#
# 커널 배치 가중치(타일)를 그래프 안에서 되돌려 기준 구현과 같은 식으로 계산한다. 정규화·변조·RoPE·잔차는 fp32,
# 행렬곱과 SDPA 입력은 bf16(커널과 같은 자리에서 반올림). 계획기가 커널로 못 보낸 절반만 이 경로를 쓴다.

def _untile(w_t):
    """tile_weight(W) [d_out/128, 128, d_in/128, 128](토큰 우선 v 배치 [F/G, 128, D/128, G]도) -> W [d_out, d_in]."""
    o, p, k, i = w_t.shape
    return w_t.permute(0, 3, 2, 1).reshape(o * i, k * p)


def _ln_mod(x_T, s1p, shift, batch, eps):
    """affine 없는 LayerNorm(특징 축) 뒤 샘플별 (1+scale), shift. -> (x fp32 [D, B, L], h fp32 [D, B*L])."""
    D, T = x_T.shape
    x = x_T.float().reshape(D, batch, T // batch)
    xc = x - x.mean(0, keepdim=True)
    h = xc * torch.rsqrt((xc * xc).mean(0, keepdim=True) + eps)
    h = h * s1p.float().t().reshape(D, batch, 1) + shift.float().t().reshape(D, batch, 1)
    return x, h.reshape(D, T)


def _gate_residual(x, y_T, gate, batch, dtype):
    D = x.shape[0]
    out = x + gate.float().t().reshape(D, batch, 1) * y_T.reshape(D, batch, -1)
    return out.reshape(D, -1).to(dtype)


def _head_rms(t, w, eps):
    """t [heads, dh, n] fp32: head마다 dh 축 RMSNorm 후 가중치 [dh]."""
    return t * torch.rsqrt((t * t).mean(1, keepdim=True) + eps) * w.float().reshape(1, -1, 1)


def anima_ffn_half(x_T, s1p, shift, gate, w1_t, w2_t, batch, eps):
    """FFN 절반: x + gate * W2 GELU(erf)(W1 (LN(x)(1+scale) + shift))."""
    x, h = _ln_mod(x_T, s1p, shift, batch, eps)
    a = F.gelu((_untile(w1_t) @ h.to(torch.bfloat16)).float())
    y = (_untile(w2_t) @ a.to(torch.bfloat16)).float()
    return _gate_residual(x, y, gate, batch, x_T.dtype)


def anima_self_half(x_T, s1p, shift, gate, wq_t, wk_t, wv_t, qn, kn, wo_t, rope_T, qk_inv, batch, heads, eps, qk_eps):
    """셀프 어텐션 절반: q·k head별 RMSNorm, split-half RoPE(fp32 적용 후 bf16), SDPA, 출력 투영, gate·잔차.
    wq_t, wk_t의 행은 attn_qk_row_order로 바뀌어 있어 qk_inv(역순열)로 되돌린다."""
    D, T = x_T.shape
    L = T // batch
    x, h = _ln_mod(x_T, s1p, shift, batch, eps)
    hb = h.to(torch.bfloat16)
    F_ = wq_t.shape[0] * wq_t.shape[3]
    dh = F_ // heads
    half = dh // 2

    def qk(w_t, nw):
        t = (_untile(w_t).index_select(0, qk_inv) @ hb).float().reshape(heads, dh, T)
        t = _head_rms(t, nw, qk_eps).reshape(heads, dh, batch, L)
        c, s = rope_T[0].float().reshape(1, half, 1, L), rope_T[1].float().reshape(1, half, 1, L)
        a, b = t[:, :half], t[:, half:]
        t = torch.cat((a * c - b * s, b * c + a * s), 1)
        return t.to(torch.bfloat16).permute(2, 0, 3, 1)                       # [B, heads, L, dh]
    q, k = qk(wq_t, qn), qk(wk_t, kn)
    v = (_untile(wv_t) @ hb).to(torch.bfloat16).reshape(heads, dh, batch, L).permute(2, 0, 3, 1)
    o = F.scaled_dot_product_attention(q, k, v)                                # [B, heads, L, dh]
    o_T = o.permute(1, 3, 0, 2).reshape(F_, T)
    y = (_untile(wo_t) @ o_T.to(torch.bfloat16)).float()
    return _gate_residual(x, y, gate, batch, x_T.dtype)


def anima_cross_half(x_T, s1p, shift, gate, wq_t, qn, wo_t, k_T, v, batch, heads, eps, qk_eps):
    """크로스 어텐션 절반: q head별 RMSNorm, 프롬프트 K/V(k_T [B*F, N], v [N, B*F]), SDPA, 출력 투영, gate·잔차.
    wq_t는 행 순서를 바꾸지 않은 tile_weight(W)(융합 크로스 커널의 배치)."""
    D, T = x_T.shape
    L = T // batch
    x, h = _ln_mod(x_T, s1p, shift, batch, eps)
    F_ = wq_t.shape[0] * wq_t.shape[3]
    dh = F_ // heads
    N = k_T.shape[1]
    q = (_untile(wq_t) @ h.to(torch.bfloat16)).float().reshape(heads, dh, T)
    q = _head_rms(q, qn, qk_eps).to(torch.bfloat16).reshape(heads, dh, batch, L).permute(2, 0, 3, 1)
    k = k_T.reshape(batch, heads, dh, N).permute(0, 1, 3, 2)
    vv = v.reshape(N, batch, heads, dh).permute(1, 2, 0, 3)
    o = F.scaled_dot_product_attention(q, k, vv)
    o_T = o.permute(1, 3, 0, 2).reshape(F_, T)
    y = (_untile(wo_t) @ o_T.to(torch.bfloat16)).float()
    return _gate_residual(x, y, gate, batch, x_T.dtype)


def _tile_v_weight_token_major(w):
    """v_proj.weight [F, D] -> 토큰 우선 V용 [F/G, 128, D/128, G](attn_proj.attn_tile_v_weight_tm의 torch 판)."""
    f, d = w.shape
    g = attn_v_group(f)
    assert d % P == 0, "d_in must be a multiple of 128"
    return w.reshape(f // g, g, d // P, P).permute(0, 3, 2, 1).contiguous()


def _permute_tiled_rows(w_t, order):
    """tile_weight(W) [F/128, 128, D/128, 128] -> tile_weight(W[order]). 가중치 행 순서만 바꾼다."""
    ft, p, kt, _ = w_t.shape
    rows = w_t.permute(0, 3, 1, 2).reshape(ft * p, p, kt)
    rows = rows.index_select(0, order)
    return rows.reshape(ft, p, p, kt).permute(0, 2, 3, 1).contiguous()


class _ContextKV(nn.Module):
    """크로스 어텐션의 K, V(프롬프트당 한 번). 결과는 어텐션 커널이 받는 배치 k_T [B*F, N], v [N, B*F]."""

    def __init__(self, half):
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


class AnimaWiring(nn.Module):
    """ref(CPU의 기준 모델, CosmosPredict2DiT)에서 커널 입력을 만든다. 만든 뒤 .to("neuron")으로 옮긴다.

    ref의 블록 가중치는 커널 배치의 버퍼로 옮겨지고 ref.blocks는 비워진다(장치 메모리를 두 번 쓰지 않게).
    residual: 잔차 스트림 dtype("bf16" / "fp32"). compile_edges: 타임스텝 변조를 그래프 하나로 컴파일한다.
    window, constants: 어텐션 빠른 경로 상수(블록별 "block" 또는 공용 "shared"). KernelDiT와 같다.
    """

    def __init__(self, ref, residual="bf16", compile_edges=True, window=59.0, constants="block"):
        super().__init__()
        cfg = ref.cfg
        if cfg.extra_per_block_abs_pos_emb:
            raise NotImplementedError("extra per-block position embedding is not wired to the kernels yet")
        if residual not in ("bf16", "fp32"):
            raise ValueError("residual must be 'bf16' or 'fp32'")
        self.residual = residual
        self.compile_edges = compile_edges
        self.num_heads, self.head_dim = cfg.num_heads, cfg.head_dim
        self.num_blocks = len(ref.blocks)
        self.lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
        self.spec = block_spec_from_config(cfg, residual=residual)
        eps = {float(b.mlp.eps) for b in ref.blocks} | {float(b.self_attn.eps) for b in ref.blocks}
        if eps != {float(cfg.norm_eps)}:
            raise NotImplementedError(f"block LayerNorm eps {sorted(eps)} differ from cfg.norm_eps {cfg.norm_eps}")
        feats = cfg.num_heads * cfg.head_dim
        order = torch.tensor(attn_qk_row_order(feats, cfg.head_dim))
        self._qk_order = order
        self.register_buffer("qk_inv", torch.argsort(order), persistent=False)       # 컴파일러 경로가 행 순서를 되돌린다
        self._ca_wq_paired = {}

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
                "sa_wv": _tile_v_weight_token_major(sa.v_proj.weight.detach()),
                "sa_qn": sa.q_norm.weight.detach().float(),
                "sa_kn": sa.k_norm.weight.detach().float(),
                "sa_wo": tile_weight(sa.output_proj.weight.detach()),
                # 융합 크로스 커널은 RoPE가 없어 q 가중치의 행 순서를 바꾸지 않는다(세 커널 경로는 _paired_cross_wq).
                "ca_wq": tile_weight(ca.q_proj.weight.detach()),
                "ca_qn": ca.q_norm.weight.detach().float(),
                "ca_wo": tile_weight(ca.output_proj.weight.detach()),
                "ff_w1": tile_weight(ff.layer1.weight.detach()),
                "ff_w2": tile_weight(ff.layer2.weight.detach()),
            }
            if self.c_cross[i] is not None:
                # 융합 크로스 커널의 실행 중 exp 오프셋 -C'(C를 ln2 배수로 올린 값)
                buf["ca_cb"] = torch.tensor([-cross_round_score_max(self.c_cross[i])], dtype=torch.float32)
            for name, tensor in buf.items():
                self.register_buffer(f"b{i}_{name}", tensor.contiguous(), persistent=False)
        self.register_buffer("mod_w1", torch.stack(mod_w1), persistent=False)     # [3N, lora, D]
        self.register_buffer("mod_w2", torch.stack(mod_w2), persistent=False)     # [3N, 3D, lora]
        self.context_kv = nn.ModuleList(_ContextKV(blk.cross_attn) for blk in ref.blocks)

        emb_w = ref.x_embedder.proj[1].weight.detach()                     # [D, 패치 특징 수]
        # 패딩 마스크 채널은 늘 0이라 그 특징의 가중치 열은 결과에 기여하지 않는다. 실제 채널의 특징만 쓴다.
        self._patch_feats = cfg.in_channels * cfg.patch_spatial * cfg.patch_spatial * cfg.patch_temporal
        assert emb_w.shape[1] >= self._patch_feats
        self.register_buffer("edge_embed_w", emb_w.t()[: self._patch_feats].contiguous(), persistent=False)
        self._patch_index = {}
        fin = ref.final_layer.linear.weight.detach()                       # [출력 특징 수, D]
        self.final_features = fin.shape[0]
        rows = -(-fin.shape[0] // (2 * P)) * 2 * P                         # attn_front_fm은 F/128이 짝수여야 한다
        padded = torch.zeros(rows, fin.shape[1], dtype=fin.dtype)
        padded[:fin.shape[0]] = fin
        self.register_buffer("edge_final_w", tile_weight(padded).contiguous(), persistent=False)
        self._patchify = ref.x_embedder.proj[0]
        self._rope_cache = {}
        self._tmod_fn = None
        self._tmod_cache = {}
        self.tmod_misses = 0
        ref.blocks = nn.ModuleList()          # 블록 가중치는 위 버퍼로 옮겼다
        self.ref = ref

    # ---------------------------------------------------------------- 실행기가 부르는 면

    @property
    def device(self):
        return self.mod_w1.device

    def block_spec(self, i):
        """블록 i의 명세. 크로스 상수가 창을 넘는 블록은 융합 크로스를 쓸 수 없다(빠른 경로만 있다)."""
        if self.c_cross[i] is None:
            h = self.spec.halves
            return dataclasses.replace(self.spec, halves=(h[0], dataclasses.replace(h[1], fused=False), h[2]))
        return self.spec

    def self_score_max(self, i):
        return self.c_self[i]

    def cross_score_max(self, i):
        return self.c_cross[i]

    def prepare_context(self, context):
        """context [B, N, Dc] -> 블록별 (k_T, v). 프롬프트가 바뀔 때만 다시 부른다."""
        context = context.to(self.ref.dtype)
        return [kv(context) for kv in self.context_kv]

    @staticmethod
    def n_ctx(context_kv):
        return int(context_kv[0][0].shape[1])

    def modulation(self, emb, lora):
        """emb [B, 1, D], lora [B, 1, 3D] -> ((1+scale), shift, gate) 각 [3N, B, D] float32. 블록 i의 (셀프, 크로스,
        FFN)이 3i, 3i+1, 3i+2다."""
        if emb.shape[1] != 1:
            raise NotImplementedError("per-frame modulation (video) is not wired to the kernels yet")
        s = torch.nn.functional.silu(emb[:, 0])                       # [B, D]
        h = torch.matmul(self.mod_w1, s.transpose(0, 1))              # [3N, lora, B]
        m = torch.matmul(self.mod_w2, h).transpose(1, 2)              # [3N, B, 3D]
        m = m + lora[:, 0]
        shift, scale, gate = m.float().chunk(3, dim=-1)
        return (1 + scale).contiguous(), shift.contiguous(), gate.contiguous()

    def _tmod(self, timesteps):
        """타임스텝에만 의존하는 것: 블록별 (1+scale, shift, gate) [3N, B, D], 마지막 층 (1+scale, shift) [B, D]."""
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
        t_dev = timesteps.to(self.device, torch.float32).contiguous()
        if self.compile_edges:
            with _COMPILE_LOCK:
                if self._tmod_fn is None:
                    self._tmod_fn = torch.compile(self._tmod, backend="neuron", fullgraph=True, dynamic=False)
                out = self._tmod_fn(t_dev)
        else:
            out = self._tmod(t_dev)
        self._tmod_cache[key] = tuple(out)
        return self._tmod_cache[key]

    def patchify_cpu(self, x):
        """x [B, C, T, H, W] (CPU) -> (패치 [패치 특징 수, B*L] 특징 우선, 격자, 원래 크기)."""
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
        # 색인은 float32에서 한다(CPU의 bf16 연산은 느리다). 자료형은 올릴 때 바꾼다.
        patches = x.reshape(B, -1).index_select(1, index).reshape(B, self._patch_feats, -1)      # [B, 특징, L]
        return patches.permute(1, 0, 2).reshape(self._patch_feats, -1), grid, crop

    def embed(self, patches_T):
        """패치 [특징, B*L] (CPU) -> 잔차 x_T [D, B*L] (장치, 잔차 dtype)."""
        embed = embed_fp32_fm if self.residual == "fp32" else gemm_fm
        x_T = kcall(embed, patches_T.to(self.device, self.ref.dtype).contiguous(), self.edge_embed_w)
        return x_T[0] if isinstance(x_T, (tuple, list)) else x_T

    def residual_dtype(self):
        return torch.float32 if self.residual == "fp32" else self.ref.dtype

    def rope(self, grid):
        """RoPE 표 [2, dh/2, L] fp32. 격자가 같으면 다시 만들지 않는다."""
        key = (tuple(grid), str(self.device))
        if key not in self._rope_cache:
            rope = self.ref.pos_embedder(*grid, device=self.device, fps=None)       # [2, L, dh/2] fp32
            self._rope_cache[key] = rope.transpose(1, 2).float().contiguous()
        return self._rope_cache[key]

    def _paired_cross_wq(self, i):
        """블록 i의 크로스 q 가중치를 짝 배치(attn_front_fm이 받는 행 순서)로. 세 커널 경로에서만 쓴다."""
        if i not in self._ca_wq_paired:
            w = getattr(self, f"b{i}_ca_wq")
            self._ca_wq_paired[i] = _permute_tiled_rows(w.cpu(), self._qk_order).to(w.device)
        return self._ca_wq_paired[i]

    def half_tensors(self, i, h, half_spec, mods, context_kv):
        """블록 i 절반 h(0 셀프, 1 크로스, 2 FFN)의 텐서 자리 {자리 이름: 텐서}(block_gen_fm의 h{j}_<이름>)."""
        scale1p, shift, gate = mods[0], mods[1], mods[2]
        j = 3 * i + h
        out = {"s1p": scale1p[j], "shift": shift[j], "gate": gate[j]}

        def g(name):
            return getattr(self, f"b{i}_{name}")
        if h == 0:
            out.update(wq=g("sa_wq"), wk=g("sa_wk"), wv=g("sa_wv"), qn=g("sa_qn"), kn=g("sa_kn"), wo=g("sa_wo"))
        elif h == 1:
            k_T, v_t = context_kv[i]
            out.update(qn=g("ca_qn"), wo=g("ca_wo"), kT=k_T, v=v_t)
            if half_spec.fused:
                out.update(wq=g("ca_wq"), cb=g("ca_cb"))
            else:
                out["wq"] = self._paired_cross_wq(i)
        else:
            out.update(w1=g("ff_w1"), w2=g("ff_w2"))
        return out

    def begin_pass(self, x, timesteps, context_kv):
        """통과의 시작: x [B, C, T, H, W] (CPU) -> Pass(잔차 [D, B*L], 변조, RoPE 격자, context 길이)."""
        patches_T, grid, crop = self.patchify_cpu(x)
        mods = self.timestep_modulation(timesteps)
        B = int(x.shape[0])
        return Pass(x_T=self.embed(patches_T), batch=B, mods=mods, grid=grid, n_ctx=self.n_ctx(context_kv),
                    state=(B, grid, crop))

    def end_pass(self, x_T, p):
        """통과의 끝: 마지막 층 -> [B, C_out, T, H, W] float32 (CPU)."""
        B, grid, crop = p.state
        return self.unpatchify_cpu(self.final(x_T, p.mods), B, grid, crop)

    def half_function(self, i, h, half_spec, mods, context_kv, grid):
        """컴파일러 경로: 블록 i 절반 h의 (순수 torch 함수, 인자, 키워드). 실행기가 장치에서 컴파일해 돌린다."""
        j = 3 * i + h
        s1p, shift, gate = mods[0][j], mods[1][j], mods[2][j]
        B = int(s1p.shape[0])

        def g(name):
            return getattr(self, f"b{i}_{name}")
        if h == 0:
            return anima_self_half, (s1p, shift, gate, g("sa_wq"), g("sa_wk"), g("sa_wv"), g("sa_qn"), g("sa_kn"),
                                     g("sa_wo"), self.rope(grid), self.qk_inv, B, self.num_heads,
                                     float(half_spec.norm_eps), float(half_spec.qk_norm_eps)), {}
        if h == 1:
            k_T, v_t = context_kv[i]
            return anima_cross_half, (s1p, shift, gate, g("ca_wq"), g("ca_qn"), g("ca_wo"), k_T, v_t, B,
                                      self.num_heads, float(half_spec.norm_eps), float(half_spec.qk_norm_eps)), {}
        return anima_ffn_half, (s1p, shift, gate, g("ff_w1"), g("ff_w2"), B, float(half_spec.norm_eps)), {}

    def final(self, x_T, mods):
        """마지막 층(LayerNorm·변조·선형층) -> CPU 텐서 [패딩한 특징, B*L] bf16."""
        f_s1p, f_shift = mods[3], mods[4]
        y_T = kcall(attn_front_fm, x_T, f_s1p, f_shift, wv_t=self.edge_final_w, layout="global", v_layout="feature",
                    eps=self.ref.final_layer.eps)
        if isinstance(y_T, (tuple, list)):
            y_T = y_T[0]
        return y_T.cpu()                      # bf16 그대로 내려받는다(장치에서 float로 바꾸면 전송량이 두 배)

    def unpatchify_cpu(self, y, batch, grid, crop):
        """[패딩한 특징, B*L] (CPU) -> [B, C_out, T, H, W] float32. 필요한 행만 잘라낸 뒤 float로 바꾼다."""
        y = y[: self.final_features].float().t().reshape(batch, -1, self.final_features)
        return self.ref.unpatchify(y, grid)[:, :, :crop[0], :crop[1], :crop[2]]

    def summary(self):
        def one(cs):
            return {"score_max_values": sorted({round(c, 3) for c in cs if c is not None}),
                    "general_path_blocks": [i for i, c in enumerate(cs) if c is None]}
        return {"self": one(self.c_self), "cross": one(self.c_cross), "residual": self.residual,
                "compile_edges": self.compile_edges}
