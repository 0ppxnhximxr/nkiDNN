"""MOSS-Image 모델 배선: 명세 기반 실행기(nkidnn/models/spec_runner.py의 SpecRunner)가 쓰는 가중치·변조·RoPE 표·
텍스트 경로·앞뒤 단계를 기준 구현(nkidnn/models/moss_image.py)에서 만든다. 모델에 대한 지식은 이 파일과 명세 파일
(nkidnn/models/specs/moss_image.py)에만 있다. 커널과 실행기는 모델을 모른다. 실행기는 SpecRunner 그대로다.

통과 하나(배치 1. MOSS는 조건·비조건 통과가 길이도 블록 수도 달라 따로 부른다. SpecRunner.forward_cpu):

    begin_pass: 잡음 latent [1, 128, H, W] --(CPU: 특징 우선으로 펼치기)--> [128, H·W]
        --(moss_embed_fm: gemm_fm + bias, fp32 출력)--> 이미지 토큰 [D, H·W] fp32
        텍스트 토큰 [D, Lb] fp32(프롬프트당 한 번, prepare_context가 만든다. Lb는 버킷 길이, 버킷이 없으면 실제 길이 L)를
        뒤에 잇는다 -> x_T [D, H·W + Lb]. 버킷이면 키 마스크 [1, H·W + Lb](채운 텍스트 토큰만 0)와 꼬리 길이.
    블록: 결합 블록 42개(skip_blocks 빼고): block_gen_fm(MOSS 결합 블록 명세, 계획기의 일정) - 실행기의 run_blocks
    end_pass: 마지막 층(이미지 토큰만) attn_front_fm(v만, RMSNorm, 특징 우선) -> [256, H·W] bf16 -> 앞 128행
        -> [1, 128, H, W]

버킷(buckets): 텍스트를 버킷 길이로 0을 채워(텍스트 인코더 출력에 0행) 같은 버킷의 프롬프트가 같은 커널을 쓰게 한다.
결합 블록과 텍스트 블록의 셀프 어텐션 명세에 key_mask가 켜진다. 결합 블록은 block_gen_fm의 키 마스크(attn_front_fm이
채운 토큰의 k·v를 0으로, attention2_fm이 분모에서 뺀다), 텍스트 블록의 어텐션 절반(컴파일러 경로)은 SDPA의 키 마스크다.
RoPE의 이미지 f 좌표는 실제 길이 L이고 텍스트 토큰 j의 f는 j다(채운 토큰은 L 이상). 채운 토큰(query)의 출력은 버리지만
값이 유한해야 한다: 키 마스크는 곱으로 0을 만들어서 채운 토큰의 잔차가 inf·NaN이 되면 다음 블록에서 유효 토큰까지
번진다(그러면 출력 검사 check_finite가 잡는다).

배선이 만드는 것:

- 가중치 배치: q·k는 attn_qk_row_order로 행 순서를 바꿔 타일링, v는 토큰 우선 타일, o는 타일, W_ug(앞 절반 u, 뒤
  절반 g)는 glu_tile_weight 배치(타일 2j = g_j, 2j+1 = u_j), W_down은 타일. q·k 정규화 가중치는 fp32 [128](원래 순서).
- 공유 변조(스펙 6.2, 호스트): time MLP와 변조 선형층을 CPU에서 FP32로 계산하고(가중치는 BF16 값을 FP32로),
  정규화 가중치를 접는다: 절반 a의 scale1p = norm1_w · (1 + scale_a), 절반 f는 norm2_w · (1 + scale_f), 마지막 층은
  final_norm_w · (1 + head_scale). 42블록의 shift, gate는 같은 벡터다. 타임스텝 값으로 기억한다.
- RoPE 표: moss_image의 좌표(4축 (r, f, h, w) × 16밴드, 이미지 f = 실제 텍스트 길이 L, r축 16쌍은 cos 1·sin 0)로
  만든 CPU fp32 표를 커널 배치 [2, 64, H·W + Lb]로. 격자 (H, W, L, Lb)마다 기억한다.
  기준 구현은 표를 활성값 dtype(BF16)으로 바꿔 BF16 원소 연산으로 회전한다. 커널은 fp32 표로 fp32에서 회전하고 bf16으로
  한 번 반올림한다(FP32 기준에 더 가깝다. 차이는 scripts/remote/moss_trn2_host.py rope가 잰다).
- 텍스트 경로(프롬프트당 한 번, 타임스텝 무관): moss_embed_fm(4096 -> 3072, bias)과 텍스트 블록 2개. 텍스트 블록은
  실행기의 run_blocks로 돈다(계획 사다리, 장벽 검사, 폴백 기록이 결합 블록과 같다): 어텐션 절반은 q·k·v와 출력
  projection에 bias가 있는데 attn_front_fm/attn_back_fm에 bias 입력이 없어서 계획기가 컴파일러 경로로 보낸다
  (half_function: 실행기가 장치에서 torch.compile). gate형 FFN 절반은 ffn_glu_fm(bias 있음, 변조·gate 없음)이다.
- 결합 블록의 셀프 어텐션 상수: specs/moss_image.moss_shared_constants(기본) 또는 moss_self_constants.

호스트 기준 수식(contract_*): 배선이 만든 커널 입력(타일 배치 가중치, 접은 변조, 커널 배치 RoPE 표)을 커널 계약대로
FP32로 계산한다. moss_image.py와 대조하면 배선(가중치 대응, 변조, RoPE 표, 텍스트 경로)을 칩 없이 검증할 수 있다.
"""

import os

import torch
import torch.nn.functional as F
from torch import nn

from nkidnn.models import moss_image as mi
from nkidnn.models.spec_runner import Pass, SpecRunner
from nkidnn.models.specs.moss_image import (MOSS_UNCOND_SKIP, block_spec_from_config, joint_key_mask_values,
                                            moss_self_constants, moss_shared_constants, text_bucket,
                                            text_self_constants)

P = 128


# ---------------------------------------------------------------- 가중치 배치(torch, CPU)

def tile(w):
    """nn.Linear.weight [d_out, d_in] -> [d_out/128, 128, d_in/128, 128], w_t[o, p, k, i] = W[o*128 + i, k*128 + p]."""
    d_out, d_in = w.shape
    assert d_out % P == 0 and d_in % P == 0
    return w.reshape(d_out // P, P, d_in // P, P).permute(0, 3, 2, 1).contiguous()


def untile(w_t):
    """tile의 역(토큰 우선 v 배치 [F/G, 128, D/128, G]에도 맞다): -> [d_out, d_in]."""
    o, p, k, i = w_t.shape
    return w_t.permute(0, 3, 2, 1).reshape(o * i, k * p)


def v_group(n_features):
    """attn_proj.attn_v_group과 같다(nki 없이)."""
    return max(n for n in (512, 384, 256, 128) if n_features % n == 0)


def tile_v_token_major(w):
    """v_proj.weight [F, D] -> 토큰 우선 V용 [F/G, 128, D/128, G](attn_proj.attn_tile_v_weight_tm의 torch 판)."""
    f, d = w.shape
    g = v_group(f)
    return w.reshape(f // g, g, d // P, P).permute(0, 3, 2, 1).contiguous()


def qk_row_order(n_features, head_dim):
    """attn_proj.attn_qk_row_order와 같다(nki 없이). W' = W[order]."""
    half = head_dim // 2
    n_hp = P // half
    n_heads = n_features // head_dim
    assert n_heads % n_hp == 0
    order = []
    for g in range(n_heads // n_hp):
        for part in (0, 1):
            for j in range(n_hp):
                h = g * n_hp + j
                order.extend(range(h * head_dim + part * half, h * head_dim + (part + 1) * half))
    return torch.tensor(order)


def tile_glu(w_up, w_gate):
    """ffn_glu.glu_tile_weight의 torch 판: [2H/128, 128, D/128, 128], 타일 2j = g_j, 2j+1 = u_j."""
    gt, ut = tile(w_gate), tile(w_up)
    out = torch.empty((2 * gt.shape[0],) + tuple(gt.shape[1:]), dtype=gt.dtype)
    out[0::2] = gt
    out[1::2] = ut
    return out


def untile_glu(w_t):
    """tile_glu의 역 -> (W_up, W_gate)."""
    return untile(w_t[1::2]), untile(w_t[0::2])


def rope_kernel_table(height, width, text_length, head_dim, base, length=None):
    """커널 배치 RoPE 표 [2, head_dim/2, H·W + length] fp32(CPU). 0행 cos, 1행 sin.

    text_length: 실제 텍스트 길이 L(이미지 토큰의 f 좌표). length: 텍스트 토큰 수(버킷 길이, None이면 L). 텍스트 토큰 j의
    f는 j다(채운 토큰 j >= L의 각도는 마스크로 버려지는 값이다). length = L이면 moss_image.rope_table과 같은 값이다."""
    if length is None or int(length) == int(text_length):
        cos, sin = mi.rope_table(height, width, text_length, head_dim, base)
    else:
        if int(length) < int(text_length):
            raise ValueError("bucket length is shorter than the text")
        coords = mi.rope_coordinates(height, width, int(length))
        coords[: height * width, 1] = float(text_length)
        angles = (coords[:, :, None] * mi.rope_bands(head_dim, base)).flatten(1)
        cos, sin = angles.cos(), angles.sin()
    return torch.stack((cos, sin)).transpose(1, 2).contiguous()


def key_valid(n_tokens, n_valid_tail_start, device):
    """[n_tokens] bool: 앞 n_valid_tail_start개만 True(채운 텍스트 토큰은 시퀀스 끝). SDPA attn_mask용."""
    m = torch.zeros(n_tokens, dtype=torch.bool)
    m[:n_valid_tail_start] = True
    return m.to(device)


# ---------------------------------------------------------------- 커널 호출(인자 이름을 서명과 대조)

def checked_all(kernel, *args, **kw):
    """TorchNeuron eager 호출은 커널에 없는 키워드 인자를 조용히 버린다. 부르기 전에 서명과 대조한다. -> 커널 출력 그대로."""
    import inspect
    f = getattr(kernel, "func", kernel)
    try:
        sig = inspect.signature(f)
    except (TypeError, ValueError):
        sig = None
    if sig is not None:
        sig.bind(*args, **kw)
    return kernel(*args, **kw)


def checked(kernel, *args, **kw):
    """checked_all과 같고, 출력이 튜플이면 첫 텐서."""
    out = checked_all(kernel, *args, **kw)
    return out[0] if isinstance(out, (tuple, list)) else out


def _embed_kernel():
    """moss_embed_fm(x_T [d_in, T] bf16, w [d_in, d_out] bf16, bias [d_out] fp32) -> [d_out, T] fp32(gemm_fm + bias).
    PyTorch에서 dtype을 인자로 넘기지 않으려고 감싼다(block.embed_fp32_fm과 같은 방식). 처음 쓸 때 만든다."""
    global _EMBED
    if _EMBED is None:
        import nki
        import nki.language as nl

        from nkidnn.kernels.gemm import gemm_fm

        @nki.jit
        def moss_embed_fm(x_T, w, bias):
            return gemm_fm(x_T, w, bias=bias, out_dtype=nl.float32)
        _EMBED = moss_embed_fm
    return _EMBED


_EMBED = None


# ---------------------------------------------------------------- 어텐션·FFN 절반의 기준 수식(호스트 대조와 컴파일러 경로)

def _rms_cols(x_T, eps):
    """[D, T]의 열(토큰)마다 RMS 정규화. fp32."""
    return x_T * torch.rsqrt(x_T.pow(2).mean(0, keepdim=True) + eps)


def _head_rms(t, w, eps):
    """t [H, dh, T] fp32, head마다 dh 축 RMSNorm 후 가중치 [dh]."""
    return t * torch.rsqrt(t.pow(2).mean(1, keepdim=True) + eps) * w[None, :, None]


def _rope_fm(t, rope_T):
    """t [H, dh, T] fp32, rope_T [2, dh/2, T]: 짝 (i, i + dh/2) 회전."""
    half = t.shape[1] // 2
    a, b = t[:, :half], t[:, half:]
    c, s = rope_T[0][None], rope_T[1][None]
    return torch.cat((a * c - b * s, b * c + a * s), 1)


def attn_half_math(x_T, s1p, shift, gate, wq, wk, wv, qn, kn, wo, rope_T, heads, eps, qk_eps,
                   bq=None, bk=None, bv=None, bo=None, cdt=torch.float32, key_valid=None):
    """어텐션 절반 하나(커널 계약 그대로): x [D, T](샘플 하나) -> x + gate·(W_o SDPA(...) + b_o).

    h = RMSNorm(x)·s1p + shift, q = RoPE(RMSNorm_q(W_q h + b_q)), k = 같은 식, v = W_v h + b_v. 가중치는 원래 행 순서의
    [d_out, d_in]. cdt: 행렬곱·SDPA 입력 dtype(호스트 대조 fp32, 컴파일러 경로 bf16. 행렬곱 결과는 fp32로 받아
    bias·정규화·RoPE를 fp32에서 하고 cdt로 한 번 반올림한다: 커널과 같은 자리). key_valid: [T] bool(False인 key는
    softmax에서 뺀다. 채운 텍스트 토큰) 또는 None.
    """
    D, T = x_T.shape
    x32 = x_T.float()
    h = _rms_cols(x32, eps) * s1p.reshape(D, 1)
    if shift is not None:
        h = h + shift.reshape(D, 1)
    h = h.to(cdt)

    def proj(w, b):
        y = (w.to(cdt) @ h).float()
        return y if b is None else y + b.float().reshape(-1, 1)
    Fq = wq.shape[0]
    dh = Fq // heads
    q = _rope_fm(_head_rms(proj(wq, bq).reshape(heads, dh, T), qn.float(), qk_eps), rope_T.float()).to(cdt)
    k = _rope_fm(_head_rms(proj(wk, bk).reshape(heads, dh, T), kn.float(), qk_eps), rope_T.float()).to(cdt)
    v = proj(wv, bv).to(cdt).reshape(heads, dh, T)
    am = None if key_valid is None else key_valid.reshape(1, 1, 1, T)
    o = F.scaled_dot_product_attention(q.transpose(1, 2)[None], k.transpose(1, 2)[None], v.transpose(1, 2)[None],
                                       attn_mask=am)
    o = o[0].transpose(1, 2).reshape(Fq, T)                                         # [F, T]
    y = (wo.to(cdt) @ o.to(cdt)).float()
    if bo is not None:
        y = y + bo.float().reshape(-1, 1)
    if gate is not None:
        y = y * gate.reshape(D, 1)
    return (x32 + y).to(x_T.dtype)


def glu_half_math(x_T, s1p, shift, gate, w_up, w_gate, w_down, b_up=None, b_gate=None, b_down=None,
                  betas=(4.0, 25.0), eps=1e-6, cdt=torch.float32):
    """gate형 FFN 절반(ffn_glu_fm 계약): x + gate·(W_d SiTU(W_u h + b_u, W_g h + b_g) + b_d), h = RMSNorm(x)·s1p + shift."""
    D, T = x_T.shape
    x32 = x_T.float()
    h = _rms_cols(x32, eps) * s1p.reshape(D, 1)
    if shift is not None:
        h = h + shift.reshape(D, 1)
    h = h.to(cdt)
    u = (w_up.to(cdt) @ h).float()
    g = (w_gate.to(cdt) @ h).float()
    if b_up is not None:
        u = u + b_up.float().reshape(-1, 1)
        g = g + b_gate.float().reshape(-1, 1)
    bg, bu = betas
    a = (bg * torch.tanh(g / bg) * torch.sigmoid(g)) * (bu * torch.tanh(u / bu))
    y = (w_down.to(cdt) @ a.to(cdt)).float()
    if b_down is not None:
        y = y + b_down.float().reshape(-1, 1)
    if gate is not None:
        y = y * gate.reshape(D, 1)
    return (x32 + y).to(x_T.dtype)


# ---------------------------------------------------------------- 텍스트 블록 배선(계획기가 도는 블록 둘)

class TextContext:
    """프롬프트 하나의 텍스트 토큰(장치, [D, 버킷 길이] 잔차 dtype)과 버킷(실제 길이, 버킷 길이, 꼬리)."""

    def __init__(self, text_T, bucket):
        self.text_T = text_T
        self.bucket = bucket

    @property
    def L(self):
        return self.bucket.length


class _TextWiring:
    """텍스트 블록 2개용 배선 면(SpecRunner가 부른다). 텐서는 MossWiring의 버퍼를 같이 쓴다. 격자는 (0, 0, L, Lb)."""

    def __init__(self, parent):
        self.p = parent

    @property
    def num_blocks(self):
        return self.p.num_text_blocks

    @property
    def lnc(self):
        return self.p.lnc

    @property
    def device(self):
        return self.p.device

    def residual_dtype(self):
        return self.p.residual_dtype()

    def block_spec(self, j):
        return self.p.text_spec

    def self_score_max(self, j):
        return self.p.c_text[j]

    def cross_score_max(self, j):
        return None

    @staticmethod
    def n_ctx(context_kv):
        return 0

    def rope(self, grid):
        return self.p.rope(grid)

    def half_tensors(self, j, h, half_spec, mods, context_kv):
        g = self.p.buf
        if h == 1:
            return {"s1p": g(f"t{j}_n2s1p"), "w1": g(f"t{j}_w1"), "w2": g(f"t{j}_w2"), "bu": g(f"t{j}_bu"),
                    "bg": g(f"t{j}_bg"), "bd": g(f"t{j}_bd")}
        raise NotImplementedError("text attention half has projection bias; the planner sends it to the compiler path")

    def half_function(self, j, h, half_spec, mods, context_kv, grid):
        """컴파일러 경로(실행기가 torch.compile): 어텐션 절반(bias 때문에 늘 여기), FFN 절반(계획기가 커널로 못 보낼 때)."""
        p = self.p

        def g(name):
            return getattr(p, f"t{j}_{name}")
        if h == 0:
            kv = p.key_valid(grid) if half_spec.key_mask else None
            return attn_half_math, (g("n1"), None, None, g("wq"), g("wk"), g("wv"), g("qn"), g("kn"), g("wo"),
                                    p.rope(grid), p.heads, float(half_spec.norm_eps), float(half_spec.qk_norm_eps)), \
                dict(bq=g("bq"), bk=g("bk"), bv=g("bv"), bo=g("bo"), cdt=torch.bfloat16, key_valid=kv)
        wu, wg = untile_glu(g("w1"))
        return glu_half_math, (g("n2s1p"), None, None, wu, wg, untile(g("w2")), g("bu"), g("bg"), g("bd"), p.betas,
                               float(half_spec.norm_eps)), dict(cdt=torch.bfloat16)


# ---------------------------------------------------------------- 배선

class MossWiring(nn.Module):
    """ref(CPU의 기준 모델 MossImageDiT, BF16 가중치)에서 커널 입력을 만든다. 만든 뒤 .to("neuron")으로 옮긴다.

    residual: 잔차 스트림 dtype("fp32" 기본). constants: 결합 블록별 셀프 어텐션 상수. "shared"(기본: 블록 40·41만 일반
    경로, 나머지는 C′ = 42·ln2 하나. moss_shared_constants), "per_block"(1024² 실측에서 C′ ≥ 관측 최대를 16·ln2 간격으로,
    moss_self_constants. M-T1의 구성), 또는 블록마다 C(None은 일반 경로)의 목록. buckets: 텍스트 버킷(specs.text_bucket:
    None이면 정확한 길이, 정수 g면 g의 배수, 목록이면 그 길이들). 버킷이면 셀프 어텐션 명세에 key_mask가 켜진다.
    ref의 블록 가중치는 커널 배치 버퍼로 옮겨지고 ref.blocks와 ref.text는 비워진다(장치 메모리를 두 번 쓰지 않게).
    """

    def __init__(self, ref, residual="fp32", constants="shared", buckets=None, lnc=None):
        super().__init__()
        cfg = ref.cfg
        if residual not in ("bf16", "fp32"):
            raise ValueError("residual must be 'bf16' or 'fp32'")
        if buckets is not None and not isinstance(buckets, int):
            buckets = tuple(sorted({int(b) for b in buckets})) or None
        self.cfg = cfg
        self.residual = residual
        self.buckets = buckets
        self.num_blocks = cfg.num_layers
        self.num_text_blocks = cfg.text_blocks
        self.heads, self.head_dim = cfg.num_heads, cfg.head_dim
        self.eps = float(cfg.norm_eps)
        self.betas = (float(cfg.situ_gate_beta), float(cfg.situ_hidden_beta))
        self.lnc = int(lnc or os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
        self.joint_spec, self.text_spec = block_spec_from_config(cfg, residual=residual, key_mask=bool(buckets))
        self.constant_rule = constants if isinstance(constants, str) else "list"
        if constants == "per_block":
            constants, self.constant_notes = moss_self_constants(num_blocks=self.num_blocks)
        elif constants == "shared":
            constants, self.constant_notes = moss_shared_constants(num_blocks=self.num_blocks), {}
        elif isinstance(constants, str):
            raise ValueError("constants must be 'shared', 'per_block' or a list")
        else:
            self.constant_notes = {}
        if len(constants) != self.num_blocks:
            raise ValueError("one self-attention constant (or None) per joint block")
        self.c_self = list(constants)
        self.c_text = text_self_constants(num_blocks=self.num_text_blocks)
        F_ = cfg.num_heads * cfg.head_dim
        order = qk_row_order(F_, cfg.head_dim)

        for i, blk in enumerate(ref.blocks):
            at, ff = blk.attn, blk.ffn
            w_ug = ff.up_gate.weight.detach()
            hidden = w_ug.shape[0] // 2
            buf = {
                "wq": tile(at.q.weight.detach()[order]),
                "wk": tile(at.k.weight.detach()[order]),
                "wv": tile_v_token_major(at.v.weight.detach()),
                "wo": tile(at.o.weight.detach()),
                "qn": at.q_norm.weight.detach().float(),
                "kn": at.k_norm.weight.detach().float(),
                "w1": tile_glu(w_ug[:hidden], w_ug[hidden:]),          # 앞 절반 u, 뒤 절반 g(공식 chunk 순서)
                "w2": tile(ff.down.weight.detach()),
                "n1": at.norm.weight.detach().float(),
                "n2": ff.norm.weight.detach().float(),
            }
            for name, t in buf.items():
                self.register_buffer(f"b{i}_{name}", t.contiguous(), persistent=False)

        tp = ref.text
        self.register_buffer("t_proj_w", tp.proj.weight.detach().t().contiguous(), persistent=False)  # [4096, D]
        self.register_buffer("t_proj_b", tp.proj.bias.detach().float().contiguous(), persistent=False)
        for j, tb in enumerate(tp.blocks):
            at, ff = tb.attn, tb.ffn
            D = at.qkv.weight.shape[1]
            wqkv, bqkv = at.qkv.weight.detach(), at.qkv.bias.detach().float()
            buf = {
                # 어텐션 절반(컴파일러 경로): 원래 배치
                "wq": wqkv[:D], "wk": wqkv[D:2 * D], "wv": wqkv[2 * D:],
                "bq": bqkv[:D], "bk": bqkv[D:2 * D], "bv": bqkv[2 * D:],
                "wo": at.out.weight.detach(), "bo": at.out.bias.detach().float(),
                "qn": at.q_norm.weight.detach().float(), "kn": at.k_norm.weight.detach().float(),
                "n1": at.norm.weight.detach().float(),
                # FFN 절반(ffn_glu_fm): 변조·gate 없음, 정규화 가중치를 scale1p로
                "n2s1p": ff.norm.weight.detach().float().reshape(1, -1),
                "w1": tile_glu(ff.up.weight.detach(), ff.gate.weight.detach()),
                "w2": tile(ff.down.weight.detach()),
                "bu": ff.up.bias.detach().float(), "bg": ff.gate.bias.detach().float(),
                "bd": ff.down.bias.detach().float(),
            }
            for name, t in buf.items():
                self.register_buffer(f"t{j}_{name}", t.contiguous(), persistent=False)

        self.register_buffer("e_w", ref.patch_embed.weight.detach().t().contiguous(), persistent=False)  # [128, D]
        self.register_buffer("e_b", ref.patch_embed.bias.detach().float().contiguous(), persistent=False)
        fin = ref.final.linear.weight.detach()                             # [128, D]
        rows = -(-fin.shape[0] // (2 * P)) * 2 * P                         # attn_front_fm은 F/128이 짝수여야 한다
        padded = torch.zeros(rows, fin.shape[1], dtype=fin.dtype)
        padded[:fin.shape[0]] = fin
        self.register_buffer("f_w", tile(padded), persistent=False)
        self.register_buffer("f_n", ref.final.norm.weight.detach().float().contiguous(), persistent=False)
        self.latent_channels = fin.shape[0]
        self.rope_base = float(cfg.rope_base)

        # 공유 변조(호스트 FP32): 장치로 옮기지 않게 등록하지 않는 자리에 둔다
        self._host = {"mod": ref.modulation.float().eval().requires_grad_(False),
                      "n1": torch.stack([getattr(self, f"b{i}_n1") for i in range(self.num_blocks)]).clone(),
                      "n2": torch.stack([getattr(self, f"b{i}_n2") for i in range(self.num_blocks)]).clone(),
                      "fn": self.f_n.clone()}
        self._order = order
        self._inv_order = torch.argsort(order)
        self._tmod_cache = {}
        self._rope_cache = {}
        self._mask_cache = {}
        self.tmod_misses = 0
        self.text_runner = SpecRunner(_TextWiring(self))      # 텍스트 블록 2개(계획기, 장벽 검사, 폴백 기록이 같다)
        ref.blocks = nn.ModuleList()
        ref.text = None

    # ---------------------------------------------------------------- 실행기가 부르는 면

    @property
    def device(self):
        return self.e_w.device

    def buf(self, name):
        return getattr(self, name)

    def block_spec(self, i):
        return self.joint_spec

    def self_score_max(self, i):
        return self.c_self[i]

    def cross_score_max(self, i):
        return None

    @staticmethod
    def n_ctx(context_kv):
        return 0                       # 크로스 어텐션이 없다(텍스트 길이는 토큰 수에 들어 있다)

    def residual_dtype(self):
        return torch.float32 if self.residual == "fp32" else torch.bfloat16

    def host_modulation(self, timesteps):
        """타임스텝 [B] -> (블록 변조 [B, 6, D], 마지막 층 [B, 2, D]) fp32, CPU."""
        t = torch.as_tensor(timesteps, dtype=torch.float32).reshape(-1)
        with torch.no_grad():
            blk, fin = self._host["mod"](t, t.shape[0], torch.device("cpu"))
        return blk.float(), fin.float()

    def fold_modulation(self, blk, fin):
        """정규화 가중치를 접은 커널 벡터들(CPU, fp32). 블록 i의 절반 a·f scale1p는 [N, B, D]."""
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = blk.unbind(1)       # 각 [B, D]
        n1, n2 = self._host["n1"], self._host["n2"]                                # [N, D]
        s1p_a = n1[:, None, :] * (1 + scale_a)[None]
        s1p_f = n2[:, None, :] * (1 + scale_f)[None]
        f_shift, f_scale = fin.unbind(1)
        f_s1p = self._host["fn"][None] * (1 + f_scale)
        return {"s1p_a": s1p_a, "s1p_f": s1p_f, "shift_a": shift_a, "gate_a": gate_a, "shift_f": shift_f,
                "gate_f": gate_f, "f_s1p": f_s1p, "f_shift": f_shift}

    def timestep_modulation(self, timesteps):
        """timesteps(CPU [B]) -> 장치의 커널 벡터 dict. 같은 타임스텝이면 기억해 둔 것을 돌려준다."""
        key = tuple(float(t) for t in torch.as_tensor(timesteps).reshape(-1))
        hit = self._tmod_cache.get(key)
        if hit is not None:
            return hit
        self.tmod_misses += 1
        m = self.fold_modulation(*self.host_modulation(timesteps))
        dev = self.device
        # 블록별 scale1p는 블록마다 따로 올린 텐서의 목록으로 둔다. 한 텐서를 블록 번호로 자르면 뷰가 생기는데, MultiCoreDiT가
        # inference_mode 안에서 만든 텐서의 뷰를 그 밖에서 만들면 RuntimeError(Inference tensors do not track version
        # counter)다(칩에서 겪었다).
        out = {k: ([v[i].to(dev, torch.float32).contiguous() for i in range(v.shape[0])] if k in ("s1p_a", "s1p_f")
                   else v.to(dev, torch.float32).contiguous()) for k, v in m.items()}
        self._tmod_cache[key] = out
        return out

    def prefetch_timesteps(self, timesteps_list):
        for t in timesteps_list:
            self.timestep_modulation(torch.tensor([float(t)]))

    def rope(self, grid):
        """grid = (H, W, L, Lb) -> 커널 배치 RoPE 표 [2, 64, H·W + Lb] fp32(장치). L은 실제 텍스트 길이(이미지 f 좌표),
        Lb는 텍스트 토큰 수(버킷 길이)."""
        key = (tuple(int(g) for g in grid), str(self.device))
        if key not in self._rope_cache:
            H, W, L, Lb = key[0]
            self._rope_cache[key] = rope_kernel_table(H, W, L, self.head_dim, self.rope_base,
                                                      length=Lb).to(self.device)
        return self._rope_cache[key]

    def key_valid(self, grid):
        """grid = (H, W, L, Lb) -> 장치 [H·W + Lb] bool(채운 텍스트 토큰만 False). 컴파일러 경로 SDPA의 키 마스크."""
        key = ("valid", tuple(int(g) for g in grid), str(self.device))
        if key not in self._mask_cache:
            H, W, L, Lb = key[1]
            self._mask_cache[key] = key_valid(H * W + Lb, H * W + L, self.device)
        return self._mask_cache[key]

    def key_mask_cpu(self, image_tokens, bucket):
        """결합 블록의 키 마스크 CPU [1, H·W + Lb] fp32(1 유효, 0 채움). 실행기가 계약을 확인하고 올린다(device_mask)."""
        key = ("mask", int(image_tokens), bucket)
        if key not in self._mask_cache:
            vals, _ = joint_key_mask_values(int(image_tokens), bucket)
            self._mask_cache[key] = torch.tensor(vals, dtype=torch.float32).reshape(1, -1)
        return self._mask_cache[key]

    def half_tensors(self, i, h, half_spec, mods, context_kv):
        def g(name):
            return getattr(self, f"b{i}_{name}")
        if h == 0:
            return {"s1p": mods["s1p_a"][i], "shift": mods["shift_a"], "gate": mods["gate_a"], "wq": g("wq"),
                    "wk": g("wk"), "wv": g("wv"), "qn": g("qn"), "kn": g("kn"), "wo": g("wo")}
        return {"s1p": mods["s1p_f"][i], "shift": mods["shift_f"], "gate": mods["gate_f"], "w1": g("w1"),
                "w2": g("w2")}

    # ---------------------------------------------------------------- 텍스트 경로(프롬프트당 한 번)

    def text_bucket(self, valid):
        return text_bucket(valid, self.buckets)

    def prepare_context(self, context, mask=None):
        """텍스트 인코더 출력 context [1, S, 4096](mask [1, S]가 있으면 유효 토큰만) -> TextContext(장치).

        버킷이면 유효 토큰 뒤에 0행을 채워 버킷 길이로 만든 뒤 텍스트 임베딩과 텍스트 블록 2개(실행기의 run_blocks,
        격자 (0, 0, L, Lb), 어텐션은 채운 key를 뺀다)를 돈다."""
        if isinstance(context, (tuple, list)):
            context, mask = context
        if context.shape[0] != 1:
            raise NotImplementedError("MOSS passes are batch 1 (one prompt per call)")
        ctx = context[0]
        if mask is not None:
            ctx = ctx[mask[0].to(device=ctx.device, dtype=torch.bool)]
        L = int(ctx.shape[0])
        bucket = self.text_bucket(L)
        dev = self.device
        ctx_T = ctx.to(dev, torch.bfloat16).t()                                     # [4096, L]
        if bucket.padded:
            ctx_T = torch.cat((ctx_T, torch.zeros(ctx_T.shape[0], bucket.padded, dtype=ctx_T.dtype, device=dev)), 1)
        text_T = checked(_embed_kernel(), ctx_T.contiguous(), self.t_proj_w, self.t_proj_b)   # [D, Lb] fp32
        if self.residual == "bf16":
            text_T = text_T.to(torch.bfloat16)
        tctx = TextContext(None, bucket)
        text_T = self.text_runner.run_blocks(text_T, 1, None, tctx, (0, 0, bucket.valid, bucket.length), n_ctx=0)
        return TextContext(text_T, bucket)

    def half_function(self, i, h, half_spec, mods, context_kv, grid):
        """결합 블록 절반의 컴파일러 경로(폴백: 계획기가 커널로 못 보낸 절반. 1024²에서 쓰이면 실패다). 타일 배치
        가중치를 원래 배치로 되돌려 넘긴다(되돌리기는 장치 eager 연산이다)."""
        def g(name):
            return getattr(self, f"b{i}_{name}")
        if h == 0:
            inv = self._inv_order
            kv = self.key_valid(grid) if half_spec.key_mask else None
            return attn_half_math, (mods["s1p_a"][i], mods["shift_a"], mods["gate_a"], untile(g("wq"))[inv],
                                    untile(g("wk"))[inv], untile(g("wv")), g("qn"), g("kn"), untile(g("wo")),
                                    self.rope(grid), self.heads, float(half_spec.norm_eps),
                                    float(half_spec.qk_norm_eps)), dict(cdt=torch.bfloat16, key_valid=kv)
        wu, wg = untile_glu(g("w1"))
        return glu_half_math, (mods["s1p_f"][i], mods["shift_f"], mods["gate_f"], wu, wg, untile(g("w2"))), \
            dict(betas=self.betas, eps=float(half_spec.norm_eps), cdt=torch.bfloat16)

    # ---------------------------------------------------------------- 통과의 시작과 끝(실행기의 forward_cpu가 부른다)

    def begin_pass(self, x, timesteps, context_kv):
        """x [1, 128, H, W], timesteps [1] (CPU), context_kv = prepare_context(...) -> Pass.

        잔차 [D, H·W + Lb] = [이미지 토큰 | 텍스트 토큰(채움 포함)], 격자 (H, W, L, Lb), 버킷이면 키 마스크 CPU
        [1, H·W + Lb]와 꼬리 길이(버킷의 정적 값)."""
        patches_T, (H, W) = self.patchify_cpu(x)
        b = context_kv.bucket
        if int(context_kv.text_T.shape[1]) != b.length:
            raise ValueError("text tokens do not match the bucket")
        mods = self.timestep_modulation(timesteps)
        x_T = torch.cat((self.embed(patches_T), context_kv.text_T), dim=1).contiguous()
        km, tail = None, 0
        if self.joint_spec.halves[0].key_mask:
            km, tail = self.key_mask_cpu(H * W, b), b.tail
        return Pass(x_T=x_T, batch=1, mods=mods, grid=(H, W, b.valid, b.length), n_ctx=0, key_mask=km,
                    mask_tail=tail, state=(H, W))

    def end_pass(self, x_T, p):
        """마지막 층(이미지 토큰만) -> [1, 128, H, W] (CPU float32)."""
        H, W = p.state
        return self.unpatchify_cpu(self.final(x_T[:, : H * W], p.mods), (H, W))

    # ---------------------------------------------------------------- 앞뒤 단계

    def patchify_cpu(self, x):
        """latent [1, C, H, W] (CPU) -> (특징 우선 [C, H·W] fp32, (H, W))."""
        if x.dim() != 4 or x.shape[0] != 1:
            raise NotImplementedError("MOSS passes are batch 1 with latents [1, C, H, W]")
        _, C, H, W = x.shape
        return x[0].reshape(C, H * W).float(), (H, W)

    def embed(self, patches_T):
        """[C, H·W] (CPU) -> 이미지 토큰 [D, H·W] (장치, 잔차 dtype)."""
        x_T = checked(_embed_kernel(), patches_T.to(self.device, torch.bfloat16).contiguous(), self.e_w, self.e_b)
        return x_T if self.residual == "fp32" else x_T.to(torch.bfloat16)

    def final(self, x_img_T, mods):
        """마지막 층(이미지 토큰만): RMSNorm·변조·선형층 -> CPU [128, H·W] float32."""
        from nkidnn.kernels.attn_proj import attn_front_fm
        y_T = checked(attn_front_fm, x_img_T.contiguous(), mods["f_s1p"], mods["f_shift"], wv_t=self.f_w,
                      layout="global", v_layout="feature", eps=self.eps, x_norm="rms")
        return y_T.cpu()[: self.latent_channels].float()

    def unpatchify_cpu(self, y, grid):
        H, W = grid
        return y.reshape(1, self.latent_channels, H, W)

    def summary(self):
        tr = self.text_runner
        text = {"fallbacks": [list(map(str, f)) for f in tr.fallbacks()], "rungs": [], "schedule_key": None}
        if tr.last_schedule_key is not None:
            text["rungs"] = sorted({x.rung for x in tr._schedules[tr.last_schedule_key]})
            text["schedule_key"] = list(tr.last_schedule_key)
        return {"residual": self.residual, "constant_rule": self.constant_rule,
                "self_constants": [None if c is None else round(c, 4) for c in self.c_self],
                "general_path_blocks": [i for i, c in enumerate(self.c_self) if c is None],
                "distinct_constants": sorted({round(c, 4) for c in self.c_self if c is not None}),
                "buckets": self.buckets, "key_mask": bool(self.joint_spec.halves[0].key_mask),
                "text": text, "tmod_misses": self.tmod_misses}


def moss_runner(wiring, **kw):
    """MOSS 통과의 실행기(SpecRunner 그대로. 배선의 begin_pass/end_pass/half_function을 쓴다)."""
    return SpecRunner(wiring, **kw)


def cfg_velocity(multi, x, timesteps, kv_cond, kv_uncond, guidance=3.0, uncond_skip=MOSS_UNCOND_SKIP):
    """CFG 한 스텝의 속도: 조건(42블록)과 비조건(블록 22 건너뜀)을 MultiCoreDiT.run_each로 서로 다른 장치에서 동시에
    부르고 FP32로 u + g·(c − u)(공식 파이프라인과 같은 순서). kv_cond, kv_uncond는 prepare_context_each로 그 장치에 준비한
    것(조건이 첫 장치). M-T2a에서 die가 다른 두 코어로 돌려 한 코어에서 차례로 낸 것과 바이트 단위로 같았다."""
    c, u = multi.run_each([(x, timesteps, kv_cond, {}), (x, timesteps, kv_uncond, {"skip_blocks": tuple(uncond_skip)})])
    c, u = c.float(), u.float()
    return u + guidance * (c - u)


# ---------------------------------------------------------------- 호스트 기준 수식(배선 검증, CPU FP32)

def contract_text_fp32(wiring, context, length=None):
    """텍스트 경로를 배선의 텐서로 커널 계약대로 FP32 계산(CPU). context [L, 4096](유효 토큰만) -> [D, Lb].

    length: 버킷 길이 Lb(None이면 L). Lb > L이면 0행을 채우고 어텐션에서 채운 key를 뺀다(배선의 버킷 경로와 같은 식)."""
    L = int(context.shape[0])
    Lb = L if length is None else int(length)
    if Lb > L:
        context = torch.cat((context.float(), torch.zeros(Lb - L, context.shape[1])), 0)
    kv = key_valid(Lb, L, "cpu") if Lb > L else None
    rope_T = rope_kernel_table(0, 0, L, wiring.head_dim, wiring.rope_base, length=Lb)
    x = wiring.t_proj_w.float().t() @ context.float().t() + wiring.t_proj_b.float().reshape(-1, 1)
    for j in range(wiring.num_text_blocks):
        def g(name):
            return getattr(wiring, f"t{j}_{name}")
        x = attn_half_math(x, g("n1"), None, None, g("wq"), g("wk"), g("wv"), g("qn"), g("kn"), g("wo"), rope_T,
                           wiring.heads, wiring.eps, wiring.eps, bq=g("bq"), bk=g("bk"), bv=g("bv"), bo=g("bo"),
                           key_valid=kv)
        wu, wg = untile_glu(g("w1"))
        x = glu_half_math(x, g("n2s1p"), None, None, wu, wg, untile(g("w2")), g("bu"), g("bg"), g("bd"),
                          wiring.betas, wiring.eps)
    return x


def contract_forward_fp32(wiring, latents, timestep, context, skip_blocks=(), blocks_out=None, length=None):
    """통과 하나를 배선의 텐서(타일 배치 가중치, 접은 변조, 커널 배치 RoPE 표)로 커널 계약대로 FP32 계산(CPU).

    latents [1, 128, H, W], context [L, 4096](유효 토큰만). blocks_out: dict를 주면 블록 i의 출력 x_T를 담는다.
    length: 텍스트 버킷 길이(None이면 정확한 길이). 버킷이면 채운 텍스트 key를 모든 셀프 어텐션에서 뺀다.
    """
    _, C, H, W = latents.shape
    HW = H * W
    L = int(context.shape[0])
    text = contract_text_fp32(wiring, context, length)
    Lb = text.shape[1]
    kv = key_valid(HW + Lb, HW + L, "cpu") if Lb > L else None
    img = wiring.e_w.float().t() @ latents[0].reshape(C, HW).float() + wiring.e_b.float().reshape(-1, 1)
    x = torch.cat((img, text), 1)
    m = wiring.fold_modulation(*wiring.host_modulation(torch.tensor([float(timestep)])))
    rope_T = rope_kernel_table(H, W, L, wiring.head_dim, wiring.rope_base, length=Lb)
    inv = torch.argsort(wiring._order)
    skip = set(skip_blocks)
    for i in range(wiring.num_blocks):
        if i in skip:
            continue

        def g(name):
            return getattr(wiring, f"b{i}_{name}")
        x = attn_half_math(x, m["s1p_a"][i, 0], m["shift_a"][0], m["gate_a"][0], untile(g("wq").float())[inv],
                           untile(g("wk").float())[inv], untile(g("wv").float()), g("qn"), g("kn"),
                           untile(g("wo").float()), rope_T, wiring.heads, wiring.eps, wiring.eps, key_valid=kv)
        wu, wg = untile_glu(g("w1").float())
        x = glu_half_math(x, m["s1p_f"][i, 0], m["shift_f"][0], m["gate_f"][0], wu, wg, untile(g("w2").float()),
                          betas=wiring.betas, eps=wiring.eps)
        if blocks_out is not None:
            blocks_out[i] = x.clone()
    h = _rms_cols(x[:, :HW], wiring.eps) * m["f_s1p"][0].reshape(-1, 1) + m["f_shift"][0].reshape(-1, 1)
    y = untile(wiring.f_w.float())[: wiring.latent_channels] @ h
    return y.reshape(1, wiring.latent_channels, H, W)


def load_reference(transformer_dir, dtype=torch.bfloat16):
    """공식 체크포인트(transformer/)에서 기준 모델(CPU)."""
    sd = mi.load_official_checkpoint(transformer_dir, dtype=dtype)
    ref = mi.build_model(mi.config_from_state_dict(sd), device="meta")
    ref.load_official_state_dict(sd, assign=True)
    return ref.eval().requires_grad_(False)


UNCOND_SKIP = MOSS_UNCOND_SKIP
