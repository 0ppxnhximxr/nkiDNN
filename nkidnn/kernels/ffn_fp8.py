"""DiT 블록의 feed-forward 반쪽, FP8 판(특징 우선 배치). 두 선형층을 Tensor Engine의 FP8 2배 모드
(nc_matmul의 perf_mode=double_row)로 한다.

    xn  = LayerNorm(x)                                             # 토큰마다, 통계는 fp32 (ffn_half_fm과 같다)
    h8  = fp8(xn * a1_scale[b, d] + a1_bias[b, d])
    y1  = W1q @ h8                                                  # double_row, fp32 PSUM
    g   = act(y1 * o1_scale[h] + o1_bias[b, h])
    g8  = fp8(min((g - a2_sub[b, h]) * a2_scale[h], a2_max))
    y2  = W2q @ g8
    out = x + y2 * o2_scale[b, d] + o2_bias[b, d]                   # bf16 residual

변조(1+scale, shift), gate, 가중치와 활성값의 2의 거듭제곱 범위 배율, 평균 빼기, 평균 경로 bias는
호스트가 위의 벡터에 접어 넣는다. 커널은 모델을 모른다. 벡터는 ffn_fp8_pack_vectors가 partition
우선으로 한 배열에 모아 DMA 한 번으로 싣는다.

double_row의 배치
- 수축 256개를 (partition 128, 크기 2인 둘째 축)에 싣는다. 이 커널은 특징 d = (2j + s)*128 + p를
  수축 쌍 j의 partition p, 칸 s에 둔다. 그래서 특징 우선 활성값 버퍼 [128, 특징 타일, 토큰]에서
  이웃한 두 특징 타일이 그대로 moving 한 개다(복사 없음).
- 칩 컴파일러는 크기 2인 축의 보폭이 16바이트의 배수여야 받는다(시뮬레이터는 잡지 못한다).
  활성값 버퍼의 토큰 폭(128의 배수), 가중치 타일(128바이트)이 모두 만족한다.
- 가중치는 partition 우선 [128, 출력 타일 x 수축 타일, 128]이다(fp8_tile_weight). 출력 타일 o의
  수축 타일 k가 선형 색인 o*n_kt + k에 있어서, 어느 덩어리든 partition마다 연속으로 읽힌다.
  덩어리는 W_CHUNK 타일(fp8에서 partition당 4 KiB)이고 출력 타일 경계를 넘어도 된다.
- 특징 타일 수가 홀수면 0으로 채운 타일 하나를 더 둔다(활성값 버퍼의 한 행, 가중치의 한 타일).

나머지(LayerNorm 통계, 다음 블록 LayerNorm을 둘째 행렬곱 사이에 끼우기, 토큰 블록 512, 가중치
링 버퍼, LNC 2에서 토큰을 반씩 나누기)는 ffn_half_fm과 같다. 값을 FP8로 바꾸는 데 따로 명령을
쓰지 않는다. 값을 만드는 명령이 FP8 버퍼에 바로 쓰면 가까운 짝수로 반올림된다(칩에서 확인).
범위를 넘으면 inf가 되고(포화 없음) inf 하나가 행렬곱 출력을 망치므로, FP8에 쓰는 값은 모두 범위가
보장되거나 잘린다. 첫 층 입력은 |xn| <= sqrt(D)라서 호스트가 a1_scale, a1_bias로 보장하고, 은닉
활성값은 커널이 a2_max로 자른다.

설계 요점(칩 측정, D=2048, H=8192, 논리 코어 1개. 측정 스크립트는 scripts/remote/ffn_fp8_bench.py,
34_ffn_fp8_check.py, ffn_fp8_prof.py)
- T=8192(배치 2): 1.833 ms, FP8 이상값 1.749 ms의 95.4%(BF16 판 3.590 ms의 0.51배). T=4096(배치 1): 0.938 ms(93.3%).
  Tensor Engine 활성 98.7%로 여전히 Tensor Engine이 묶는다. double_row 512열 행렬곱의 발행 간격은 216 ns(이상 213.3).
- 남은 손실은 주로 시작이다: 첫 FP8 행렬곱이 약 45 us에 나온다(런타임 전처리 약 10 us, 첫 블록 x 2 MiB 도착,
  첫 블록 LayerNorm). 그 뒤로는 블록마다 가중치 DMA 대기 약 1 us 정도다.
- 행렬곱이 두 배 빨라져 다음 블록 LayerNorm을 끼우는 틈도 반이 됐다. 통계 행렬곱(s1, s2)을 VectorE 일과 같은
  출력 타일에 두면 Tensor Engine이 블록마다 3.5 us씩 기다렸다. LN을 잘게 나눠(ln_steps) 행렬곱이 VectorE 일보다
  몇 타일 뒤에 오게 배치했다(ln_sched). 덩어리 하나가 행렬곱 16개(3.5 us)뿐이라 가중치 링은 8칸으로 둔다.
- ScalarE가 FP8 버퍼에 쓰는 명령(copy, scale/bias 벡터)은 [128, 512]에 0.89 us로, fp32에 쓰는 square(0.63 us)나
  PSUM에서 읽는 GELU(0.69 us)보다 느리다. VectorE tensor_scalar fp32 -> fp8은 0.49 us다.
- 보호 특징의 비용은 덧붙는 수축 쌍 그대로다(첫 층 128개: +6.2%, 둘째 층 128개: +1.5%). 토큰 합(sums)은 +3 us.

보호 특징(n_prot1, n_prot2)
앞쪽 n_prot개 특징(128의 배수, 특징 타일 0..G-1)은 hi + lo 두 조각으로 정밀도를 두 배로 한다.
특징 f에 대해 w_hi = fp8(w), w_lo = fp8(w - w_hi), x_hi = fp8(x), x_lo = fp8(x - x_hi)이고 정규
수축 쌍이 w_hi * x_hi를, 보호 그룹마다 하나 더 붙는 수축 쌍이 같은 partition에서
(stationary w_hi, moving x_lo)와 (stationary w_lo, moving x_hi)를 더한다. 가중치 쪽은 호스트가
출력 타일마다 수축 타일 뒤에 붙여 둔다. moving 쪽은 활성값 버퍼 맨 앞 G개 행에 x_lo를 두고, x_hi는
정규 행을 그대로 읽는다(두 행의 보폭이 G 행으로 일정해서 access pattern 하나로 된다). x_lo에는
반올림 전 값이 필요해서 보호 타일만 fp32 값을 한 번 더 만든다.

prot_mode="x"는 활성값의 나머지만 싣는다: 보호 그룹 둘(특징 타일 2q, 2q+1)마다 (stationary w_hi,
moving x_lo) 행렬곱 하나를 더한다. stationary가 정규 수축 쌍 q의 것과 같아서 가중치를 더 싣지 않는다
(가중치 배치는 보호가 없을 때와 같다). 비용은 "both"의 절반이다. 보정 데이터로 반올림한 가중치
(nkidnn/quant/gptq.py)처럼 가중치 쪽 오차를 따로 줄였을 때 쓴다. n_prot은 256의 배수여야 한다.
"""

import math

import nki
import nki.isa as nisa
import nki.language as nl

from nkidnn.kernels.budget import SBUF_BYTES_TRN2, sbuf_budget
from nkidnn.kernels.ffn import ACTIVATIONS, F_MOV, LN_CHUNK, P, _cdiv, _dma_kw, _segments, _tok_tiles

LN_STAGES = ("load", "presum", "s1", "sq", "s2", "rstd", "norm")
W_CHUNK = 32           # 가중치 DMA 한 번에 싣는 수축 타일 수(fp8에서 partition당 4 KiB). 짝수여야 한다
FP8_MAX = {"e4m3": 240.0, "e5m2": 57344.0}   # nl.float8_e4m3은 inf/NaN이 있는 옛 형식이라 최대 240


def _nl_fp8(fmt):
    return nl.float8_e4m3 if fmt == "e4m3" else nl.float8_e5m2


# ---------------------------------------------------------------------------
# 벡터 배치(호스트와 커널이 같이 쓴다)
# ---------------------------------------------------------------------------

def vec_columns(Dt, Ht, B, has_o1_bias=False, has_a2_sub=False, has_o2_bias=False):
    """묶음 벡터 배열 [128, NV]의 열 배치 -> ({이름: (시작 열, 샘플 수, 타일 수)}, NV).

    이름마다 vec[p, 시작 + b*타일 수 + t] = v[b, t*128 + p]이다. 샘플과 무관한 벡터는 샘플 수 1.
    """
    cols = {}
    c = 0
    for name, nb, nt, on in (("a1_scale", B, Dt, True), ("a1_bias", B, Dt, True), ("o2_scale", B, Dt, True),
                             ("o2_bias", B, Dt, has_o2_bias), ("o1_scale", 1, Ht, True),
                             ("a2_scale", 1, Ht, True), ("o1_bias", B, Ht, has_o1_bias),
                             ("a2_sub", B, Ht, has_a2_sub)):
        if on:
            cols[name] = (c, nb, nt)
            c += nb * nt
    return cols, c


# ---------------------------------------------------------------------------
# 호스트 쪽 도우미(NumPy)
# ---------------------------------------------------------------------------

def np_fp8(fmt):
    import ml_dtypes
    return {"e4m3": ml_dtypes.float8_e4m3, "e5m2": ml_dtypes.float8_e5m2}[fmt]


def pow2_scale(amax, vmax):
    """amax * s <= vmax 인 가장 큰 2의 거듭제곱 s."""
    amax = float(amax)
    if amax <= 0.0:
        return 1.0
    return 2.0 ** math.floor(math.log2(vmax / amax))


def fp8_quantize(w, fmt="e4m3", scale=None, split=False):
    """텐서 하나를 2의 거듭제곱 배율 하나로 FP8에 맞춘다 -> (hi, s) 또는 split이면 (hi, lo, s).

    hi = fp8(w * s), lo = fp8(w * s - hi). s는 max|w| * s <= FP8 최대값인 가장 큰 2의 거듭제곱이다.
    """
    import numpy as np
    w32 = np.asarray(w, dtype=np.float32)
    s = pow2_scale(np.abs(w32).max(), FP8_MAX[fmt]) if scale is None else float(scale)
    ws = w32 * np.float32(s)
    f8 = np_fp8(fmt)
    hi = ws.astype(f8)
    if not split:
        return hi, s
    lo = (ws - hi.astype(np.float32)).astype(f8)
    return hi, lo, s


def fp8_tile_weight(hi, lo=None, n_prot=0):
    """FP8 가중치 [d_out, d_in](nn.Linear.weight 방향) -> 커널 배치 [128, d_out/128 * n_kt, 128].

    출력 타일 o마다 수축 타일 n_kt = (d_in/128을 짝수로 올림) + 2 * (n_prot/128)개가 이어진다.
        w_t[p, o*n_kt + k, i] = hi[o*128 + i, k*128 + p]              (정규, 넘치는 칸은 0)
        w_t[p, o*n_kt + n_ke + 2g,     i] = hi[o*128 + i, g*128 + p]  (보호 그룹 g의 w_hi)
        w_t[p, o*n_kt + n_ke + 2g + 1, i] = lo[o*128 + i, g*128 + p]  (보호 그룹 g의 w_lo)
    모델을 올릴 때 한 번 한다. torch로 넘길 때는 .view(np.uint8)로 비트를 그대로 넘긴다(torch에는
    옛 e4m3 형식이 없다. 커널이 uint8을 FP8로 다시 해석한다).
    """
    import numpy as np
    d_out, d_in = hi.shape
    assert d_out % P == 0 and d_in % P == 0, "d_out and d_in must be multiples of 128"
    n_out, n_k = d_out // P, d_in // P
    n_ke = n_k + n_k % 2
    G = n_prot // P
    assert n_prot % P == 0 and G <= n_k, "n_prot must be a multiple of 128 and <= d_in"
    assert G == 0 or lo is not None, "protected features need the lo part"
    wpad = np.zeros((d_out, n_ke * P), dtype=hi.dtype)
    wpad[:, :d_in] = hi
    parts = [wpad.reshape(n_out, P, n_ke, P).transpose(3, 0, 2, 1)]          # [p, o, k, i]
    if G:
        h = hi[:, :G * P].reshape(n_out, P, G, P).transpose(3, 0, 2, 1)
        l = lo[:, :G * P].reshape(n_out, P, G, P).transpose(3, 0, 2, 1)
        parts.append(np.stack([h, l], axis=3).reshape(P, n_out, 2 * G, P))
    t = np.concatenate(parts, axis=2)
    return np.ascontiguousarray(t.reshape(P, n_out * t.shape[2], P))


def ffn_fp8_pack_vectors(a1_scale, a1_bias, o1_scale, o2_scale, a2_scale, o1_bias=None, a2_sub=None,
                         o2_bias=None):
    """호스트 벡터를 커널의 묶음 배열로 -> (vecs [128, NV] float32, 커널 kwargs).

    a1_scale, a1_bias, o2_scale, o2_bias: [B, D].  o1_scale, a2_scale: [H].  o1_bias, a2_sub: [B, H].
    """
    import numpy as np
    a1_scale = np.asarray(a1_scale, np.float32)
    B, D = a1_scale.shape
    H = np.asarray(o1_scale).shape[-1]
    Dt, Ht = D // P, H // P
    flags = {"has_o1_bias": o1_bias is not None, "has_a2_sub": a2_sub is not None,
             "has_o2_bias": o2_bias is not None}
    cols, nv = vec_columns(Dt, Ht, B, **flags)
    vec = np.zeros((P, nv), np.float32)
    src = {"a1_scale": a1_scale, "a1_bias": a1_bias, "o2_scale": o2_scale, "o2_bias": o2_bias,
           "o1_scale": o1_scale, "a2_scale": a2_scale, "o1_bias": o1_bias, "a2_sub": a2_sub}
    for name, (c0, nb, nt) in cols.items():
        v = np.asarray(src[name], np.float32).reshape(nb, nt, P)
        vec[:, c0:c0 + nb * nt] = v.transpose(2, 0, 1).reshape(P, nb * nt)
    return vec, dict(batch=B, **flags)


def ffn_fp8_prepare(w1, w2, scale1p, shift, gate, fmt="e4m3", a1_amax=None, a2_amax=None, b1=None, b2=None,
                    n_prot1=0, n_prot2=0, w_scales=None, prot_mode="both"):
    """평균 빼기 없는 가장 단순한 배율 설계(plain FP8)로 커널 입력을 만든다(NumPy).

    w1 [H, D], w2 [D, H]: 선형층 가중치(nn.Linear.weight). scale1p, shift, gate: [B, D].
    가중치는 텐서마다 2의 거듭제곱 배율 하나. 첫 층 입력 h = xn*(1+scale) + shift도 배율 s1 하나를 쓰고,
    a1_amax를 주지 않으면 |xn| <= sqrt(D)에서 나오는 상한으로 정한다(넘칠 수 없다는 증명이 된다).
    은닉 g의 배율 s2는 a2_amax(호스트가 아는 |g|의 크기)로 정하고, 넘치는 값은 커널이 240에서 자른다.
    -> dict: 커널 입력(w1q, w2q, vecs, kwargs), 기준 구현용(w1_hi.., vec), 쓴 배율.
    """
    import numpy as np
    vmax = FP8_MAX[fmt]
    scale1p = np.asarray(scale1p, np.float32)
    shift = np.asarray(shift, np.float32)
    gate = np.asarray(gate, np.float32)
    B, D = scale1p.shape
    H = np.asarray(w1).shape[0]
    ws = w_scales or {}
    assert prot_mode in ("both", "x"), "prot_mode must be 'both' or 'x'"
    lo1, lo2 = prot_mode == "both" and n_prot1 > 0, prot_mode == "both" and n_prot2 > 0   # 가중치의 lo가 필요한가
    w1q = fp8_quantize(w1, fmt, ws.get("w1"), split=lo1)
    w2q = fp8_quantize(w2, fmt, ws.get("w2"), split=lo2)
    s_w1, s_w2 = w1q[-1], w2q[-1]
    if a1_amax is None:
        # LayerNorm 출력은 |xn| <= sqrt(D)다. 통계의 반올림 여유로 0.1%를 더 둔다.
        a1_amax = float(np.max(np.sqrt(D) * 1.001 * np.abs(scale1p) + np.abs(shift)))
    s1 = pow2_scale(a1_amax, vmax)
    s2 = pow2_scale(a2_amax, vmax) if a2_amax is not None else 1.0
    vec = {
        "a1_scale": scale1p * s1, "a1_bias": shift * s1,
        "o1_scale": np.full(H, 1.0 / (s_w1 * s1), np.float32),
        "o1_bias": None if b1 is None else np.broadcast_to(np.asarray(b1, np.float32), (B, H)).copy(),
        "a2_scale": np.full(H, s2, np.float32), "a2_sub": None,
        "o2_scale": gate / np.float32(s_w2 * s2),
        "o2_bias": None if b2 is None else gate * np.asarray(b2, np.float32)[None, :],
    }
    vecs, kw = ffn_fp8_pack_vectors(**vec)
    kw.update(a2_max=vmax, fmt=fmt, n_prot1=n_prot1, n_prot2=n_prot2)
    if prot_mode != "both":
        kw["prot_mode"] = prot_mode
    return {
        "w1q": fp8_tile_weight(w1q[0], w1q[1] if lo1 else None, n_prot1 if lo1 else 0),
        "w2q": fp8_tile_weight(w2q[0], w2q[1] if lo2 else None, n_prot2 if lo2 else 0),
        "vecs": vecs, "kw": kw, "vec": vec,
        "w1_hi": w1q[0], "w1_lo": w1q[1] if lo1 else None,
        "w2_hi": w2q[0], "w2_lo": w2q[1] if lo2 else None,
        "scales": {"w1": s_w1, "w2": s_w2, "a1": s1, "a2": s2, "a1_amax": a1_amax, "a2_amax": a2_amax},
    }


def ffn_fp8_unpack_sums(sums, D, H):
    """커널의 sums [코어 수, 128, B, D/128 + H/128] -> (h_sum [B, D], g_sum [B, H]). 코어별 부분합을 더한다."""
    import numpy as np
    s = np.asarray(sums, np.float64).sum(axis=0)            # [128, B, Dt + Ht]
    Dt = D // P
    B = s.shape[1]
    h = s[:, :, :Dt].transpose(1, 2, 0).reshape(B, D)
    g = s[:, :, Dt:].transpose(1, 2, 0).reshape(B, H)
    return h.astype(np.float32), g.astype(np.float32)


def _gelu_np(z):
    """erf GELU. erf는 Abramowitz-Stegun 7.1.26(절대 오차 1.5e-7)이다. FP8 반올림(2^-4)에 비하면 충분하다."""
    import numpy as np
    u = np.abs(z) * np.float32(1.0 / math.sqrt(2.0))
    t = 1.0 / (1.0 + 0.3275911 * u)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf = 1.0 - poly * np.exp(-u * u)
    erf = np.where(z < 0, -erf, erf)
    return (0.5 * z * (1.0 + erf)).astype(np.float32)


def ffn_half_fp8_ref(x_T, w1_hi, w2_hi, vec, batch=1, a2_max=240.0, a2_min=None, act="gelu", eps=1e-6,
                     fmt="e4m3", w1_lo=None, w2_lo=None, n_prot1=0, n_prot2=0, sums=False, prot_mode="both"):
    """커널과 같은 식의 NumPy 기준 구현. FP8 변환은 ml_dtypes(가까운 짝수 반올림)다.

    x_T [D, T](bf16이나 fp32), w1_hi [H, D], w2_hi [D, H]: FP8 배열. vec: ffn_fp8_prepare의 "vec"(이름별 벡터).
    -> dict: upd(갱신항 out - x, fp32 [D, T]), out(fp32), 그리고 sums이면 h_sum [B, D], g_sum [B, H].
    """
    import numpy as np
    f8 = np_fp8(fmt)
    x = np.asarray(x_T, dtype=np.float32)
    D, T = x.shape
    B = batch
    ts = T // B
    bt = np.repeat(np.arange(B), ts)

    def per_tok(v):            # [B, n] -> [n, T]
        return None if v is None else np.asarray(v, np.float32)[bt].T

    def q(v):
        return v.astype(f8).astype(np.float32)

    x64 = x.astype(np.float64)
    mu = x64.mean(axis=0, keepdims=True)
    d = x64 - mu
    var = (d * d).mean(axis=0, keepdims=True)
    xn = (d / np.sqrt(var + eps)).astype(np.float32)
    h = xn * per_tok(vec["a1_scale"]) + per_tok(vec["a1_bias"])
    h8 = q(h)
    y1 = w1_hi.astype(np.float32) @ h8
    G1 = n_prot1 // P
    if G1:
        k = G1 * P
        h_lo = q(h[:k] - h8[:k])
        y1 += w1_hi[:, :k].astype(np.float32) @ h_lo
        if prot_mode == "both":
            y1 += w1_lo[:, :k].astype(np.float32) @ h8[:k]
    z = y1 * np.asarray(vec["o1_scale"], np.float32)[:, None]
    if vec.get("o1_bias") is not None:
        z = z + per_tok(vec["o1_bias"])
    if act == "gelu":
        g = _gelu_np(z)
    elif act == "relu":
        g = np.maximum(z, 0)
    elif act == "identity":
        g = z
    else:
        raise ValueError(f"reference has no activation {act}")
    del z
    v = g if vec.get("a2_sub") is None else g - per_tok(vec["a2_sub"])
    v = np.minimum(v * np.asarray(vec["a2_scale"], np.float32)[:, None], np.float32(a2_max))
    if a2_min is not None:
        v = np.maximum(v, np.float32(a2_min))
    g8 = q(v)
    y2 = w2_hi.astype(np.float32) @ g8
    G2 = n_prot2 // P
    if G2:
        k = G2 * P
        g_lo = q(v[:k] - g8[:k])
        y2 += w2_hi[:, :k].astype(np.float32) @ g_lo
        if prot_mode == "both":
            y2 += w2_lo[:, :k].astype(np.float32) @ g8[:k]
    upd = y2 * per_tok(vec["o2_scale"])
    if vec.get("o2_bias") is not None:
        upd = upd + per_tok(vec["o2_bias"])
    res = {"upd": upd, "out": x + upd, "h_absmax": float(np.abs(h).max()), "v_absmax": float(np.abs(v).max()),
           "g_clipped": int((g8 >= a2_max).sum())}
    if sums:
        res["h_sum"] = h.reshape(D, B, ts).sum(axis=2).T.astype(np.float32)
        res["h8_sum"] = h8.reshape(D, B, ts).sum(axis=2).T.astype(np.float32)
        res["g_sum"] = g.reshape(-1, B, ts).sum(axis=2).T.astype(np.float32)
    return res


def ffn_fp8_sbuf_bytes(D, H, B, tok_block, ln_chunk, ln_keep_d, w_ring, w_chunk=W_CHUNK, out_bytes=2,
                       ln_presum=True, n_prot1=0, n_prot2=0, x_bytes=2):
    """partition당 SBUF 사용량 추정(바이트). 커널이 한 번만 잡는 버퍼와 루프 안 임시값의 회전분을 센다."""
    Dt, Ht = D // P, H // P
    Dte, Hte = Dt + Dt % 2, Ht + Ht % 2
    _, nv = vec_columns(Dt, Ht, B, True, True, True)
    return ((n_prot2 // P + Hte) * tok_block           # 은닉 g8 (fp8)
            + (n_prot1 // P + Dte) * tok_block         # 첫 층 입력 h8 (fp8)
            + x_bytes * Dt * tok_block                 # x 블록 (bf16이면 2바이트, fp32면 4바이트)
            + (0 if ln_presum else 2 * Dt * ln_chunk)  # 제곱 (bf16, 미리 더하기를 안 쓸 때만)
            + (4 * Dt * ln_chunk if ln_keep_d else 0)  # 평균을 뺀 값 (fp32)
            + 2 * w_ring * w_chunk * P                 # 가중치 링 두 개 (fp8)
            + 8 * 4 * ln_chunk                         # LN 임시값 (fp32)
            + 2 * (x_bytes + out_bytes) * tok_block    # residual 재적재, 출력 스테이징
            + 6 * 4 * F_MOV                            # 은닉 g, 갱신항 임시값 (fp32) 회전분
            + 4 * nv + 2 * P + 4 * P)                  # 묶음 벡터, 1 행렬


def ffn_fp8_plan(D, H, B, tok_block=None, ln_keep_d=None, w_ring=8, w_chunk=W_CHUNK, budget=SBUF_BYTES_TRN2,
                 out_bytes=2, ln_presum=True, n_prot1=0, n_prot2=0, x_bytes=2, pin_out_bytes=None):
    """(tok_block, ln_chunk, ln_keep_d, bytes). 지정하지 않은 값은 SBUF에 들어가는 가장 빠른 쪽으로 고른다.

    pin_out_bytes: 계획 고정(ffn.ffn_plan과 같다). 계획은 출력 원소가 이 크기일 때의 것, 바이트는 out_bytes로 센다.
    """
    pb = out_bytes if pin_out_bytes is None else pin_out_bytes
    blocks = [tok_block] if tok_block is not None else [512, 384, 256, 128]
    keeps = [ln_keep_d] if ln_keep_d is not None else [True, False]
    for tb in blocks:
        for keep in keeps:
            c = min(LN_CHUNK, tb)
            if ffn_fp8_sbuf_bytes(D, H, B, tb, c, keep, w_ring, w_chunk, pb, ln_presum, n_prot1, n_prot2,
                                  x_bytes) <= budget:
                return tb, c, keep, ffn_fp8_sbuf_bytes(D, H, B, tb, c, keep, w_ring, w_chunk, out_bytes, ln_presum,
                                                       n_prot1, n_prot2, x_bytes)
    tb, keep = blocks[-1], keeps[-1]
    c = min(LN_CHUNK, tb)
    return tb, c, keep, ffn_fp8_sbuf_bytes(D, H, B, tb, c, keep, w_ring, w_chunk, out_bytes, ln_presum,
                                           n_prot1, n_prot2, x_bytes)


# ---------------------------------------------------------------------------
# 커널
# ---------------------------------------------------------------------------

def _linear_fp8(w_hbm, ring, n_out, n_kt, mov_pair, tok_tiles, evac, before_out=None, w_dma=None, lead=0,
                xlo_pair=None, n_xlo=0):
    """out_tile[o] = sum_q w[o, 쌍 q].T @ mov(쌍 q) 를 double_row 행렬곱으로 PSUM에 쌓고 evac에 넘긴다.

    w_hbm:  HBM [128, n_out*n_kt, 128] fp8 (fp8_tile_weight 배치)
    ring:   SBUF [128, NR, KC, 128] 가중치 링. 덩어리는 선형 색인 o*n_kt + k의 KC개 구간이다.
    mov_pair(q, n0, nsz): 수축 쌍 q의 moving [128, 2, nsz] (토큰 n0부터)
    evac(o, accs), before_out(o): ffn._linear_fm과 같다.
    lead:   앞쪽 출력 타일 lead개는 쌍을 바깥 루프로 돈다(쌍 q가 준비되는 대로 lead개 타일에 모두 쓴다).
            커널의 첫 블록처럼 moving이 쌍 단위로 조금씩 준비될 때 Tensor Engine이 기다리는 시간을 줄인다.
            그 타일들의 가중치가 링에 이미 있어야 한다(먼저 싣는 덩어리 NR-1개 안).
    xlo_pair(q, n0, nsz), n_xlo: 앞쪽 수축 쌍 n_xlo개는 같은 stationary로 행렬곱을 하나 더 한다. moving은
            그 쌍의 활성값 나머지(x - fp8(x))다(prot_mode="x").
    """
    nr, kc = ring.shape[1], ring.shape[2]
    assert kc % 2 == 0 and n_kt % 2 == 0, "chunk and K-tile counts must be even (pairs never straddle chunks)"
    n_lin = n_out * n_kt
    n_ch = _cdiv(n_lin, kc)
    issued = [0]

    def issue_upto(n):
        """덩어리 issued..n-1을 싣는다. 덩어리 c는 링 칸 c % NR에 들어간다."""
        while issued[0] < min(n, n_ch):
            c = issued[0]
            l0 = c * kc
            sz = min(kc, n_lin - l0)
            nisa.dma_copy(dst=ring[0:P, c % nr, 0:sz, 0:P], src=w_hbm[0:P, l0:l0 + sz, 0:P], **_dma_kw(w_dma))
            issued[0] += 1

    def mm(acc, o, q, n0, nsz):
        c, kk = divmod(o * n_kt + 2 * q, kc)
        st = ring[0:P, c % nr, kk:kk + 2, 0:P]
        nisa.nc_matmul(dst=acc[0:P, 0:nsz], stationary=st, moving=mov_pair(q, n0, nsz),
                       perf_mode=nisa.matmul_perf_mode.double_row, accumulate=(q > 0))
        if q < n_xlo:
            nisa.nc_matmul(dst=acc[0:P, 0:nsz], stationary=st, moving=xlo_pair(q, n0, nsz),
                           perf_mode=nisa.matmul_perf_mode.double_row, accumulate=True)

    def new_accs():
        # PSUM bank마다 따로 할당한다. 한 타일을 잘라 누산하면 칩에서 값이 틀어진다(ffn.py와 같다).
        return [nl.ndarray((P, F_MOV), dtype=nl.float32, buffer=nl.psum) for _ in tok_tiles]

    issue_upto(nr - 1)
    lead = min(lead, n_out)
    if lead > 1:
        assert ((lead * n_kt - 1) // kc) < nr - 1, "lead tiles must fit in the prefetched chunks"
        for o in range(lead):
            if before_out is not None:
                before_out(o)
        accs = {o: new_accs() for o in range(lead)}
        for q in range(n_kt // 2):
            for o in range(lead):
                for n, (n0, nsz) in enumerate(tok_tiles):
                    mm(accs[o][n], o, q, n0, nsz)
        for o in range(lead):
            evac(o, accs[o])
    else:
        lead = 0
    for o in range(lead, n_out):
        if before_out is not None:
            before_out(o)
        accs = new_accs()
        for q in range(n_kt // 2):
            c, kk = divmod(o * n_kt + 2 * q, kc)
            if q == 0 or kk == 0:
                # 덩어리 c를 처음 쓰는 지점: c보다 앞 덩어리는 프로그램 순서상 다 썼으므로 그 칸들을 다시 채운다.
                issue_upto(c + nr)
            for n, (n0, nsz) in enumerate(tok_tiles):
                mm(accs[n], o, q, n0, nsz)
        evac(o, accs)


@nki.jit
def ffn_half_fp8_fm(x_T, w1q, w2q, vecs, batch=1, a2_max=240.0, a2_min=None, has_o1_bias=False,
                    has_a2_sub=False, has_o2_bias=False, act="gelu", eps=1e-6, fmt="e4m3", n_prot1=0, n_prot2=0,
                    tok_block=None, w_ring=8, w_chunk=W_CHUNK, out_dtype=None, x_dma_split=4, x_dma_spread=8,
                    ln_keep_d=None, ln_presum=True, ln_first_fp32=True, ln_sched=(2, 6, 7, 11), w_dma=None,
                    lead=0, sums=False, x_dma=None, prot_mode="both", pin_plan=True):
    """DiT feed-forward 반쪽(FP8 행렬곱). 반환: 갱신된 residual [D, T], x_T와 같은 dtype(bf16).

    x_T:   [D, T] HBM bf16 또는 fp32. T = batch * (샘플당 토큰), 샘플마다 토큰이 연속 구간이다. fp32면 잔차를
           반올림 없이 읽고 쓴다(출력도 fp32). 잔차 값이 커서 bf16 저장의 반올림이 통과 오차의 절반을 만든다.
    w1q:   [128, H/128 * n_kt1, 128] fp8, fp8_tile_weight(W1q, n_prot=n_prot1). n_kt1 = 짝수(D/128) + 2*n_prot1/128
    w2q:   [128, D/128 * n_kt2, 128] fp8, fp8_tile_weight(W2q, n_prot=n_prot2)
           둘 다 uint8/int8이면 비트를 그대로 fmt의 FP8로 다시 해석한다(torch에서 부를 때).
    vecs:  [128, NV] float32, ffn_fp8_pack_vectors의 묶음 벡터. batch와 has_*는 그 함수가 돌려주는 값을 넘긴다.
    a2_max, a2_min: 은닉 활성값을 FP8로 바꾸기 직전에 자르는 위(와 아래) 값. 컴파일 시점 상수.
    act:   ffn.ACTIVATIONS의 키. Anima는 "gelu"(erf).
    fmt:   "e4m3"(기본) 또는 "e5m2". 활성값 버퍼와 가중치 모두 이 형식이다.
    n_prot1, n_prot2: 보호 특징 수(128의 배수, 0이면 끈다). 가중치 배치와 같은 값이어야 한다.
    prot_mode: "both"(가중치와 활성값의 나머지를 모두 싣는다. 가중치에 lo 타일이 붙어 있어야 한다) 또는
               "x"(활성값의 나머지만. 가중치는 보호가 없을 때의 배치 그대로이고 n_prot은 256의 배수).
    tok_block, x_dma_split, ln_keep_d, ln_presum, ln_first_fp32, w_dma: ffn_half_fm과 같다.
    w_ring:  가중치 링 깊이(먼저 싣는 덩어리 수 + 1). 덩어리 하나가 행렬곱 16개(3.5 us)라서 BF16 판보다 깊게 둔다
             (T=8192에서 4: 1.869 ms, 6: 1.843 ms, 8: 1.833 ms).
    lead:    첫 블록 첫 행렬곱의 앞쪽 출력 타일 몇 개를 쌍 바깥 루프로 돌릴지(_linear_fp8의 lead).
             T=8192에서 0/4/6/8이 1 us 안에서 같았다(시작은 첫 블록 LN이 정한다). 기본은 0.
    sums:    True면 (out, sums)를 돌려준다. sums [코어 수, 128, B, D/128 + H/128] fp32는 코어마다 샘플별·특징별
             토큰 합이다: 첫 층 입력 h = xn*a1_scale + a1_bias(반올림 전)와 은닉 g(자르기·반올림 전).
             ffn_fp8_unpack_sums가 코어를 더해 [B, D], [B, H]로 바꾼다. 다음 샘플링 스텝이 토큰 평균을 빼는 데 쓴다.
             값을 만드는 ScalarE 명령의 누산 레지스터로 더하므로 따로 읽는 패스가 없다.
    w_chunk: 가중치 DMA 한 번의 수축 타일 수(짝수).
    x_dma_spread: 다음 블록의 x를 첫 행렬곱 동안 몇 조각으로 나눠 싣는지.
    x_dma:   첫 블록 x DMA의 발행 경로(_dma_kw: "sync", "act", None=컴파일러 기본). hwdge(sync, act)는 기본보다
             13 us 느렸다.
    ln_sched: 다음 블록 LN 단계의 위치(둘째 행렬곱 출력 타일 16분의 몇): (s1 행렬곱, s2 행렬곱, rstd, 정규화 끝).
             presum은 0..s1, 제곱은 s1..s2, 정규화는 rstd..끝에 고르게 퍼진다.
    out_dtype: None이면 x_T와 같다. float32를 주면 out - x가 갱신항을 bf16 반올림 없이 드러낸다(검증용).
    pin_plan: 계획 고정(ffn_half_fm과 같다). True면 out_dtype을 줘도 SBUF 계획은 출력이 잔차 dtype일 때의 것이다.

    D, H는 128의 배수, T >= 1. LNC=1/2 모두 된다.
    """
    D, T = x_T.shape
    B = batch
    Dt = D // P
    Dte = Dt + Dt % 2
    G1, G2 = n_prot1 // P, n_prot2 // P
    assert D % P == 0, "D must be a multiple of 128"
    assert n_prot1 % P == 0 and n_prot2 % P == 0, "n_prot must be a multiple of 128"
    assert G1 <= Dt, "n_prot1 > D"
    assert prot_mode in ("both", "x"), "prot_mode must be 'both' or 'x'"
    x_only = prot_mode == "x"
    assert not x_only or (G1 % 2 == 0 and G2 % 2 == 0), "prot_mode='x' needs n_prot in multiples of 256"
    n_kt1 = Dte + (0 if x_only else 2 * G1)
    Ht = w1q.shape[1] // n_kt1
    Hte = Ht + Ht % 2
    n_kt2 = Hte + (0 if x_only else 2 * G2)
    H = Ht * P
    assert tuple(w1q.shape) == (P, Ht * n_kt1, P), "w1q must be [128, H/128 * n_kt1, 128] (fp8_tile_weight)"
    assert tuple(w2q.shape) == (P, Dt * n_kt2, P), "w2q must be [128, D/128 * n_kt2, 128] (fp8_tile_weight)"
    assert G2 <= Ht, "n_prot2 > H"
    assert T % B == 0, "T must be a multiple of the batch size"
    assert tok_block is None or tok_block % P == 0, "tok_block must be a multiple of 128"
    assert act in ACTIVATIONS, f"unsupported activation {act}"
    cols, nv = vec_columns(Dt, Ht, B, has_o1_bias, has_a2_sub, has_o2_bias)
    assert tuple(vecs.shape) == (P, nv), f"vecs must be [128, {nv}] (ffn_fp8_pack_vectors)"
    act_op = ACTIVATIONS[act]
    tok_per_sample = T // B
    xdt = x_T.dtype                    # 잔차의 dtype (bf16 또는 fp32)
    bf16 = nl.bfloat16                 # 통계 행렬곱에 넣는 조각의 dtype
    fp32 = nl.float32
    assert xdt in (bf16, fp32), "x_T must be bf16 or fp32"
    x32 = xdt == fp32
    assert ln_presum or not x32, "fp32 residual needs ln_presum=True (statistics matmuls take bf16 pieces)"
    f8 = _nl_fp8(fmt)
    # torch에는 옛 e4m3 형식이 없어서 가중치를 uint8 비트로 받는다. 같은 크기라 보기만 바꾼다.
    if w1q.dtype != f8:
        assert w1q.dtype in (nl.uint8, nl.int8), f"w1q dtype {w1q.dtype} is neither {fmt} nor uint8/int8"
        w1q = w1q.view(f8)
    if w2q.dtype != f8:
        assert w2q.dtype in (nl.uint8, nl.int8), f"w2q dtype {w2q.dtype} is neither {fmt} nor uint8/int8"
        w2q = w2q.view(f8)

    o_dt = x_T.dtype if out_dtype is None else out_dtype
    out = nl.ndarray((D, T), dtype=o_dt, buffer=nl.shared_hbm)

    # ---- SBUF 계획. 넘치면 컴파일러 할당기가 NCC_INLA001로 죽고 시뮬레이터는 잡지 못하므로 여기서 먼저 막는다.
    budget = sbuf_budget()
    x_bytes = 4 if x32 else 2
    tok_block, ln_chunk, ln_keep_d, sbuf_need = ffn_fp8_plan(
        D, H, B, tok_block, ln_keep_d, w_ring, w_chunk, budget,
        4 if (out_dtype is not None or x32) else 2, ln_presum, n_prot1, n_prot2, x_bytes,
        pin_out_bytes=x_bytes if pin_plan else None)
    assert sbuf_need <= budget, (
        f"SBUF per partition: need ~{sbuf_need} B > {budget} B; lower tok_block or w_ring"
        + ("" if out_dtype is None else " (the out_dtype validation variant keeps the production plan: pin_plan)"))
    TB = tok_block

    n_prog = nl.num_programs()
    pid = nl.program_id(0)
    per_core = _cdiv(_cdiv(T, n_prog), 64) * 64
    t_lo = min(T, pid * per_core)
    t_hi = min(T, t_lo + per_core)
    blocks = [(t0, min(TB, t_hi - t0)) for t0 in range(t_lo, t_hi, TB)]

    # ---- 토큰 합(sums): 값을 만드는 ScalarE 명령마다 [128, 1] 부분합 칸 하나. 칸 색인은 토큰 구간 시작으로 찾는다.
    h_ent, g_ent = {}, {}
    h_part = g_part = None
    if sums:
        for t0, tb in blocks:
            for c0 in range(0, tb, min(LN_CHUNK, TB)):
                for off, n, b in _segments(t0 + c0, min(min(LN_CHUNK, TB), tb - c0), tok_per_sample):
                    h_ent[t0 + c0 + off] = (len(h_ent), b)
            for n0, nsz in _tok_tiles(tb):
                for off, ln, b in _segments(t0 + n0, nsz, tok_per_sample):
                    g_ent[t0 + n0 + off] = (len(g_ent), b)
        sums_out = nl.ndarray((n_prog, P, B, Dt + Ht), dtype=fp32, buffer=nl.shared_hbm)
        h_part = nl.ndarray((P, Dt, max(1, len(h_ent))), dtype=fp32, buffer=nl.sbuf)
        g_part = nl.ndarray((P, Ht, max(1, len(g_ent))), dtype=fp32, buffer=nl.sbuf)

    def red_kw(part, row, ent, t_abs):
        """ScalarE 명령 하나의 결과를 자유 축으로 더해 part[:, row, 칸]에 쓰는 인자."""
        if not sums:
            return {}
        e = ent[t_abs][0]
        return {"reduce_op": nl.add, "reduce_res": part[0:P, row, e:e + 1],
                "reduce_cmd": nisa.reduce_cmd.reset_reduce}

    # ---- 상수와 묶음 벡터(DMA 한 번, partition마다 연속)
    ones = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    ones32 = nl.ndarray((P, P), dtype=fp32, buffer=nl.sbuf)
    nisa.memset(dst=ones32, value=1.0)
    vec_sb = nl.ndarray((P, nv), dtype=fp32, buffer=nl.sbuf)

    def vcol(name, b, t):
        c0, nb, nt = cols[name]
        c = c0 + (b if nb > 1 else 0) * nt + t
        return vec_sb[0:P, c:c + 1]

    # ---- 큰 버퍼는 한 번만 잡고 블록마다 다시 쓴다.
    # h8buf 행: [0, G1) 보호 그룹의 x_lo, [G1, G1+Dt) 정규 h8, 홀수면 0 행 하나. g8buf도 같은 배치다.
    R1, R2 = G1 + Dte, G2 + Hte
    h8buf = nl.ndarray((P, R1, TB), dtype=f8, buffer=nl.sbuf)
    g8buf = nl.ndarray((P, R2, TB), dtype=f8, buffer=nl.sbuf)
    if Dt % 2:
        nisa.memset(dst=h8buf[0:P, G1 + Dt, 0:TB], value=0.0)
    if Ht % 2:
        nisa.memset(dst=g8buf[0:P, G2 + Ht, 0:TB], value=0.0)
    x_sb = nl.ndarray((P, Dt, TB), dtype=xdt, buffer=nl.sbuf)        # 블록 전체(다음 블록 것을 첫 행렬곱 중에 싣는다)
    d_sb = nl.ndarray((P, Dt, ln_chunk), dtype=fp32, buffer=nl.sbuf) if ln_keep_d else None
    w1_ring = nl.ndarray((P, w_ring, w_chunk, P), dtype=f8, buffer=nl.sbuf)
    w2_ring = nl.ndarray((P, w_ring, w_chunk, P), dtype=f8, buffer=nl.sbuf)
    inv_d = 1.0 / D

    def mov_pair(buf, rows, g_prot, n_reg_pairs):
        """수축 쌍 q의 moving. 정규 쌍은 이웃한 두 행, 보호 쌍 g는 행 g(x_lo)와 행 g_prot+g(x_hi)."""
        def f(q, n0, nsz):
            if q < n_reg_pairs:
                r = g_prot + 2 * q
                return buf[0:P, r:r + 2, n0:n0 + nsz]
            g = q - n_reg_pairs
            return buf.ap(pattern=[[rows * TB, P], [g_prot * TB, 2], [1, nsz]], offset=g * TB + n0)
        return f

    mov1 = mov_pair(h8buf, R1, G1, Dte // 2)
    mov2 = mov_pair(g8buf, R2, G2, Hte // 2)

    def xlo_pair(buf):
        """prot_mode="x": 수축 쌍 q의 활성값 나머지. 버퍼 앞쪽 x_lo 행 2q, 2q+1이 그대로 moving 하나다."""
        return lambda q, n0, nsz: buf[0:P, 2 * q:2 * q + 2, n0:n0 + nsz]

    xlo1 = dict(xlo_pair=xlo_pair(h8buf), n_xlo=G1 // 2) if x_only and G1 else {}
    xlo2 = dict(xlo_pair=xlo_pair(g8buf), n_xlo=G2 // 2) if x_only and G2 else {}

    def col_sum_bcast(dst_psum, parts, csz):
        """parts: [P, csz] 타일 목록(같은 토큰들의 특징 타일). dst_psum의 128개 행 모두에 열 합을 쓴다."""
        for k, part in enumerate(parts):
            nisa.nc_matmul(dst=dst_psum[0:P, 0:csz], stationary=ones[0:P, 0:P], moving=part,
                           accumulate=(k > 0))

    def fold_hi_lo(acc, csz):
        """fp32 partition별 부분합을 bf16 hi + lo로 나눈다. 둘의 합은 fp32 값의 상위 약 16비트를 보존한다."""
        hi = nl.ndarray((P, ln_chunk), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=hi[0:P, 0:csz], src=acc[0:P, 0:csz])
        lo = nl.ndarray((P, ln_chunk), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=lo[0:P, 0:csz], data1=acc[0:P, 0:csz], data2=hi[0:P, 0:csz], op=nl.subtract)
        return [hi[0:P, 0:csz], lo[0:P, 0:csz]]

    def mean_sub(k, s1, csz, c0):
        """특징 타일 k에서 토큰 평균을 뺀 값(fp32)."""
        if ln_keep_d:
            d = d_sb[0:P, k, 0:ln_chunk]
        else:
            d = nl.ndarray((P, ln_chunk), dtype=fp32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=d[0:P, 0:csz], data=s1[0:P, 0:csz], op0=nl.multiply,
                                  operand0=-inv_d, op1=nl.add, operand1=x_sb[0:P, k, c0:c0 + csz])
        return d

    def ln_steps(t0, tb, fold=False, first=False, n_load=4, dma=None):
        """블록 [t0, t0+tb)의 LayerNorm과 FP8 변환을 단계별 작은 일로 나눈다(통계는 ffn_half_fm과 같다).

        -> LN 덩어리마다 {단계: [일, ...]}. 단계는 load(x DMA 조각), presum(VectorE 특징 타일 합),
        s1(열 합 행렬곱), sq(평균 빼기와 제곱), s2(제곱합 행렬곱), rstd, norm(정규화와 FP8 쓰기, 특징 타일마다).
        같은 단계 안의 일은 서로 독립이 아니어도 되고 프로그램 순서대로 낸다. 덩어리는 차례대로만 쓴다
        (d_sb를 같이 쓰므로 덩어리 사이에 단계를 섞으면 안 된다).
        """
        chunks = []
        for c0 in range(0, tb, ln_chunk):
            csz = min(ln_chunk, tb - c0)
            st = {}
            S = {k: [] for k in LN_STAGES}
            ns = max(1, min(n_load, Dt))
            for g in range(ns):
                k0, k1 = (Dt * g) // ns, (Dt * (g + 1)) // ns

                def load(k0=k0, k1=k1, c0=c0, csz=csz):
                    nisa.dma_copy(dst=x_sb[0:P, k0:k1, c0:c0 + csz],
                                  src=x_T.ap(pattern=[[T, P], [P * T, k1 - k0], [1, csz]],
                                             offset=k0 * P * T + t0 + c0), **_dma_kw(dma))
                S["load"].append(load)

            def xk(k, c0=c0, csz=csz):
                return x_sb[0:P, k, c0:c0 + csz]

            use_fold = fold and Dt > 1
            if use_fold:
                # VectorE가 특징 타일을 fp32로 먼저 더하고 bf16 hi + lo 두 조각만 행렬곱한다(통계당 행렬곱 2번).
                for k in range(1, Dt):
                    def presum(k=k, csz=csz, st=st, xk=xk):
                        if k == 1:
                            st["acc"] = nl.ndarray((P, ln_chunk), dtype=fp32, buffer=nl.sbuf)
                            nisa.tensor_tensor(dst=st["acc"][0:P, 0:csz], data1=xk(0), data2=xk(1), op=nl.add)
                        else:
                            nisa.tensor_tensor(dst=st["acc"][0:P, 0:csz], data1=st["acc"][0:P, 0:csz],
                                               data2=xk(k), op=nl.add)
                        if k == Dt - 1:
                            st["s1_parts"] = fold_hi_lo(st["acc"], csz)
                    S["presum"].append(presum)

            def s1_mm(csz=csz, st=st, xk=xk, use_fold=use_fold):
                s1 = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.psum)
                if use_fold or not x32:
                    col_sum_bcast(s1, st["s1_parts"] if use_fold else [xk(k) for k in range(Dt)], csz)
                else:
                    # fp32 잔차를 접지 않고 바로 더한다(첫 블록): fp32 행렬곱, stationary는 1 행렬
                    for k in range(Dt):
                        nisa.nc_matmul(dst=s1[0:P, 0:csz], stationary=ones32[0:P, 0:P], moving=xk(k),
                                       accumulate=(k > 0), is_stationary_onezero=True)
                st["s1"] = s1
            S["s1"].append(s1_mm)

            for k in range(Dt):
                def sq(k=k, csz=csz, st=st, c0=c0, use_fold=use_fold):
                    d = mean_sub(k, st["s1"], csz, c0)
                    if use_fold:
                        if k == 0:
                            st["acc2"] = nl.ndarray((P, ln_chunk), dtype=fp32, buffer=nl.sbuf)
                            nisa.activation(dst=st["acc2"][0:P, 0:csz], op=nl.square, data=d[0:P, 0:csz])
                        else:
                            t = nl.ndarray((P, ln_chunk), dtype=fp32, buffer=nl.sbuf)
                            nisa.activation(dst=t[0:P, 0:csz], op=nl.square, data=d[0:P, 0:csz])
                            nisa.tensor_tensor(dst=st["acc2"][0:P, 0:csz], data1=st["acc2"][0:P, 0:csz],
                                               data2=t[0:P, 0:csz], op=nl.add)
                        if k == Dt - 1:
                            st["sq_parts"] = fold_hi_lo(st["acc2"], csz)
                    elif first:
                        # 첫 블록은 Tensor Engine이 놀고 있으므로 fp32 제곱을 fp32 행렬곱으로 바로 더한다(ffn.py 참고).
                        if k == 0:
                            st["s2"] = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.psum)
                        t = nl.ndarray((P, ln_chunk), dtype=fp32, buffer=nl.sbuf)
                        nisa.activation(dst=t[0:P, 0:csz], op=nl.square, data=d[0:P, 0:csz])
                        nisa.nc_matmul(dst=st["s2"][0:P, 0:csz], stationary=ones32[0:P, 0:P], moving=t[0:P, 0:csz],
                                       accumulate=(k > 0), is_stationary_onezero=True)
                    else:
                        if k == 0:
                            st["sq_all"] = nl.ndarray((P, Dt, ln_chunk), dtype=bf16, buffer=nl.sbuf)
                        nisa.activation(dst=st["sq_all"][0:P, k, 0:csz], op=nl.square, data=d[0:P, 0:csz])
                        if k == Dt - 1:
                            st["sq_parts"] = [st["sq_all"][0:P, kk, 0:csz] for kk in range(Dt)]
                S["sq"].append(sq)

            def s2_mm(csz=csz, st=st):
                if "s2" in st:
                    return
                st["s2"] = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.psum)
                col_sum_bcast(st["s2"], st["sq_parts"], csz)
            S["s2"].append(s2_mm)

            def rstd_f(csz=csz, st=st):
                var = nl.ndarray((P, ln_chunk), dtype=fp32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=var[0:P, 0:csz], data=st["s2"][0:P, 0:csz], op0=nl.multiply, operand0=inv_d,
                                   op1=nl.add, operand1=eps)
                # ScalarE rsqrt는 오차가 4e4 ULP라 쓰지 않는다. GpSimd rsqrt는 1 ULP.
                st["rstd"] = nl.ndarray((P, ln_chunk), dtype=fp32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=st["rstd"][0:P, 0:csz], data=var[0:P, 0:csz], op0=nl.rsqrt, operand0=0.0,
                                   engine=nisa.engine.gpsimd)
            S["rstd"].append(rstd_f)

            segs = _segments(t0 + c0, csz, tok_per_sample)
            for k in range(Dt):
                def norm(k=k, c0=c0, csz=csz, st=st, segs=segs):
                    d = d_sb[0:P, k, 0:ln_chunk] if ln_keep_d else mean_sub(k, st["s1"], csz, c0)
                    xn = nl.ndarray((P, ln_chunk), dtype=fp32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=xn[0:P, 0:csz], data1=d[0:P, 0:csz], data2=st["rstd"][0:P, 0:csz],
                                       op=nl.multiply)
                    for off, n, b in segs:
                        sc, bi = vcol("a1_scale", b, k), vcol("a1_bias", b, k)
                        dst = h8buf[0:P, G1 + k, c0 + off:c0 + off + n]
                        if k < G1:
                            # 보호 타일: 반올림 전 값 h를 fp32로 만들고 hi = fp8(h), lo = fp8(h - hi)
                            hf = nl.ndarray((P, ln_chunk), dtype=fp32, buffer=nl.sbuf)
                            nisa.activation(dst=hf[0:P, 0:n], op=nl.copy, data=xn[0:P, off:off + n], scale=sc,
                                            bias=bi, **red_kw(h_part, k, h_ent, t0 + c0 + off))
                            nisa.tensor_copy(dst=dst, src=hf[0:P, 0:n], engine=nisa.engine.vector)
                            nisa.tensor_tensor(dst=h8buf[0:P, k, c0 + off:c0 + off + n], data1=hf[0:P, 0:n],
                                               data2=dst, op=nl.subtract)
                        else:
                            # 범위는 호스트가 보장한다(|xn| <= sqrt(D)). FP8 버퍼에 쓰면 가까운 짝수로 반올림된다.
                            nisa.activation(dst=dst, op=nl.copy, data=xn[0:P, off:off + n], scale=sc, bias=bi,
                                            **red_kw(h_part, k, h_ent, t0 + c0 + off))
                S["norm"].append(norm)
            chunks.append(S)
        return chunks

    def run_all(fns):
        for f in fns:
            f()

    def run_chunks(chunks, stages=LN_STAGES):
        for S in chunks:
            for k in stages:
                run_all(S[k])

    def spread(items, a, b, sched):
        """items를 위치 [a, b) 에 고르게 놓는다(b <= a면 모두 a)."""
        n = len(items)
        for i, f in enumerate(items):
            pos = a if b <= a else a + (i * (b - a)) // n
            sched.setdefault(pos, []).append(f)

    def schedule_layer2(chunks, n_pos):
        """다음 블록 LN 단계를 둘째 행렬곱의 출력 타일 위치(0..n_pos-1)에 배치한다 -> {위치: [일]}.

        덩어리마다 창 하나를 나눠 쓰고, 창 안의 위치는 ln_sched(16분의 몇)로 정한다. Tensor Engine에 가는
        일(s1, s2)이 VectorE/ScalarE 일보다 충분히 뒤에 오게 해서 행렬곱이 기다리지 않게 한다.
        """
        sched = {}
        a_s1, a_s2, a_rstd, a_norm_end = ln_sched
        nc = len(chunks)
        for ci, S in enumerate(chunks):
            w0, w1 = (n_pos * ci) // nc, (n_pos * (ci + 1)) // nc
            wn = max(1, w1 - w0)

            def at(x):
                return w0 + min(wn - 1, (x * wn) // 16)
            spread(S["presum"], at(0), at(a_s1), sched)
            spread(S["s1"], at(a_s1), at(a_s1), sched)
            spread(S["sq"], at(a_s1), at(a_s2), sched)
            spread(S["s2"], at(a_s2), at(a_s2), sched)
            spread(S["rstd"], at(a_rstd), at(a_rstd), sched)
            spread(S["norm"], at(a_rstd), at(a_norm_end), sched)
        return sched

    def quant_hidden(m, b, g, lo, ln):
        """은닉 타일 m의 g(fp32 SBUF) -> g8buf. (g - a2_sub) * a2_scale을 a2_max에서 자르고 FP8로 쓴다.

        Vector Engine tensor_scalar 하나가 연산 둘을 하므로 평균 빼기가 없으면 명령 하나, 있으면 둘이다.
        """
        dst = g8buf[0:P, G2 + m, lo:lo + ln]
        ops = []
        if has_a2_sub:
            ops.append((nl.subtract, vcol("a2_sub", b, m)))
        ops.append((nl.multiply, vcol("a2_scale", 0, m)))
        ops.append((nl.minimum, a2_max))
        if a2_min is not None:
            ops.append((nl.maximum, a2_min))
        prot = m < G2
        cur = g
        for i in range(0, len(ops), 2):
            pair = ops[i:i + 2]
            last = i + 2 >= len(ops)
            if last and not prot:
                d = dst
            else:
                t = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.sbuf)
                d = t[0:P, 0:ln]
            kw = {"op0": pair[0][0], "operand0": pair[0][1]}
            if len(pair) > 1:
                kw.update(op1=pair[1][0], operand1=pair[1][1])
            nisa.tensor_scalar(dst=d, data=cur, engine=nisa.engine.vector, **kw)
            cur = d
        if prot:
            nisa.tensor_copy(dst=dst, src=cur, engine=nisa.engine.vector)
            nisa.tensor_tensor(dst=g8buf[0:P, m, lo:lo + ln], data1=cur, data2=dst, op=nl.subtract)

    if len(blocks) > 0:
        first = ln_steps(*blocks[0], first=ln_first_fp32, n_load=x_dma_split, dma=x_dma)
        run_chunks(first, ("load",))    # 첫 x를 가장 먼저 싣는다(첫 행렬곱까지의 지연이 여기서 정해진다)
        nisa.dma_copy(dst=vec_sb, src=vecs)
        run_chunks(first, LN_STAGES[1:])
    else:
        nisa.dma_copy(dst=vec_sb, src=vecs)

    for bi, (t0, tb) in enumerate(blocks):
        tiles = _tok_tiles(tb)
        nxt = ln_steps(*blocks[bi + 1], fold=ln_presum, n_load=x_dma_spread) if bi + 1 < len(blocks) else []

        # ---- 첫 행렬곱: g = act(y1 * o1_scale + o1_bias). ScalarE가 PSUM을 꺼내고 VectorE가 FP8로 자른다.
        # 다음 블록의 x는 이 동안 조각으로 나눠 싣는다(한꺼번에 내면 가중치 DMA가 밀린다).
        sched1 = {}
        for S in nxt:
            spread(S["load"], 0, max(1, Ht - Ht // 8), sched1)

        def before1(o, sched1=sched1):
            run_all(sched1.get(o, []))

        def evac1(m, accs, tiles=tiles, t0=t0):
            for n, (n0, nsz) in enumerate(tiles):
                for off, ln, b in _segments(t0 + n0, nsz, tok_per_sample):
                    g = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.sbuf)
                    nisa.activation(dst=g[0:P, 0:ln], op=act_op, data=accs[n][0:P, off:off + ln],
                                    scale=vcol("o1_scale", 0, m),
                                    bias=vcol("o1_bias", b, m) if has_o1_bias else None,
                                    **red_kw(g_part, m, g_ent, t0 + n0 + off))
                    quant_hidden(m, b, g[0:P, 0:ln], n0 + off, ln)

        _linear_fp8(w1q, w1_ring, Ht, n_kt1, mov1, tiles, evac1, before_out=before1, w_dma=w_dma,
                    lead=lead if bi == 0 else 0, **xlo1)

        # ---- 둘째 행렬곱: out = x + y2 * o2_scale + o2_bias. 다음 블록의 LayerNorm을 사이사이 끼운다.
        sched2 = schedule_layer2(nxt, Dt) if nxt else {}
        xres = {}

        def before2(j, sched2=sched2, t0=t0, tb=tb):
            run_all(sched2.get(j, []))
            xr = nl.ndarray((P, TB), dtype=xdt, buffer=nl.sbuf)
            nisa.dma_copy(dst=xr[0:P, 0:tb], src=x_T[j * P:(j + 1) * P, t0:t0 + tb])
            xres[j] = xr

        def evac2(j, accs, tiles=tiles, t0=t0, tb=tb):
            xr = xres.pop(j)
            o_sb = nl.ndarray((P, TB), dtype=o_dt, buffer=nl.sbuf)
            for n, (n0, nsz) in enumerate(tiles):
                for off, ln, b in _segments(t0 + n0, nsz, tok_per_sample):
                    lo = n0 + off
                    src = accs[n][0:P, off:off + ln]
                    sc = vcol("o2_scale", b, j)
                    if has_o2_bias:
                        # bias가 있으면 ScalarE가 배율과 bias를 한 번에 걸고 VectorE가 residual을 더한다.
                        t = nl.ndarray((P, F_MOV), dtype=fp32, buffer=nl.sbuf)
                        nisa.activation(dst=t[0:P, 0:ln], op=nl.copy, data=src, scale=sc, bias=vcol("o2_bias", b, j))
                        nisa.tensor_tensor(dst=o_sb[0:P, lo:lo + ln], data1=t[0:P, 0:ln], data2=xr[0:P, lo:lo + ln],
                                           op=nl.add)
                    else:
                        nisa.scalar_tensor_tensor(dst=o_sb[0:P, lo:lo + ln], data=src, op0=nl.multiply, operand0=sc,
                                                  op1=nl.add, operand1=xr[0:P, lo:lo + ln])
            nisa.dma_copy(dst=out[j * P:(j + 1) * P, t0:t0 + tb], src=o_sb[0:P, 0:tb])

        _linear_fp8(w2q, w2_ring, Dt, n_kt2, mov2, tiles, evac2, before_out=before2, w_dma=w_dma, **xlo2)

    if sums:
        res = nl.ndarray((P, B, Dt + Ht), dtype=fp32, buffer=nl.sbuf)
        nisa.memset(dst=res, value=0.0)
        for b in range(B):
            for part, ent, c0, nt in ((h_part, h_ent, 0, Dt), (g_part, g_ent, Dt, Ht)):
                es = [e for e, bb in ent.values() if bb == b]
                if es:
                    # 샘플 b의 칸들은 연속이다(블록과 구간을 토큰 순서로 돈다).
                    nisa.tensor_reduce(dst=res[0:P, b, c0:c0 + nt], op=nl.add, data=part[0:P, 0:nt, es[0]:es[-1] + 1],
                                       axis=(2,))
        nisa.dma_copy(dst=sums_out[pid, 0:P, 0:B, 0:Dt + Ht], src=res)
        return out, sums_out
    return out
