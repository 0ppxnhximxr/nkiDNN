"""FP8 행렬곱의 호스트 쪽 도구: FP8 격자 반올림과, 모델에 걸어 품질 영향을 재는 모의 양자화.

Trn2의 FP8 2배 모드(nisa.nc_matmul의 perf_mode=double_row)는 행렬곱의 두 입력이 모두 FP8
(float8_e4m3 또는 float8_e5m2)이어야 하고, 누산과 출력은 FP32다. 칩에서 BF16/FP32 값을 FP8 버퍼에
쓰면 가까운 짝수로 반올림되고, 범위를 넘으면 inf가 된다(scripts/remote/31_fp8_probe.py로 확인).

여기의 FP8Sim은 실제 FP8 연산이 아니라, 고른 행렬곱의 입력을 FP8로 표현할 수 있는 값으로 바꿔 넣는
모의다(fake quantization). 커널을 짜기 전에 어느 행렬곱을 FP8로 내려도 되는지 GPU에서 재는 데 쓴다.
모듈 이름은 Cosmos-Predict2 계열(blocks.N.{self_attn,cross_attn,mlp}.*)을 따른다. 우리 구현과
ComfyUI 구현의 이름이 같아 둘 다에 걸 수 있다.

행렬곱 묶음(sets)
  ffn    FFN의 두 선형층                         블록당 275 GFLOP (1024², 토큰 4096 기준)
  sproj  셀프 어텐션의 q, k, v, 출력 projection   137
  cproj  크로스 어텐션의 q, 출력 projection        69
  ckv    크로스 어텐션의 k, v projection          프롬프트당 한 번이라 통과 시간에 들지 않는다
  spv    셀프 어텐션의 P·V                         69
  sqk    셀프 어텐션의 Q·Kᵀ                        69
  cpv    크로스 어텐션의 P·V                        9
  cqk    크로스 어텐션의 Q·Kᵀ                       9
"""

import math
import os

import torch
import torch.nn.functional as F

# (가수 비트 수, 정규 범위의 최소 지수, 최대값). NKI의 float8_e4m3은 inf/NaN이 있는 형식이라 최대 240이다.
FMT = {"e4m3": (3, -6, 240.0), "e5m2": (2, -14, 57344.0)}
GFLOP = {"ffn": 274.9, "sproj": 137.4, "cproj": 68.7, "ckv": 0.0, "spv": 68.7, "sqk": 68.7, "cpv": 8.6, "cqk": 8.6}
LINEAR_SETS = {
    "ffn": ("mlp.layer1", "mlp.layer2"),
    "sproj": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.output_proj"),
    "cproj": ("cross_attn.q_proj", "cross_attn.output_proj"),
    "ckv": ("cross_attn.k_proj", "cross_attn.v_proj"),
}
# LayerNorm·변조 바로 뒤에 오는 선형층. 입력이 LN(x)·(1+scale) + shift라서 shift 성분을 미리 안다.
LN_FED = ("mlp.layer1", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "cross_attn.q_proj")
# 선형층별 행렬곱 연산량(블록당 GFLOP, 1024², 토큰 4096). 묶음의 값을 층 수로 나눈 것이다.
LAYER_GFLOP = {suffix: GFLOP[name] / len(suffixes) for name, suffixes in LINEAR_SETS.items() for suffix in suffixes}


def protect_frac(protect, name):
    """층 이름(또는 접미사)에 해당하는 보호 비율. protect는 숫자 하나거나 {접미사: 비율}이다."""
    if isinstance(protect, dict):
        return next((float(v) for suffix, v in protect.items() if name.endswith(suffix)), 0.0)
    return float(protect)


def fp8_linear_time(sets, protect=0.0, protect_part="both"):
    """FP8로 내린 선형층들의 행렬곱 시간(BF16 행렬곱의 GFLOP 단위). FP8은 절반이 들고, 보호 특징은
    수축 축의 칸을 하나("x", "w") 또는 둘("both") 더 쓴다."""
    slots = 2 if protect_part == "both" else 1
    return sum(0.5 * LAYER_GFLOP[suffix] * (1 + slots * protect_frac(protect, suffix))
               for name in sets if name in LINEAR_SETS for suffix in LINEAR_SETS[name])


def fp8_round(y, fmt):
    """fp32 텐서를 FP8로 표현할 수 있는 가장 가까운 값으로(짝수 반올림). 범위를 넘으면 최대값으로 자른다."""
    mant, emin, vmax = FMT[fmt]
    e = (torch.frexp(y)[1] - 1).clamp_(min=emin)          # |y| = m * 2^e, 1 <= m < 2. 정규 범위 아래는 간격 고정
    step = torch.ldexp(torch.ones_like(y), e - mant)
    return (torch.round(y / step) * step).clamp_(-vmax, vmax)


def fake_fp8(v, fmt, dims=None):
    """v에 2의 거듭제곱 scale을 곱해 FP8 범위에 맞추고, FP8 격자로 반올림한 뒤 scale을 되돌린다.

    dims: 최대값을 구하는 축(그 축들이 scale 하나를 같이 쓴다). None이면 텐서 전체가 scale 하나.
    """
    y = v.float()
    amax = y.abs().amax() if dims is None else y.abs().amax(dim=dims, keepdim=True)
    s = torch.exp2(torch.floor(torch.log2(FMT[fmt][2] / amax.clamp_min(1e-30))))
    return (fp8_round(y * s, fmt) / s).to(v.dtype)


def fake_fp8_chunked(v, fmt, dims, chunk=2):
    """큰 텐서([B, H, L, N])를 head 축으로 나눠 처리한다(임시 메모리를 줄인다). dims는 마지막 축 기준만 받는다."""
    out = torch.empty_like(v)
    for h in range(0, v.shape[1], chunk):
        out[:, h:h + chunk] = fake_fp8(v[:, h:h + chunk], fmt, dims)
    return out


class FP8Sim:
    """모델의 고른 행렬곱 입력을 FP8 격자로 반올림하게 건다. restore()로 되돌린다."""

    def __init__(self, model):
        self.model = model
        self.backup = {}
        self.hooks = []
        self.patched = []          # forward를 바꿔 끼운 선형층들
        self.wrapped = []          # normalize를 감싼 블록 절반들
        self.prev_mean = {}        # center="prev": 층별로 기억해 둔 토큰 평균
        self.calls = {}            # center="prev": 층별 호출 횟수(center_every로 갱신 주기를 센다)
        self.importance = {}       # collect=True: 층별 특징 중요도의 누적
        self.cfg = {}
        self._attn = None          # 지금 forward 중인 블록 어텐션: "s"(셀프), "c"(크로스), 아니면 None
        self._orig_sdpa = F.scaled_dot_product_attention

    def apply(self, sets, w=None, a=None, w_dims=None, a_dims=None, p_dims=(-1,), center=False, protect=0.0,
              center_on="all", mean_w="exact", protect_file=None, collect=False, protect_part="both",
              w_file=None, center_every=1):
        """sets의 행렬곱에 FP8 모의를 건다. w, a: 가중치와 활성값의 FP8 형식(None이면 그대로 둔다).

        center, protect는 선형층의 품질 회복 기법이다(둘 다 끄면 단순히 입력을 반올림한다).
          center   입력에서 토큰과 무관한 성분 m(특징별 벡터)을 빼고 나머지만 FP8로 반올림한다. m의 몫은 따로
                   계산해 더한다. 칩에서는 벡터 하나의 행렬곱이라 출력의 partition별 bias로 들어간다.
                     "mean"   m = 입력의 토큰 평균(실행 중에 구해야 한다)
                     "shift"  m = 그 절반의 변조 shift(타임스텝마다 미리 아는 값). LayerNorm 바로 뒤의
                              선형층(LN_FED)에만 있다. 우리 구현(cosmos_predict2)에서만 된다.
                     "shift+mean"  LN_FED는 shift, 나머지는 토큰 평균
                     "prev"   m = 같은 층의 직전 호출(직전 샘플링 스텝)에서 잰 토큰 평균. 첫 호출은 m = 0.
                              칩에서 실제로 쓸 수 있는 형태다: 커널이 토큰 합을 부산물로 내고, 다음 스텝이 쓴다.
          center_every  center="prev"에서 기억해 둔 평균을 몇 호출마다 갱신할지. K면 평균이 1~K 스텝 낡는다.
                   평균의 몫(원래 가중치 x 평균)을 K 스텝에 한 번만 계산해도 되는지 보는 용도다.
          center_on  "all" | "ln"(LN_FED만) | "rest"(나머지만)
          mean_w   m의 몫을 계산하는 가중치. "exact"는 원래 가중치, "fp8"은 반올림된 가중치.
          protect  중요도(출력 잡음 기여 = 토큰 평균 x_k² x 가중치 열의 제곱합) 상위 특징 비율. 이 특징들은
                   가중치와 활성값을 모두 원래 정밀도로 계산한다. 칩에서는 수축 축에 칸을 더 써서 그 특징의
                   나머지(x - fp8(x), W - fp8(W))를 한 번 더 싣는 것에 해당한다(특징 하나당 칸 둘 추가).
                   {층 접미사: 비율}로 주면 층마다 다르게 건다(없는 층은 0).
          protect_part  "both"(기본) | "x"(활성값의 나머지만, 칸 하나) | "w"(가중치의 나머지만, 칸 하나)
          protect_file  주면 보호할 특징을 실행 중에 고르지 않고 이 파일의 중요도(collect로 만든 것)로 미리
                   정한다. LN_FED 층들은 입력이 모두 잔차 스트림이라 순위 하나를 같이 쓴다(잔차 특징의 순서를
                   모델 전체에서 한 번 바꿔 두면 보호 특징이 늘 앞쪽 타일에 온다). 나머지 층은 층마다 따로다.
          collect  True면 층별 중요도를 self.importance에 쌓는다(save_importance로 저장).
          w_file   주면 가중치를 가까운 값으로 반올림하지 않고 이 파일의 값(이미 FP8 격자 위에 있는 가중치,
                   scripts/remote/35_fp8_gptq.py가 만든 것)을 쓴다. 파일에 없는 층은 가까운 값으로 반올림한다.
        """
        self.restore()
        self.cfg = {"sets": set(sets), "a": a, "p_dims": p_dims}
        suffixes = tuple(s for name in sets if name in LINEAR_SETS for s in LINEAR_SETS[name])
        mods = dict(self.model.named_modules())
        if center in ("shift", "shift+mean"):
            self._record_shift(mods)
        self.prev_mean = {}
        self.calls = {}
        self.center_every = max(1, int(center_every))
        static_idx = self._static_protect(protect_file, protect, mods, suffixes) if protect_file else {}
        if collect:
            self.importance = {}
        pre = {}
        if w_file:
            from safetensors.torch import load_file
            pre = load_file(os.path.expanduser(w_file))
        for name, mod in mods.items():
            if not (name.startswith("blocks.") and suffixes and name.endswith(suffixes)):
                continue
            w_orig = mod.weight.data
            if w is not None:
                self.backup[name] = w_orig
                if name + ".weight" in pre:
                    mod.weight.data = pre[name + ".weight"].to(w_orig.device, w_orig.dtype)
                else:
                    mod.weight.data = fake_fp8(w_orig, w, w_dims)
            ln_fed = name.endswith(LN_FED)
            how = None
            if center and (center_on == "all" or (center_on == "ln") == ln_fed):
                how = "mean" if center == "mean" or not ln_fed else "shift"
                if how == "mean" and center == "shift":
                    how = None                            # shift가 없는 층은 그대로 둔다
            if center == "prev" and how is not None:
                how = "prev"
            frac = protect_frac(protect, name)
            if how is not None or frac > 0 or collect:
                self.patched.append(mod)
                half = mods[name.rsplit(".", 1)[0]]
                mod.forward = self._recovering_forward(name, mod, w_orig, a, a_dims, how, half, mean_w, frac,
                                                       static_idx.get(name), collect, protect_part)
            elif a is not None:
                self.hooks.append(mod.register_forward_pre_hook(
                    lambda m, inp, fmt=a, dims=a_dims: (fake_fp8(inp[0], fmt, dims),)))
        if a is not None and self.cfg["sets"] & {"sqk", "spv", "cqk", "cpv"}:
            # SDPA는 전역 함수라서, 블록의 어텐션 모듈이 도는 동안에만 가로챈다
            # (텍스트 어댑터나 VAE의 어텐션은 건드리지 않는다).
            for name, mod in self.model.named_modules():
                if name.startswith("blocks.") and name.endswith((".self_attn", ".cross_attn")):
                    kind = "s" if name.endswith(".self_attn") else "c"
                    self.hooks.append(mod.register_forward_pre_hook(lambda m, inp, k=kind: self._enter(k)))
                    self.hooks.append(mod.register_forward_hook(lambda m, inp, out: self._enter(None)))
            F.scaled_dot_product_attention = self._sdpa

    def _enter(self, kind):
        self._attn = kind

    def _record_shift(self, mods):
        """블록 절반의 normalize를 감싸 그 절반의 shift([B, F, D])를 적어 둔다."""
        for name, half in mods.items():
            if name.startswith("blocks.") and name.endswith((".self_attn", ".cross_attn", ".mlp")):
                def normalize(x, shift, scale, compute_dtype, _half=half, _orig=half.normalize):
                    _half._fp8_shift = shift
                    return _orig(x, shift, scale, compute_dtype)
                half.normalize = normalize
                self.wrapped.append(half)

    @staticmethod
    def _static_protect(path, protect, mods, suffixes):
        """중요도 파일로 층별 보호 특징 색인을 정한다. LN_FED 층은 순위 하나를 같이 쓴다."""
        imp = torch.load(path, weights_only=True)
        names = [n for n in mods if n.startswith("blocks.") and suffixes and n.endswith(suffixes) and n in imp]
        shared = None
        for n in names:
            if n.endswith(LN_FED):
                v = imp[n].double()
                shared = v / v.sum() if shared is None else shared + v / v.sum()
        out = {}
        for n in names:
            frac = protect_frac(protect, n)
            if frac <= 0:
                continue
            v = shared if n.endswith(LN_FED) else imp[n].double()
            k = max(1, int(round(v.numel() * frac)))
            out[n] = v.topk(k).indices.to(mods[n].weight.device)
        return out

    def save_importance(self, path):
        torch.save({k: v.float().cpu() for k, v in self.importance.items()}, path)

    def _recovering_forward(self, name, mod, w_orig, a_fmt, a_dims, how, half, mean_w, protect, static_idx, collect,
                            part="both"):
        def forward(x):
            w_q = mod.weight                              # FP8로 반올림된 가중치(w가 None이면 원래 값)
            xc, base = x, None
            if how is not None:
                if how == "mean":
                    m = x.float().mean(dim=-2, keepdim=True).to(x.dtype)   # 특징별 토큰 평균 [.., 1, D]
                elif how == "prev":
                    m = self.prev_mean.get(name)
                    if m is None or m.shape[0] != x.shape[0]:
                        m = torch.zeros_like(x[..., :1, :])
                        self.calls[name] = 0
                    n = self.calls.get(name, 0)
                    self.calls[name] = n + 1
                    if n % self.center_every == 0:
                        self.prev_mean[name] = x.float().mean(dim=-2, keepdim=True).to(x.dtype)
                else:
                    m = half._fp8_shift.to(x.dtype)                        # [B, 1, D] (이미지는 프레임이 하나)
                xc = x - m
                base = F.linear(m, w_orig if mean_w == "exact" else w_q)
            xq = fake_fp8(xc, a_fmt, a_dims) if a_fmt is not None else xc
            out = F.linear(xq, w_q)
            if protect > 0 or collect:
                lead = tuple(range(xc.dim() - 1))
                importance = xc.float().pow(2).mean(dim=lead) * w_orig.float().pow(2).sum(dim=0)
                if collect:
                    self.importance[name] = self.importance.get(name, 0) + importance.double()
            if protect > 0:
                if static_idx is not None:
                    idx = static_idx
                else:
                    idx = importance.topk(max(1, int(round(w_orig.shape[1] * protect)))).indices
                if part == "x":       # 활성값의 나머지만: fp8(W)·(x - fp8(x))
                    out = out + F.linear(xc[..., idx] - xq[..., idx], w_q[:, idx])
                elif part == "w":     # 가중치의 나머지만: (W - fp8(W))·fp8(x)
                    out = out + F.linear(xq[..., idx], w_orig[:, idx] - w_q[:, idx])
                else:
                    out = out + F.linear(xc[..., idx], w_orig[:, idx]) - F.linear(xq[..., idx], w_q[:, idx])
            return out if base is None else out + base
        return forward

    def restore(self):
        mods = dict(self.model.named_modules())
        for name, weight in self.backup.items():
            mods[name].weight.data = weight
        self.backup = {}
        for h in self.hooks:
            h.remove()
        self.hooks = []
        for mod in self.patched:
            del mod.forward                               # 인스턴스에 덮어쓴 forward를 지우면 클래스의 것이 다시 보인다
        self.patched = []
        for half in self.wrapped:
            del half.normalize
        self.wrapped = []
        self._attn = None
        F.scaled_dot_product_attention = self._orig_sdpa

    def _sdpa(self, q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
        sets, fmt = self.cfg["sets"], self.cfg["a"]
        do_qk = self._attn is not None and (self._attn + "qk") in sets
        do_pv = self._attn is not None and (self._attn + "pv") in sets
        if not (do_qk or do_pv) or attn_mask is not None or is_causal:
            return self._orig_sdpa(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw)
        qf, kf, vf = q.float(), k.float(), v.float()
        if do_qk:
            qf, kf = fake_fp8(qf, fmt), fake_fp8(kf, fmt)
        out = torch.empty(q.shape[:-1] + (v.shape[-1],), dtype=torch.float32, device=q.device)
        for h in range(0, q.shape[1], 2):
            s = torch.matmul(qf[:, h:h + 2], kf[:, h:h + 2].transpose(-1, -2)) * (1.0 / math.sqrt(q.shape[-1]))
            p = torch.softmax(s, dim=-1)
            vh = vf[:, h:h + 2]
            if do_pv:
                # P는 query마다(행마다) scale을 따로 잡는다. 칩에서는 exp 값에 행별 상수를 곱하는 것에 해당한다.
                p = fake_fp8(p, fmt, self.cfg["p_dims"])
                vh = fake_fp8(vh, fmt)
            out[:, h:h + 2] = torch.matmul(p, vh)
        return out.to(q.dtype)
