"""보정 데이터로 가중치의 FP8 반올림 방향을 고른다(GPTQ).

가중치를 가까운 FP8 값으로 반올림하면(RTN) 오차 E = W - Wq의 원소 하나하나는 작아도, 입력에 큰 방향
(토큰 평균, 크기가 큰 소수 특징)이 있으면 E·x가 그 방향으로 모여 출력에 체계적인 오차가 남는다.
GPTQ(Frantar 외, 2022)는 입력의 2차 통계 H = XᵀX로 열(입력 특징)을 하나씩 반올림하고, 그 오차가 출력에
주는 영향을 아직 반올림하지 않은 열에 나눠 실어 tr(E H Eᵀ) = Σ_x ||E x||²를 줄인다. 결과도 FP8 격자의
값이라 커널과 실행 시간은 그대로다. 모델마다 보정 데이터로 한 번 돌린다.

H는 평균을 빼지 않은 XᵀX다. 토큰 평균 m의 몫 T·m mᵀ가 그대로 들어 있어서, 고른 반올림은 E·m도 함께
줄인다. 커널이 평균을 빼고 반올림하더라도 가중치 오차는 평균을 포함한 전체 입력에 걸리기 때문이다.
"""

import torch

from nkidnn.quant.fp8 import FMT, fp8_round

# 입력이 같은 층들은 H 하나를 같이 쓴다(셀프 어텐션의 q, k, v는 모두 LN 뒤의 같은 텐서를 받는다).
_SHARED = {"self_attn.k_proj": "self_attn.q_proj", "self_attn.v_proj": "self_attn.q_proj"}


def gram_key(name):
    """층 이름 -> 그 층의 H가 저장된 이름."""
    for suffix, canon in _SHARED.items():
        if name.endswith(suffix):
            return name[:-len(suffix)] + canon
    return name


class GramCollector:
    """고른 선형층의 입력 X로 XᵀX를 쌓는다. enabled가 True인 호출만 센다(호출자가 스텝을 골라 켠다).

    행렬곱은 장치에서 fp32로 하고, 누적은 store(기본 CPU)에서 fp64로 한다. 8192² 행렬이 블록마다 하나씩
    있어서(Anima는 fp64로 약 20 GB) GPU에 두지 않는다.
    """

    def __init__(self, model, suffixes, store="cpu"):
        self.gram, self.rows, self.hooks = {}, {}, []
        self.enabled = False
        self.store = store
        for name, mod in model.named_modules():
            if name.startswith("blocks.") and name.endswith(tuple(suffixes)) and gram_key(name) == name:
                self.hooks.append(mod.register_forward_pre_hook(lambda m, inp, n=name: self._add(n, inp[0])))

    def _add(self, name, x):
        if not self.enabled:
            return
        x = x.reshape(-1, x.shape[-1]).float()
        g = (x.T @ x).to(self.store).double()
        if name in self.gram:
            self.gram[name] += g
        else:
            self.gram[name] = g
        self.rows[name] = self.rows.get(name, 0) + x.shape[0]

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def save(self, path, source=""):
        """path에 저장한다. 파일이 이미 있으면 거기에 더한다(프롬프트 여러 개를 차례로 돌릴 때)."""
        import os
        sources = [source] if source else []
        if os.path.exists(path):
            old = torch.load(path, weights_only=True)
            for k, g in old["gram"].items():
                self.gram[k] = self.gram[k] + g if k in self.gram else g
                self.rows[k] = self.rows.get(k, 0) + old["rows"][k]
            sources = old.get("sources", []) + sources
        torch.save({"gram": self.gram, "rows": self.rows, "sources": sources}, path)


def fp8_grid(w, fmt="e4m3"):
    """텐서 하나의 FP8 격자: (반올림 함수, 2의 거듭제곱 배율 s). 반올림 함수는 fp8(v·s)/s다.

    s는 max|w|·s가 FP8 최대값을 넘지 않는 가장 큰 2의 거듭제곱이다(nkidnn/kernels/ffn_fp8.py의
    fp8_quantize와 같은 규칙). 범위를 넘는 값은 최대값으로 자른다.
    """
    vmax = FMT[fmt][2]
    amax = float(w.abs().max())
    s = 1.0 if amax <= 0 else 2.0 ** torch.floor(torch.log2(torch.tensor(vmax / amax, dtype=torch.float64))).item()

    def quant(v):
        return fp8_round(v * s, fmt) / s
    return quant, s


def output_error(W, Q, H):
    """tr((W - Q) H (W - Q)ᵀ): 보정 입력 전체에 대한 출력 오차 제곱합. W, Q [out, in], H [in, in]."""
    E = (W - Q).double()
    return float(((E @ H) * E).sum())


def gptq(W, H, quant, blocksize=128, percdamp=0.01, act_order=True):
    """W [out, in]을 H [in, in](입력의 XᵀX)에 맞춰 열 단위로 반올림한다 -> Q [out, in] (fp64, 격자 위의 값).

    quant: 열 벡터를 격자로 반올림하는 함수(fp8_grid). percdamp: H 대각 평균에 대한 안정화 항의 비율.
    act_order: H 대각이 큰(출력에 많이 기여하는) 열부터 반올림한다. 오차를 넘겨받을 열이 가장 많이 남아
    있을 때 중요한 열을 처리하게 된다.
    """
    W = W.double().clone()
    H = H.double().clone()
    n = W.shape[1]
    diag = torch.diagonal(H)
    dead = diag <= 0
    if dead.any():
        # 보정 데이터에서 늘 0이던 입력: 출력에 영향이 없으니 그대로 반올림한다.
        H[dead, dead] = 1.0
    perm = torch.argsort(torch.diagonal(H), descending=True) if act_order else None
    if perm is not None:
        W = W[:, perm]
        H = H[perm][:, perm]
    H.diagonal().add_(percdamp * torch.diagonal(H).mean())
    # GPTQ의 U: H⁻¹의 상삼각 Cholesky 인자. 열 i의 오차는 U[i, i:]를 따라 뒤쪽 열로 넘어간다.
    U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    for i1 in range(0, n, blocksize):
        i2 = min(i1 + blocksize, n)
        Wb = W[:, i1:i2].clone()
        Eb = torch.zeros_like(Wb)
        Ub = U[i1:i2, i1:i2]
        for i in range(i2 - i1):
            w = Wb[:, i]
            q = quant(w)
            Q[:, i1 + i] = q
            err = (w - q) / Ub[i, i]
            Wb[:, i:] -= err.unsqueeze(1) * Ub[i, i:].unsqueeze(0)
            Eb[:, i] = err
        W[:, i2:] -= Eb @ U[i1:i2, i2:]
    if perm is not None:
        Q = Q[:, torch.argsort(perm)]
    return Q
