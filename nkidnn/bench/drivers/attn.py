"""attn 드라이버: `attention2_fm`(kernel=a2, nkidnn/kernels/attention2.py)과 `attention_fm`(kernel=fm, attention.py).

o = softmax(scale q k^T) v, head G개(배치를 head 축에 접은 수).
기술자: `attn:G=,dh=128,Tq=,Tk=,path=fast|general,kernel=a2|fm,gain=1.5,B=1,kv=,mtail=0`
- path=fast: 컴파일 시점 상수 score_max = C = scale*dh*gain^2*(1+2^-8)^2(정규화한 q, k의 점수 상한). 모든 query의
  최대 점수가 C'-60 이상이라는 조건은 key가 많으면 지켜진다(최대 점수가 양수).
- path=general: score_max=None(query별 정확한 최대값).
- 키 마스크(MOSS 버킷, K2-T2가 커널에 넣는다): mtail > 0이면 커널에 key_mask [B, Tk] fp32(유효 1, 채움 0)와 정적
  mask_tail=mtail을 넘긴다. B는 샘플 수(G를 B로 나눠 같은 샘플의 head끼리 마스크를 같이 쓴다). kv는 유효 키 수(앞쪽
  kv개가 유효, 뒤쪽 Tk-kv개는 채움. Tk-mtail <= kv <= Tk). 기준·모사는 유효 키만으로 계산한 정확한 길이 결과이고,
  판정은 유효 query 행만 본다(Tq = Tk이면 앞쪽 Tq-(Tk-kv)개. 결합 어텐션에서 채운 토큰은 뒤쪽이다). 출력 전체의
  유한성은 따로 본다. 채운 키의 q, k, v는 유한한 정규 분포 값이다(모델에서도 shift에서 나온 유한한 값).
입력: q [G, Tq, dh], k [G, Tk, dh]는 행마다 RMS가 gain이 되게 정규화(모델의 head별 RMSNorm 뒤와 같은 꼴), v ~ N(0, 1).
    bf16 값. 커널 배치: q_T [G*dh, Tq], k_T [G*dh, Tk], v 토큰 우선 [Tk, G*dh].
기준(fp64): softmax(scale q k^T) v(유효 키만).
모사(SDPA bf16, refs.sdpa_emul): 점수 fp32, key 512 블록 누적 최대로 exp fp32, P를 bf16로 반올림해 V와 곱함, fp32 행
    합으로 나눔, 출력 r16(유효 키만).
틀린 변형: scale(softmax_scale x 인자, 기본 1.1), nomask(mtail > 0에서 마스크를 전부 1로 넘긴다. K2-T1의 "마스크 무시").
"""

import math
import sys

import numpy as np

from nkidnn.bench.drivers._common import Call, Wrong, kw_opts, positive, standard_run, unit_rows
from nkidnn.bench.judge import Item, outputs_items
from nkidnn.bench.problem import Key
from nkidnn.bench.refs import bf, r16, sdpa, sdpa_emul

KEYS = (
    Key("G", int, doc="head 수(배치 포함)"), Key("dh", int, 128), Key("Tq", int), Key("Tk", int, "=Tq"),
    Key("path", str, "fast", ("fast", "general")),
    Key("kernel", str, "a2", ("a2", "fm")),
    Key("gain", float, 1.5, doc="q, k 행 RMS"),
    Key("B", int, 1, doc="샘플 수(키 마스크용)"),
    Key("kv", int, "=Tk", doc="유효 키 수"),
    Key("mtail", int, 0, doc="마스크가 걸릴 수 있는 꼬리 키 수(0이면 마스크 없음)"),
)
A2_ONLY = ("seg_tiles", "kblock", "chunk_q", "egroup", "gp_cols", "n_kv")
FM_ONLY = ("seg_steps", "kgroup")
OPTS = (Key("q_block", int, None), Key("seg_tiles", int, None), Key("kblock", int, None), Key("chunk_q", int, None),
        Key("egroup", int, None), Key("gp_cols", int, None), Key("n_kv", int, None), Key("seg_steps", int, None),
        Key("kgroup", int, None))
WRONGS = {"scale": Wrong(1.1, float, "softmax_scale x 인자"),
          "nomask": Wrong(0, int, "키 마스크를 전부 1로 넘긴다(채운 키를 빼지 않음)")}


def validate(p):
    positive(p, "G", "dh", "Tq", "Tk", "B")
    bad = [k for k in p.opts() if k in (FM_ONLY if p.kernel == "a2" else A2_ONLY)]
    if bad:
        raise ValueError(f"attn: options {bad} do not apply to kernel={p.kernel}")
    if p.G % p.B:
        raise ValueError("attn: G must be a multiple of B")
    if not (0 <= p.mtail <= p.Tk and p.Tk - p.mtail <= p.kv <= p.Tk and p.kv >= 1):
        raise ValueError("attn: need 0 <= mtail <= Tk and Tk - mtail <= kv <= Tk")
    if p.kv < p.Tk and p.mtail == 0:
        raise ValueError("attn: kv < Tk needs a mask (mtail > 0)")


def scale_of(p):
    return 1.0 / math.sqrt(p.dh)


def score_max(p):
    if p.path == "general":
        return None
    return scale_of(p) * p.dh * p.gain ** 2 * (1 + 2.0 ** -8) ** 2


def make_inputs(p, rng):
    q = r16(unit_rows(rng, (p.G, p.Tq, p.dh), p.gain))
    k = r16(unit_rows(rng, (p.G, p.Tk, p.dh), p.gain))
    v = r16(rng.standard_normal((p.G, p.Tk, p.dh)))
    return {"q": q, "k": k, "v": v}


def _out(o):
    G, T, dh = o.shape
    return np.ascontiguousarray(o.transpose(0, 2, 1).reshape(G * dh, T))


def _valid_queries(p):
    """판정할 query 수: 결합 어텐션(Tq = Tk)은 채운 꼬리 토큰을 query로서도 뺀다."""
    return p.Tq - (p.Tk - p.kv) if p.Tq == p.Tk else p.Tq


def ref_fp64(p, x):
    kv = p.kv
    return {"o": _out(sdpa(x["q"], x["k"][:, :kv], x["v"][:, :kv], scale_of(p)))}


def ref_bf16_emul(p, x):
    kv = p.kv
    return {"o": _out(sdpa_emul(x["q"], x["k"][:, :kv], x["v"][:, :kv], scale_of(p)))}


def torch_bf16(p, x):
    """F.scaled_dot_product_attention(bf16 q, k, v) [1, G, T, dh](인스턴스 CPU, 유효 키만)."""
    from nkidnn.bench import torchref as tr
    F = tr.torch().nn.functional
    kv = p.kv
    q, k, v = (tr.t16(a)[None] for a in (x["q"], x["k"][:, :kv], x["v"][:, :kv]))
    o = F.scaled_dot_product_attention(q, k, v)
    return {"o": _out(tr.np64(o[0]))}


def gflop(p):
    return 4.0 * p.G * p.Tq * p.Tk * p.dh / 1e9


def key_mask(p, all_valid=False):
    m = np.ones((p.B, p.Tk), dtype=np.float32)
    if not all_valid:
        m[:, p.kv:] = 0.0
    return m


def kernel_call(p, x):
    if p.kernel == "a2":
        from nkidnn.kernels.attention2 import attention2_fm as kern
    else:
        from nkidnn.kernels.attention import attention_fm as kern
    G, dh = p.G, p.dh
    args = {"q_T": bf(_out(x["q"])), "k_T": bf(_out(x["k"])),
            "v": bf(np.ascontiguousarray(x["v"].transpose(1, 0, 2).reshape(p.Tk, G * dh))), "heads": G}
    kw = {"score_max": score_max(p)}
    if p.mtail > 0:
        kw.update(key_mask=key_mask(p), mask_tail=p.mtail)      # K2-T2의 인자. 그 전에는 todo
    kw.update(kw_opts(p))
    return Call(kern, args, kw)


def wrongs(p):
    def scale(call, x, f):
        call.kw["softmax_scale"] = scale_of(p) * f
        return call

    def nomask(call, x, _):
        call.kw["key_mask"] = key_mask(p, all_valid=True)
        return call
    w = {"scale": scale}
    if p.mtail > 0 and p.kv < p.Tk:
        w["nomask"] = nomask
    return w


def run(p, x, mode, art_dir=None):
    return standard_run(sys.modules[__name__], p, x, mode, art_dir)


def items(p, x, outs, ref, emu):
    valid = None if _valid_queries(p) == p.Tq else np.arange(_valid_queries(p))
    return outputs_items(["o"], outs, lambda n, o: Item(n, o, ref[n], emu[n], axis=1, valid=valid,
                                                        expect_dtype="bfloat16"))
