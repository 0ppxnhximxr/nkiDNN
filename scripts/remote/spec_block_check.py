"""L-T2 검증: 생성기 block_gen_fm(블록 명세)을 지금의 블록 커널과 바이트 단위로 대조한다.

변형(--variant). 모두 같은 seed의 같은 입력을 쓴다:
  ref       dit_block_fused_fm(attn="a2")(nkidnn/kernels/block.py). 회귀 기준. 장벽이 모든 단계 경계에 있다
  gen       block_gen_fm(spec, simple_plan(barriers="split")): 나누는 축이 바뀌는 경계에만 장벽
  gen_all   block_gen_fm(spec, simple_plan(barriers="all")): block.py와 같은 자리에 장벽
  seq       같은 절반 커널을 하나씩 따로 부른다(커널 사이에서 실행이 끝나므로 장벽이 필요 없다)
  --cross unfused면 크로스 절반을 attn_front_fm(q만) -> attention2_fm -> attn_back_fm으로 한다(ref 없음)

명령:
  sim-gate [--shape small]: 시뮬레이터 게이트(LNC는 환경 변수). 배치 1·2 x 잔차 bf16·fp32 x 크로스 융합·비융합에서
           gen·gen_all·seq(·LNC 2면 ref)를 바이트 대조하고, 맞지 않는 명세·계획이 추적 단계에서 멈추는지 본다
  run      --mode sim|chip|eager --variant ... --shape small|anima|anima_odd --B 1|2 --res bf16|fp32 --out <npz> [--art <폴더>]
           출력 바이트를 npz로 저장하고 sha256을 찍는다. chip은 nki.execute(NKI_ARTIFACTS_DIR=<폴더>, kernel.neff가 남는다)
  compare  <a.npz> <b.npz> [--expect-differ]: 바이트가 같으면(또는 --expect-differ면 다르면) 종료 코드 0
  time     --neff-root <폴더> [--configs 1:bf16,...] [--variants ref,gen]: <폴더>/<변형>_b<B>_<res>/kernel.neff를 같은
           입력으로 번갈아 잰다(nrtpy device). 성능 확정은 corerun.sh --perf 한 번 안에서
  barrier-check --shape --B --res --cross [--variants gen,gen_all,ref,plan,bar0,bar1,bar01]: 컴파일 시점 코어 장벽
           검사기(nkidnn/spec/barrier.py의 barrier_check, 컴파일만 하고 코어를 쓰지 않는다. neuronx-cc가 있는 인스턴스). gen·gen_all·
           ref와 계획기 일정의 구간(plan)은 통과해야 하고, 장벽을 뺀 변이(bar<경계>)는 축이 바뀌는 경계를 뺐으면
           NCC_IXLB034로 걸려야 한다. 변이는 block_gen.py의 장벽 내기 줄만 바꾼 소스 사본으로 하위 프로세스에서 돈다.
           plan:<칸>은 사다리의 그 칸(예: plan:default --expect-fail default는 알려진 SBUF 할당 실패를 다시 확인한다)
  compile  --rungs relaxed,split --neff-root <폴더>: (코어 없음) 칸마다 생성기 구간을 컴파일만 해 NEFF를 남긴다
  rung-time --rungs relaxed,split --neff-root <폴더>: 칸마다 구간 NEFF 시간의 합을 번갈아 잰다(nrtpy device, --perf)
  glu-chip [--configs B:res:bias,...]: 셀프 + ffn_glu_fm 블록의 gen·gen_all·seq·stages를 칩에서 바이트 대조
  hg-check --what gen|stages|compare [--groups G] [--reverse] --out-dir <폴더>: (칩, eager) MOSS 꼴 블록(마스크, N 4224)의
           default 칸(block_gen_fm)과 stages 칸 + head 묶음 G(stage_calls.head_group_call)를 하나씩 돌려 남기고,
           compare가 gen과 바이트 대조한다(--reverse는 묶음 출력을 거꾸로 잇는 틀린 변형: 달라야 한다)
sim-gate의 stages 변형은 사다리 마지막 칸(block_gen.run_stages: 단계 커널을 하나씩)이다. sim-gate는 head 묶음(head 12개
작은 꼴, G 2·3)이 묶음 1과 바이트 동일한지와 거꾸로 잇는 변형이 걸리는지도 본다(nkidnn/spec/head_groups.py가 있는 트리).
sim-gate와 barrier-check --block glu는 셀프 어텐션 + gate형 FFN(ffn_glu_fm) 블록도 본다(토큰 512 = 은닉 나누기,
1024 = 토큰 나누기, bias, 변조 없음).

시뮬레이터는 코어 사이의 경쟁을 흉내 내지 않는다(장벽을 뺀 변형도 시뮬레이터에서는 같은 바이트가 나왔다). 칩 출력도
경쟁을 늘 드러내지는 않는다(앞 호출이 HBM에 남긴 값이 가린다: 장벽 하나를 뺀 변이가 L=4096에서는 같은 바이트였고
L=4160에서만 달랐다). 그래서 장벽 변이의 판정 기준은 출력이 아니라 barrier-check의 검사기 결과다.
--mode eager는 neuron 텐서로 직접 부른다(실행기 경로).

--halves(예: sa / ca,ff / sa,ca)는 gen을 절반 부분집합으로 만든다(컴파일 실패의 원인 찾기용). --attn fm은 ref의 셀프
어텐션을 attention_fm으로 한다.

WSL 시뮬레이터(LNC 1, 2):
  wsl.exe -d Ubuntu -- bash -lc "cd /mnt/d/Claude_Project/nkiDNN-wt/link && OMP_NUM_THREADS=1 NEURON_LOGICAL_NC_CONFIG=2 \\
    NKIDNN_SRC=. bash scripts/sim.sh scripts/remote/spec_block_check.py sim-gate"
인스턴스(논리 코어 2, 잠금 래퍼):
  NKIDNN_SRC=~/nkidnn/link/src bash ~/nkidnn/remote/corerun.sh 2 bash ~/nkidnn/remote/run.sh \\
    ~/nkidnn/link/remote/spec_block_check.py run --mode chip --variant gen --shape anima --B 1 --res bf16 \\
    --out ~/nkidnn/out/link/l_t2/chip/gen_b1_bf16.npz --art ~/nkidnn/out/link/l_t2/neff/gen_b1_bf16
"""

import argparse
import dataclasses
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

SRC = os.path.abspath(os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/src")))
sys.path.insert(0, SRC)

import nki  # noqa: E402

from nkidnn.bench.drivers._common import kernel_residual, mods, residual, s1p, unit_rows, weight  # noqa: E402
from nkidnn.bench.refs import bf, bf_vals, r16  # noqa: E402
from nkidnn.kernels.attention import qk_norm_score_bound  # noqa: E402
from nkidnn.kernels.attn_proj import (attn_rope_table_fm, attn_tile_qk_weight, attn_tile_v_weight_tm,  # noqa: E402
                                      attn_tile_weight)
from nkidnn.kernels.cross_half import cross_score_bias, cross_tile_weight  # noqa: E402
from nkidnn.kernels.ffn import ffn_tile_weight  # noqa: E402
from nkidnn.models.specs.anima import anima_block  # noqa: E402
from nkidnn.spec import AttnHalf, BlockSpec, FfnHalf  # noqa: E402

SHAPES = {   # D, F(=heads*dh), dh, H(FFN 은닉), L(샘플당 토큰), N(크로스 context)
    "small": (256, 256, 128, 1024, 512, 512),
    "anima": (2048, 2048, 128, 8192, 4096, 512),
    # 토큰 수가 LNC 코어 사이에 고르게 나뉘지 않는 꼴(코어 0이 64토큰 더 맡는다): 장벽을 뺀 변형의 경쟁이 드러나게
    "anima_odd": (2048, 2048, 128, 8192, 4160, 512),
    # head 묶음 시험용 작은 꼴: head 12개(dh 64)라 LNC 2에서 묶음 2·3·6이 된다
    "heads12": (256, 768, 64, 512, 256, 512),
}
LN2 = math.log(2.0)
EPS = 1e-6


ROLES = ("sa", "ca", "ff")      # 기준 블록의 절반 역할: 셀프, 크로스, FFN


def make_spec(shape, res, cross="fused", roles=ROLES):
    """roles로 절반을 골라(순서대로) 부분 블록 명세를 만든다(원인 찾기용. 기본은 블록 전체)."""
    full = _full_spec(shape, res, cross)
    return full if tuple(roles) == ROLES else dataclasses.replace(
        full, halves=tuple(full.halves[ROLES.index(r)] for r in roles))


def _full_spec(shape, res, cross):
    D, F, dh, H, L, N = SHAPES[shape]
    if shape.startswith("anima") and cross == "fused":
        return anima_block(res)
    common = dict(heads=F // dh, kv_heads=F // dh, head_dim=dh, norm="layer", norm_eps=EPS, qk_norm="rms",
                  qk_norm_eps=EPS, qkv_bias=False, out_bias=False, key_mask=False, softmax_scale=None)
    return BlockSpec(dim=D, residual=res, halves=(
        AttnHalf(kind="self", rope="split_half", fused=False, **common),
        AttnHalf(kind="cross", rope="none", fused=(cross == "fused"), **common),
        FfnHalf(norm="layer", norm_eps=EPS, hidden=H, kind="plain", act="gelu", act_params=(), bias=False),
    ))


def self_score_max(qn, kn, dh, window=59.0, step=8 * LN2):
    """실행기(kernelized.block_score_max)와 같은 규칙: 상한을 8 ln2 간격으로 올리고 창을 넘으면 일반 경로(None)."""
    b = qk_norm_score_bound(qn, kn, dh, rope_split_half=True)
    c = math.ceil(b / step) * step
    return float(c) if c <= window else None


def make_inputs(shape, B, res, seed=0):
    """블록 하나의 입력(넘파이). 모든 변형이 같은 값을 받는다."""
    D, F, dh, H, L, N = SHAPES[shape]
    rng = np.random.default_rng(seed)
    x = kernel_residual(residual(rng, B, L, D, "big", res), res)
    t = {}
    for p in ("sa", "ca", "ff"):
        scale, shift, gate = mods(rng, B, D)
        t[p] = {"s1p": s1p(scale), "shift": shift, "gate": gate}
    wq, wk, wv = (weight(rng, F, D) for _ in range(3))
    wo = weight(rng, D, F)
    qn = bf_vals(1.0 + 0.2 * rng.standard_normal(dh))
    kn = bf_vals(1.0 + 0.2 * rng.standard_normal(dh))
    ang = rng.uniform(-math.pi, math.pi, size=(L, dh // 2))
    rope = attn_rope_table_fm(np.stack([np.cos(ang), np.sin(ang)]).astype(np.float32))
    t["sa"].update(wq=attn_tile_qk_weight(bf(wq), dh), wk=attn_tile_qk_weight(bf(wk), dh),
                   wv=attn_tile_v_weight_tm(bf(wv)), qn=qn, kn=kn, wo=attn_tile_weight(bf(wo)))
    c_self = self_score_max(qn, kn, dh)
    # 크로스: q 가중치, q 정규화, 출력 가중치. 프롬프트 K/V(정규화한 k, v)
    cq, co = weight(rng, F, D), weight(rng, D, F)
    cqn = bf_vals(1.0 + 0.2 * rng.standard_normal(dh))
    Hh = F // dh
    k = r16(unit_rows(rng, (B, Hh, N, dh), 1.0))
    v = r16(rng.standard_normal((B, Hh, N, dh)))
    c_cross = (1.0 / math.sqrt(dh)) * dh * float(np.abs(cqn).max()) * (1 + 2.0 ** -8) ** 2
    t["ca"].update(wq_fused=cross_tile_weight(bf(cq)), wq_paired=attn_tile_qk_weight(bf(cq), dh), qn=cqn,
                   wo=attn_tile_weight(bf(co)),
                   kT=bf(np.ascontiguousarray(k.transpose(0, 1, 3, 2).reshape(B * F, N))),
                   v=bf(np.ascontiguousarray(v.transpose(2, 0, 1, 3).reshape(N, B * F))),
                   cb=cross_score_bias(c_cross))
    w1, w2 = weight(rng, H, D), weight(rng, D, H)
    t["ff"].update(w1=ffn_tile_weight(bf(w1)), w2=ffn_tile_weight(bf(w2)))
    return {"x": x, "rope": rope, "t": t, "c_self": c_self, "c_cross": c_cross, "B": B}


# ---------------------------------------------------------------- 변형별 호출

def ref_args(inp, spec, attn="a2"):
    """dit_block_fused_fm의 인자: 실행기(KernelDiT._blocks, chain="block", fused)가 부르는 꼴 그대로."""
    sa, ca, ff = inp["t"]["sa"], inp["t"]["ca"], inp["t"]["ff"]
    hs = spec.halves[0]
    args = {"x_T": inp["x"], "sa_s1p": sa["s1p"], "sa_shift": sa["shift"], "sa_gate": sa["gate"],
            "sa_wq": sa["wq"], "sa_wk": sa["wk"], "sa_wv": sa["wv"], "sa_qn": sa["qn"], "sa_kn": sa["kn"],
            "rope_T": inp["rope"], "sa_wo": sa["wo"],
            "ca_s1p": ca["s1p"], "ca_shift": ca["shift"], "ca_gate": ca["gate"], "ca_wq": ca["wq_fused"],
            "ca_qn": ca["qn"], "ca_wo": ca["wo"], "k_T": ca["kT"], "v": ca["v"], "ca_bias": ca["cb"],
            "ff_s1p": ff["s1p"], "ff_shift": ff["shift"], "ff_gate": ff["gate"], "ff_w1": ff["w1"], "ff_w2": ff["w2"]}
    kw = {"heads": inp["B"] * hs.heads, "head_dim": hs.head_dim, "self_score_max": inp["c_self"], "eps": EPS,
          "attn": attn}
    return args, kw


def gen_args(inp, spec, roles=ROLES):
    sa, ca, ff = inp["t"]["sa"], inp["t"]["ca"], inp["t"]["ff"]
    a = {"x_T": inp["x"]}
    for j, r in enumerate(roles):
        if r == "sa":
            a["rope_T"] = inp["rope"]
            for n in ("s1p", "shift", "gate", "wq", "wk", "wv", "qn", "kn", "wo"):
                a[f"h{j}_{n}"] = sa[n]
        elif r == "ca":
            fused = spec.halves[j].fused
            for n in ("s1p", "shift", "gate", "qn", "wo", "kT", "v"):
                a[f"h{j}_{n}"] = ca[n]
            a[f"h{j}_wq"] = ca["wq_fused"] if fused else ca["wq_paired"]
            if fused:
                a[f"h{j}_cb"] = ca["cb"]
        else:
            for n in ("s1p", "shift", "gate", "w1", "w2"):
                a[f"h{j}_{n}"] = ff[n]
    return a


def plan_for(spec, inp, barriers, roles=ROLES):
    from nkidnn.kernels.block_gen import simple_plan
    c = {j: (inp["c_self"] if r == "sa" else inp["c_cross"]) for j, r in enumerate(roles) if r in ("sa", "ca")}
    return simple_plan(spec, score_max=c, barriers=barriers)


def _to_neuron(a):
    import ml_dtypes
    import torch
    if isinstance(a, np.ndarray):
        if a.dtype == ml_dtypes.bfloat16:
            t = torch.from_numpy(np.ascontiguousarray(a).view(np.int16)).view(torch.bfloat16)
        else:
            t = torch.from_numpy(np.ascontiguousarray(a))
        return t.to("neuron")
    return a


def _from_torch(y):
    import ml_dtypes
    import torch
    torch.neuron.synchronize()
    y = y.cpu()
    if y.dtype == torch.bfloat16:
        return y.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    return y.numpy()


def call(kernel, mode, args, kw):
    if mode == "sim":
        return nki.simulate(kernel)(**args, **kw)
    if mode == "eager":       # TorchNeuron eager(실행기가 블록 커널을 부르는 경로)
        import torch_neuronx  # noqa: F401
        return _from_torch(kernel(**{k: _to_neuron(v) for k, v in args.items()}, **kw))
    return nki.execute(kernel, **args, **kw)


def run_seq(inp, spec, mode):
    """절반 커널을 하나씩 따로 부른다(같은 인자)."""
    from nkidnn.kernels.attention2 import attention2_fm
    from nkidnn.kernels.attn_proj import attn_back_fm, attn_front_fm
    from nkidnn.kernels.cross_half import cross_half_fm
    from nkidnn.kernels.ffn import ffn_half_fm
    sa, ca, ff = inp["t"]["sa"], inp["t"]["ca"], inp["t"]["ff"]
    hs, hc, hf = spec.halves
    heads = inp["B"] * hs.heads
    x = inp["x"]
    q, k, v = call(attn_front_fm, mode, dict(x_T=x, scale1p=sa["s1p"], shift=sa["shift"], wq_t=sa["wq"], wk_t=sa["wk"],
                                             wv_t=sa["wv"], q_norm_w=sa["qn"], k_norm_w=sa["kn"], rope_T=inp["rope"]),
                   dict(head_dim=hs.head_dim, eps=hs.norm_eps, norm_eps=hs.qk_norm_eps, x_norm=hs.norm))
    o = call(attention2_fm, mode, dict(q_T=q, k_T=k, v=v), dict(heads=heads, score_max=inp["c_self"]))
    x = call(attn_back_fm, mode, dict(x_T=x, o_T=o, gate=sa["gate"], wo_t=sa["wo"]), {})
    if hc.fused:
        x = call(cross_half_fm, mode, dict(x_T=x, scale1p=ca["s1p"], shift=ca["shift"], gate=ca["gate"],
                                           wq_t=ca["wq_fused"], q_norm_w=ca["qn"], wo_t=ca["wo"], k_T=ca["kT"],
                                           v=ca["v"], score_bias=ca["cb"]),
                 dict(head_dim=hc.head_dim, eps=hc.norm_eps, norm_eps=hc.qk_norm_eps, x_norm=hc.norm))
    else:
        q2 = call(attn_front_fm, mode, dict(x_T=x, scale1p=ca["s1p"], shift=ca["shift"], wq_t=ca["wq_paired"],
                                            q_norm_w=ca["qn"]),
                  dict(head_dim=hc.head_dim, eps=hc.norm_eps, norm_eps=hc.qk_norm_eps, x_norm=hc.norm))
        q2 = q2[0] if isinstance(q2, (tuple, list)) else q2
        o2 = call(attention2_fm, mode, dict(q_T=q2, k_T=ca["kT"], v=ca["v"]),
                  dict(heads=heads, score_max=inp["c_cross"]))
        x = call(attn_back_fm, mode, dict(x_T=x, o_T=o2, gate=ca["gate"], wo_t=ca["wo"]), {})
    return call(ffn_half_fm, mode, dict(x_T=x, scale1p=ff["s1p"], shift=ff["shift"], gate=ff["gate"],
                                        w1_t=ff["w1"], w2_t=ff["w2"]),
                dict(act=hf.act, eps=hf.norm_eps, x_norm=hf.norm))


# ---------------------------------------------------------------- gate형 FFN 블록(셀프 어텐션 + ffn_glu_fm)

GLU_H = 1024           # small 폭의 gate형 은닉(H/128, D/128이 코어 수로 나뉘어야 은닉 나누기가 된다)


def glu_spec(res, bias=False, act="situ"):
    """MOSS 결합 블록 꼴의 작은 명세: 셀프 어텐션(RMSNorm) + gate형 FFN(RMSNorm, SiTU(4, 25) 또는 SwiGLU)."""
    D, F, dh = SHAPES["small"][:3]
    return BlockSpec(dim=D, residual=res, halves=(
        AttnHalf(kind="self", heads=F // dh, kv_heads=F // dh, head_dim=dh, norm="rms", norm_eps=EPS, qk_norm="rms",
                 qk_norm_eps=EPS, rope="split_half", qkv_bias=False, out_bias=False, key_mask=False,
                 softmax_scale=None, fused=False),
        FfnHalf(norm="rms", norm_eps=EPS, hidden=GLU_H, kind="glu", act=act,
                act_params=(4.0, 25.0) if act == "situ" else (), bias=bias)))


def glu_inputs(B, res, bias=False, mod=True, seed=0):
    """glu_spec 블록의 입력: make_inputs("small")의 셀프 절반 + ffn_glu_fm 가중치(glu_kernel_args)."""
    from nkidnn.kernels.ffn_glu import glu_kernel_args
    inp = make_inputs("small", B, res, seed)
    D = SHAPES["small"][0]
    rng = np.random.default_rng(seed + 7)
    wu, wg, wd = weight(rng, GLU_H, D), weight(rng, GLU_H, D), weight(rng, D, GLU_H)
    b = {}
    if bias:
        b = dict(b_up=0.1 * rng.standard_normal(GLU_H), b_gate=0.1 * rng.standard_normal(GLU_H),
                 b_down=0.1 * rng.standard_normal(D))
    ga = glu_kernel_args(wu, wg, wd, **b)
    t = inp["t"]["ff"]
    inp["t"]["glu"] = {"s1p": t["s1p"], "shift": t["shift"] if mod else None, "gate": t["gate"] if mod else None,
                       "w1": ga["w_ug_t"], "w2": ga["w_d_t"], "bu": ga.get("b_u"), "bg": ga.get("b_g"),
                       "bd": ga.get("b_d")}
    return inp


def glu_gen_args(inp):
    sa, g = inp["t"]["sa"], inp["t"]["glu"]
    a = {"x_T": inp["x"], "rope_T": inp["rope"]}
    for n in ("s1p", "shift", "gate", "wq", "wk", "wv", "qn", "kn", "wo"):
        a[f"h0_{n}"] = sa[n]
    for n in ("s1p", "shift", "gate", "w1", "w2", "bu", "bg", "bd"):
        if g[n] is not None:
            a[f"h1_{n}"] = g[n]
    return a


def glu_seq(inp, spec, mode="sim"):
    """단계 커널을 하나씩(셀프 앞단 -> attention2 -> 뒷단 -> ffn_glu_fm)."""
    from nkidnn.kernels.attention2 import attention2_fm
    from nkidnn.kernels.attn_proj import attn_back_fm, attn_front_fm
    from nkidnn.kernels.block_gen import glu_act
    from nkidnn.kernels.ffn_glu import ffn_glu_fm
    sa, g = inp["t"]["sa"], inp["t"]["glu"]
    hs, hf = spec.halves
    q, k, v = call(attn_front_fm, mode, dict(x_T=inp["x"], scale1p=sa["s1p"], shift=sa["shift"], wq_t=sa["wq"],
                                             wk_t=sa["wk"], wv_t=sa["wv"], q_norm_w=sa["qn"], k_norm_w=sa["kn"],
                                             rope_T=inp["rope"]),
                   dict(head_dim=hs.head_dim, eps=hs.norm_eps, norm_eps=hs.qk_norm_eps, x_norm=hs.norm))
    o = call(attention2_fm, mode, dict(q_T=q, k_T=k, v=v), dict(heads=inp["B"] * hs.heads, score_max=inp["c_self"]))
    x = call(attn_back_fm, mode, dict(x_T=inp["x"], o_T=o, gate=sa["gate"], wo_t=sa["wo"]), {})
    act, ap = glu_act(hf)
    return call(ffn_glu_fm, mode, dict(x_T=x, scale1p=g["s1p"], shift=g["shift"], gate=g["gate"], w_ug_t=g["w1"],
                                       w_d_t=g["w2"], b_u=g["bu"], b_g=g["bg"], b_d=g["bd"]),
                dict(act=act, act_params=ap, norm=hf.norm, eps=hf.norm_eps))


def glu_plan_for(spec, inp, barriers="split", lnc=2):
    from nkidnn.kernels.block_gen import simple_plan
    T = inp["x"].shape[1]
    return simple_plan(spec, score_max={0: inp["c_self"]}, barriers=barriers, n_tokens=T, n_cores=lnc)


def stages_call(inp, spec, mode, plan=None, roles=ROLES):
    """block_gen.run_stages(사다리의 stages 칸): 단계 커널을 하나씩 부른다(시뮬레이터면 커널마다 nki.simulate)."""
    from nkidnn.kernels.block_gen import run_stages
    a = gen_args(inp, spec, roles)
    x = a.pop("x_T")
    rope = a.pop("rope_T", None)
    plan = plan or plan_for(spec, inp, "split", roles)
    if mode == "sim":
        return run_stages(x, spec, plan, rope_T=rope, call=lambda k, *p, **kw: nki.simulate(k)(*p, **kw), **a)
    if mode == "eager":
        import torch_neuronx  # noqa: F401
        return _from_torch(run_stages(_to_neuron(x), spec, plan, rope_T=_to_neuron(rope),
                                      **{k: _to_neuron(v) for k, v in a.items()}))
    raise ValueError(f"stages_call mode {mode}")


def build(args_ns):
    inp = make_inputs(args_ns.shape, args_ns.B, args_ns.res, args_ns.seed)
    spec = make_spec(args_ns.shape, args_ns.res, args_ns.cross, _roles(args_ns))
    return inp, spec


def _roles(args_ns):
    return tuple(getattr(args_ns, "halves", ",".join(ROLES)).split(","))


def variant_call(variant, inp, spec, roles=ROLES, attn="a2"):
    """(커널, 인자 dict, 키워드 dict, 계획). ref는 생성기가 없는 소스(예: 생성기 이전 main)에서도 돈다."""
    if variant == "ref":
        from nkidnn.kernels.block import dit_block_fused_fm
        assert tuple(roles) == ROLES and spec.halves[1].fused, "ref (dit_block_fused_fm) is the full fused-cross block"
        a, kw = ref_args(inp, spec, attn)
        return dit_block_fused_fm, a, kw, None
    if variant in ("gen", "gen_all"):
        from nkidnn.kernels.block_gen import block_gen_fm
        plan = plan_for(spec, inp, "split" if variant == "gen" else "all", roles)
        return block_gen_fm, gen_args(inp, spec, roles), {"spec": spec, "plan": plan}, plan
    raise ValueError(variant)


def out_bytes(y):
    y = np.asarray(y)
    raw = y.view(np.uint16) if y.dtype.itemsize == 2 else y
    return y, raw


def cmd_run(a):
    inp, spec = build(a)
    lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1"))
    if a.art:
        os.makedirs(os.path.expanduser(a.art), exist_ok=True)
        os.environ["NKI_ARTIFACTS_DIR"] = os.path.abspath(os.path.expanduser(a.art))
    t0 = time.perf_counter()
    plan = None
    if a.variant == "seq" and (a.mode == "eager" or _roles(a) != ROLES):
        raise SystemExit("seq is for --mode sim|chip and the full block")
    if a.variant == "seq":
        y = run_seq(inp, spec, a.mode)
    else:
        kern, args, kw, plan = variant_call(a.variant, inp, spec, _roles(a), a.attn)
        y = call(kern, a.mode, args, kw)
    wall = time.perf_counter() - t0
    y, raw = out_bytes(y)
    meta = {"variant": a.variant, "mode": a.mode, "shape": a.shape, "B": a.B, "res": a.res, "cross": a.cross,
            "halves": a.halves, "attn": a.attn,
            "seed": a.seed, "lnc": lnc, "dtype": str(y.dtype), "out_shape": list(y.shape),
            "sha256": hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest(),
            "finite": bool(np.isfinite(y.astype(np.float32)).all()), "wall_s": round(wall, 2),
            "c_self": inp["c_self"], "c_cross": inp["c_cross"], "spec_key": spec.key()[:16],
            "plan": repr(plan) if plan is not None else None, "src": SRC}
    out = os.path.expanduser(a.out)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez(out, raw=raw, meta=json.dumps(meta))
    print(json.dumps(meta))
    return 0 if meta["finite"] else 1


def load_out(path):
    d = np.load(os.path.expanduser(path))
    meta = json.loads(str(d["meta"]))
    raw = d["raw"]
    if meta["dtype"] == "bfloat16":
        import ml_dtypes
        val = raw.view(ml_dtypes.bfloat16).astype(np.float64)
    else:
        val = raw.astype(np.float64)
    return raw, val, meta


def cmd_compare(a):
    ra, va, ma = load_out(a.a)
    rb, vb, mb = load_out(a.b)
    same_dtype = ma["dtype"] == mb["dtype"] and ra.shape == rb.shape
    same = same_dtype and ra.tobytes() == rb.tobytes()
    res = {"a": ma["variant"], "b": mb["variant"], "a_sha": ma["sha256"][:16], "b_sha": mb["sha256"][:16],
           "same_dtype_shape": same_dtype, "bytes_equal": same}
    if same_dtype:
        diff = np.abs(va - vb)
        res.update(n_diff=int((ra != rb).sum()), frac_diff=float((ra != rb).mean()), max_abs=float(diff.max()),
                   rel_l2=float(np.linalg.norm(va - vb) / max(np.linalg.norm(vb), 1e-30)))
    print(json.dumps(res))
    ok = (not same) if a.expect_differ else same
    return 0 if ok else 1


def _time_config(a, B, res, variants):
    """한 구성(B, res)에서 변형들의 NEFF를 같은 입력으로 번갈아 잰다(nrtpy device)."""
    from nrtpy import NrtpyModel, NrtpyTensor
    ns = argparse.Namespace(shape=a.shape, B=B, res=res, cross="fused", seed=a.seed)
    inp, spec = build(ns)
    models = {}
    for v in variants:
        path = os.path.join(os.path.expanduser(a.neff_root), f"{v}_b{B}_{res}", "kernel.neff")
        _, args, _, _ = variant_call(v, inp, spec)
        m = NrtpyModel.load_from_neff(path)
        feed = {}
        for tname in m.input_tensors_info:
            if tname not in args:
                raise KeyError(f"{v}: NEFF input {tname!r} not in kernel args {sorted(args)}")
            feed[tname] = NrtpyTensor.from_numpy(np.ascontiguousarray(args[tname]), name=tname)
        models[v] = (m, feed, path)
    res_ = {k: [] for k in models}
    for _ in range(a.rounds):
        for v, (m, feed, _p) in models.items():
            st = m.benchmark(inputs=feed, warmup_iter=a.warmup, benchmark_iter=a.iters, mode="device")
            res_[v].append({"mean_ms": round(st.mean_ms, 4), "min_ms": round(st.min_ms, 4)})
    out = {}
    for v, rs in res_.items():
        means = sorted(x["mean_ms"] for x in rs)
        out[v] = {"median_of_means_ms": means[len(means) // 2], "min_ms": min(x["min_ms"] for x in rs),
                  "rounds": rs, "neff": models[v][2]}
    if len(variants) == 2:
        a0, b0 = out[variants[0]]["median_of_means_ms"], out[variants[1]]["median_of_means_ms"]
        out[f"diff_pct_{variants[1]}_vs_{variants[0]}"] = round(100 * (b0 - a0) / a0, 3)
    out["thermal_after"] = _thermal()
    return out


def cmd_time(a):
    """구성마다 변형 NEFF(<neff_root>/<변형>_b<B>_<res>/kernel.neff)를 번갈아 잰다. 한 프로세스(--perf 한 번)에 모은다."""
    summ = {"condition": {"shape": a.shape, "rounds": a.rounds, "iters": a.iters, "warmup": a.warmup,
                          "cores": os.environ.get("NEURON_RT_VISIBLE_CORES"), "thermal_before": _thermal()}}
    variants = a.variants.split(",")
    for cfg in a.configs.split(","):
        B, res = cfg.split(":")
        key = f"b{B}_{res}"
        summ[key] = _time_config(a, int(B), res, variants)
        print(json.dumps({key: {v: summ[key][v]["median_of_means_ms"] for v in variants}}), flush=True)
    print(json.dumps(summ, indent=1))
    if a.out:
        with open(os.path.expanduser(a.out), "w") as f:
            json.dump(summ, f, indent=1)
    return 0


def _sim_out(kern, args, kw):
    y = np.asarray(nki.simulate(kern)(**args, **kw))
    return y


def cmd_sim_gate(a):
    """시뮬레이터 게이트(한 프로세스, LNC는 환경 변수 그대로). 바이트 대조와 거부 시험. 종료 코드 0이면 통과."""
    from nkidnn.kernels.block_gen import block_gen_fm, simple_plan
    from nkidnn.spec import BlockPlan, StagePlan
    lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1"))
    checks, fails = [], []

    def rec(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            fails.append(name)
        print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail else ""), flush=True)

    def bytes_eq(y1, y2):
        return y1.dtype == y2.dtype and y1.shape == y2.shape and y1.tobytes() == y2.tobytes()

    cases = [(B, res, cross) for cross in ("fused", "unfused") for B in (1, 2) for res in ("bf16", "fp32")]
    for B, res, cross in cases:
        ns = argparse.Namespace(shape=a.shape, B=B, res=res, cross=cross, seed=a.seed)
        inp, spec = build(ns)
        tag = f"lnc{lnc}_B{B}_{res}_{cross}"
        t0 = time.perf_counter()
        ys = {}
        ys["seq"] = np.asarray(run_seq(inp, spec, "sim"))
        for v in ("gen", "gen_all") + (("ref",) if cross == "fused" and lnc > 1 else ()):
            k, args, kw, _ = variant_call(v, inp, spec)
            ys[v] = _sim_out(k, args, kw)
        ys["stages"] = np.asarray(stages_call(inp, spec, "sim"))     # 사다리 마지막 칸(block_gen.run_stages)
        for v, y in ys.items():
            rec(f"{tag}:{v}_finite", np.isfinite(y.astype(np.float32)).all())
        base = "ref" if "ref" in ys else "seq"
        for v in ys:
            if v != base:
                rec(f"{tag}:{v}=={base}", bytes_eq(ys[v], ys[base]),
                    f"sha {hashlib.sha256(ys[v].tobytes()).hexdigest()[:12]} vs "
                    f"{hashlib.sha256(ys[base].tobytes()).hexdigest()[:12]}")
        rec(f"{tag}:dtype", str(ys[base].dtype) == ("float32" if res == "fp32" else "bfloat16"), str(ys[base].dtype))
        print(f"  {tag}: {time.perf_counter() - t0:.1f} s", flush=True)

    # gate형 FFN 블록(셀프 + ffn_glu_fm): 토큰 512(은닉 나누기)와 1024(토큰 나누기), bias, 변조 없음(shift·gate None)
    from nkidnn.kernels.block_gen import run_stages
    from nkidnn.kernels.ffn_glu import glu_split
    sim = lambda k, *p, **kw: nki.simulate(k)(*p, **kw)   # noqa: E731
    D_s, L_s = SHAPES["small"][0], SHAPES["small"][4]
    for B, res, bias, mod, act in ((1, "bf16", False, True, "situ"), (2, "bf16", False, True, "situ"),
                                   (1, "fp32", True, True, "silu"), (2, "fp32", True, False, "situ"),
                                   (1, "bf16", False, False, "silu")):
        spec_g = glu_spec(res, bias, act)
        inp_g = glu_inputs(B, res, bias, mod, a.seed)
        T = B * L_s
        mode = glu_split(T, D_s, GLU_H, lnc)
        tag = f"lnc{lnc}_glu_B{B}_{res}_{act}_bias{int(bias)}_mod{int(mod)}_{mode}"
        t0 = time.perf_counter()
        ys = {"seq": np.asarray(glu_seq(inp_g, spec_g))}
        plans = {"gen": glu_plan_for(spec_g, inp_g, "split", lnc), "gen_all": glu_plan_for(spec_g, inp_g, "all", lnc)}
        for v, pl in plans.items():
            ys[v] = _sim_out(block_gen_fm, glu_gen_args(inp_g), {"spec": spec_g, "plan": pl})
        ag = glu_gen_args(inp_g)
        xg, rg = ag.pop("x_T"), ag.pop("rope_T")
        ys["stages"] = np.asarray(run_stages(xg, spec_g, plans["gen"], rope_T=rg, call=sim, **ag))
        want_bar = (0, 1, 2) if mode == "hidden" else (0, 1)
        rec(f"{tag}:barriers", plans["gen"].barriers == want_bar, f"{plans['gen'].barriers} want {want_bar}")
        for v, y in ys.items():
            rec(f"{tag}:{v}_finite", np.isfinite(y.astype(np.float32)).all())
        for v in ys:
            if v != "seq":
                rec(f"{tag}:{v}==seq", bytes_eq(ys[v], ys["seq"]),
                    f"sha {hashlib.sha256(ys[v].tobytes()).hexdigest()[:12]} vs "
                    f"{hashlib.sha256(ys['seq'].tobytes()).hexdigest()[:12]}")
        print(f"  {tag}: {time.perf_counter() - t0:.1f} s", flush=True)

    def g_expect(name, exc, spec_g, inp_g, plan=None, drop=()):
        args_g = {k_: v_ for k_, v_ in glu_gen_args(inp_g).items() if k_ not in drop}
        try:
            _sim_out(block_gen_fm, args_g, {"spec": spec_g, "plan": plan or glu_plan_for(spec_g, inp_g, "split", lnc)})
            rec(f"reject:{name}", False, "no exception")
        except exc as e:
            rec(f"reject:{name}", True, f"{type(e).__name__}: {str(e)[:140]}")
        except Exception as e:  # noqa: BLE001
            rec(f"reject:{name}", False, f"unexpected {type(e).__name__}: {str(e)[:200]}")

    inp_b1 = glu_inputs(1, "bf16", False, True, a.seed)
    g_expect("glu_gelu_not_supported", NotImplementedError, glu_spec("bf16", False, "gelu"), inp_b1)
    g_expect("glu_bias_slots_missing", ValueError, glu_spec("bf16", True), inp_b1)
    inp_bias = glu_inputs(1, "bf16", True, True, a.seed)
    g_expect("glu_bias_slots_extra", ValueError, glu_spec("bf16", False), inp_bias)
    g_expect("glu_hidden_vs_spec", ValueError, dataclasses.replace(glu_spec("bf16"), halves=(
        glu_spec("bf16").halves[0], dataclasses.replace(glu_spec("bf16").halves[1], hidden=2 * GLU_H))), inp_b1)
    if lnc > 1:
        # 토큰 1024(토큰 나누기)로 만든 계획(ffn_glu_fm 앞 장벽 없음)을 토큰 512(은닉 나누기)에 쓰면 추적에서 멈춘다
        inp_b2 = glu_inputs(2, "bf16", False, True, a.seed)
        p1024 = glu_plan_for(glu_spec("bf16"), inp_b2, "split", lnc)
        g_expect("glu_plan_for_other_T", ValueError, glu_spec("bf16"), inp_b1, plan=p1024)

    # LNC 1에서 기준 커널(장벽을 늘 낸다)은 돌지 않는다. 생성기는 장벽을 내지 않아 돈다(위)
    ns = argparse.Namespace(shape=a.shape, B=1, res="bf16", cross="fused", seed=a.seed)
    inp, spec = build(ns)
    if lnc == 1:
        k, args, kw, _ = variant_call("ref", inp, spec)
        try:
            _sim_out(k, args, kw)
            rec("lnc1:ref_raises", False, "dit_block_fused_fm ran at LNC 1")
        except Exception as e:  # noqa: BLE001
            rec("lnc1:ref_raises", True, f"{type(e).__name__}: {str(e)[:120]}")

    # 거부 시험: 명세·계획이 맞지 않으면 추적 단계에서 멈춘다
    k, args, kw, plan = variant_call("gen", inp, spec)

    def expect(name, exc, **over):
        kw2 = dict(kw, **{kk: vv for kk, vv in over.items() if kk in ("spec", "plan")})
        args2 = dict(args, **{kk: vv for kk, vv in over.items() if kk not in ("spec", "plan")})
        try:
            _sim_out(k, args2, kw2)
            rec(f"reject:{name}", False, "no exception")
        except exc as e:
            rec(f"reject:{name}", True, f"{type(e).__name__}: {str(e)[:140]}")
        except Exception as e:  # noqa: BLE001
            rec(f"reject:{name}", False, f"unexpected {type(e).__name__}: {str(e)[:200]}")

    expect("residual_mismatch", AssertionError, spec=dataclasses.replace(spec, residual="fp32"))
    expect("missing_split_barrier", ValueError,
           plan=BlockPlan(stages=plan.stages, barriers=tuple(b for b in plan.barriers if b != 0), mask_tail=0))
    expect("stage_order", ValueError,
           plan=BlockPlan(stages=(plan.stages[1], plan.stages[0]) + plan.stages[2:], barriers=plan.barriers,
                          mask_tail=0))
    expect("reserved_param", ValueError,
           plan=BlockPlan(stages=(StagePlan(half=0, kernel="attn_front_fm", params=(("eps", 1e-5),)),)
                          + plan.stages[1:], barriers=plan.barriers, mask_tail=0))
    masked = dataclasses.replace(spec, halves=(dataclasses.replace(spec.halves[0], key_mask=True),) + spec.halves[1:])
    expect("key_mask_tensor_missing", ValueError, spec=masked, plan=plan)
    expect("key_mask_without_masked_half", ValueError, key_mask=np.ones((inp["B"], inp["x"].shape[1] // inp["B"]),
                                                                         np.float32))
    masked_cross = dataclasses.replace(spec, halves=(spec.halves[0], dataclasses.replace(spec.halves[1], key_mask=True),
                                                      spec.halves[2]))
    expect("key_mask_on_cross", NotImplementedError, spec=masked_cross, plan=plan)
    expect("key_mask_shape", ValueError, spec=masked, plan=plan, key_mask=np.ones((inp["B"], 64), np.float32))
    expect("x_dim_mismatch", AssertionError, spec=dataclasses.replace(spec, dim=spec.dim + 128))
    expect("missing_slot", ValueError, h2_w2=None)
    expect("extra_slot", ValueError, h0_cb=args["h1_cb"])
    expect("missing_rope", ValueError, rope_T=None)

    # 단계 사이의 배치나 dtype을 바꾸는 인자는 계획에 둘 수 없다(허용 목록 밖)
    def with_param(stage, name, value):
        st = list(plan.stages)
        st[stage] = StagePlan(half=st[stage].half, kernel=st[stage].kernel,
                              params=st[stage].params + ((name, value),))
        return BlockPlan(stages=tuple(st), barriers=plan.barriers, mask_tail=0)

    stage_of = {s.kernel: n for n, s in enumerate(plan.stages)}
    expect("front_layout_global", ValueError, plan=with_param(stage_of["attn_front_fm"], "layout", "global"))
    expect("back_o_layout_global", ValueError, plan=with_param(stage_of["attn_back_fm"], "o_layout", "global"))
    expect("back_out_dtype_fp32", ValueError, plan=with_param(stage_of["attn_back_fm"], "out_dtype", "float32"))
    expect("attn_check_flag", ValueError, plan=with_param(stage_of["attention2_fm"], "check", True))
    expect("ffn_unknown_param", ValueError, plan=with_param(stage_of["ffn_half_fm"], "not_a_param", 1))
    # 텐서 모양이 명세와 맞지 않으면 ValueError(check_shapes)
    hs = spec.halves[0]
    wide = dataclasses.replace(spec, halves=(dataclasses.replace(hs, heads=hs.heads * 2, kv_heads=hs.kv_heads * 2),)
                               + spec.halves[1:])
    expect("self_heads_vs_weight_width", ValueError, spec=wide)
    hc = spec.halves[1]
    wide_c = dataclasses.replace(spec, halves=(spec.halves[0], dataclasses.replace(
        hc, heads=hc.heads * 2, kv_heads=hc.kv_heads * 2)) + spec.halves[2:])
    expect("cross_heads_vs_weight_width", ValueError, spec=wide_c)
    # 크로스 K/V만 폭이 틀린 경우(가중치는 맞음): 프롬프트 K/V를 다른 head 수로 만든 배선 실수
    expect("cross_kv_width", ValueError, h1_kT=np.ascontiguousarray(args["h1_kT"][:-128]),
           h1_v=np.ascontiguousarray(args["h1_v"][:, :-128]))
    big_ffn = dataclasses.replace(spec, halves=spec.halves[:2] + (dataclasses.replace(
        spec.halves[2], hidden=spec.halves[2].hidden + 128),))
    expect("ffn_hidden_vs_weight", ValueError, spec=big_ffn)
    two = {n: np.concatenate([args[f"h2_{n}"]] * 2) for n in ("s1p", "shift", "gate")}
    expect("batch_mismatch_across_halves", ValueError, h2_s1p=two["s1p"], h2_shift=two["shift"], h2_gate=two["gate"])
    expect("rope_length", ValueError, rope_T=np.ascontiguousarray(args["rope_T"][:, :, :-64]))

    hg_sim_checks(rec, bytes_eq, lnc, a.seed)

    summary = {"lnc": lnc, "shape": a.shape, "checks": len(checks), "passed": len(checks) - len(fails),
               "failed": fails}
    print(json.dumps(summary))
    if a.out:
        with open(os.path.expanduser(a.out), "w") as f:
            json.dump({"summary": summary, "checks": checks}, f, indent=1)
    return 0 if not fails else 1


# ---------------------------------------------------------------- head 묶음(stages 칸, 큰 길이)

def _sim_contig(k, *p, **kw):
    """시뮬레이터 호출: NumPy 뷰(묶음의 행·열 구간)를 연속 배열로 바꿔 넘긴다(칩은 뷰를 그대로 받는다)."""
    p = [np.ascontiguousarray(x) if isinstance(x, np.ndarray) else x for x in p]
    kw = {kk: (np.ascontiguousarray(v) if isinstance(v, np.ndarray) else v) for kk, v in kw.items()}
    return nki.simulate(k)(*p, **kw)


def hg_case(B, res, masked, seed=0, lnc=2, tail=128, pad=40):
    """head 12개 작은 블록(셀프 어텐션 + plain FFN)의 run_stages 인자: (명세, 계획, x, rope, key_mask, 텐서 자리)."""
    from nkidnn.kernels.block_gen import simple_plan
    inp = make_inputs("heads12", B, res, seed)
    spec = make_spec("heads12", res, "unfused", roles=("sa", "ff"))
    if masked:
        spec = dataclasses.replace(spec, halves=(dataclasses.replace(spec.halves[0], key_mask=True),) + spec.halves[1:])
    a_ = gen_args(inp, spec, ("sa", "ff"))
    x, rope = a_.pop("x_T"), a_.pop("rope_T")
    L = x.shape[1] // B
    km, mt = None, 0
    if masked:
        km = np.ones((B, L), np.float32)
        km[:, L - pad:] = 0.0
        mt = tail
    plan = simple_plan(spec, score_max={0: inp["c_self"]}, n_tokens=x.shape[1], n_cores=lnc, mask_tail=mt)
    return spec, plan, x, rope, km, a_


def hg_sim_checks(rec, bytes_eq, lnc, seed):
    """stages 칸의 head 묶음 호출(stage_calls.head_group_call): 묶음 G(2, 3)의 블록 출력이 묶음 1과 바이트 동일한지,
    틀린 변형(묶음 출력을 거꾸로 잇기)이 걸리는지. 뷰 도우미 nkidnn.spec.head_groups(K1-T8)가 없는 트리면 그 사실을 실패로
    남긴다."""
    try:
        from nkidnn.spec.head_groups import head_group_views  # noqa: F401
    except ImportError as e:
        rec("head_groups:helpers_available", False, f"{e} (K1-T8 nkidnn/spec/head_groups.py not in this tree)")
        return
    from nkidnn.kernels.block_gen import run_stages
    from nkidnn.spec.planner import head_group_choices
    from nkidnn.spec.stage_calls import head_group_call
    H = SHAPES["heads12"][1] // SHAPES["heads12"][2]
    gs = [g for g in head_group_choices(H, lnc) if g in (2, 3)]
    for B, res, masked in ((1, "fp32", True), (2, "bf16", False), (1, "bf16", True)):
        spec, plan, x, rope, km, slots = hg_case(B, res, masked, seed, lnc)
        tag = f"head_groups:lnc{lnc}_B{B}_{res}_mask{int(masked)}"
        t0 = time.perf_counter()
        y1 = np.asarray(run_stages(x, spec, plan, rope_T=rope, call=_sim_contig, key_mask=km, **slots))
        rec(f"{tag}_G1_finite", np.isfinite(y1.astype(np.float32)).all())
        for g in gs:
            yg = np.asarray(run_stages(x, spec, plan, rope_T=rope, call=head_group_call(H, g, lnc, inner=_sim_contig),
                                       key_mask=km, **slots))
            rec(f"{tag}_G{g}==G1", bytes_eq(yg, y1), f"sha {hashlib.sha256(yg.tobytes()).hexdigest()[:12]} vs "
                                                      f"{hashlib.sha256(y1.tobytes()).hexdigest()[:12]}")
        g = gs[-1]
        yr = np.asarray(run_stages(x, spec, plan, rope_T=rope,
                                   call=head_group_call(H, g, lnc, inner=_sim_contig,
                                                        join_order=list(reversed(range(g)))),
                                   key_mask=km, **slots))
        rec(f"{tag}_G{g}_reversed_join_caught", not bytes_eq(yr, y1), "wrong variant must differ")
        print(f"  {tag}: {time.perf_counter() - t0:.1f} s", flush=True)
    # LNC 2에서 묶음당 head가 홀수인 묶음 수는 split.head_group_bounds가 막는다
    if lnc == 2:
        spec, plan, x, rope, km, slots = hg_case(1, "bf16", False, seed, lnc)
        try:
            run_stages(x, spec, plan, rope_T=rope, call=head_group_call(H, 12, lnc, inner=_sim_contig), **slots)
            rec("head_groups:odd_heads_per_group_rejected", False, "12 groups of 1 head ran under LNC 2")
        except AssertionError as e:
            rec("head_groups:odd_heads_per_group_rejected", True, str(e)[:120])


def cmd_hg_check(a):
    """칩(TorchNeuron eager, 코어 하나): MOSS 꼴 블록(D 3072, head 24, 마스크, N = n_img + bucket)을 한 가지로 돌려
    <out>/<what>.npy에 남긴다. --what gen(block_gen_fm, default 칸) | stages(run_stages, --groups G, --reverse면 틀린
    변형) | compare(남은 파일을 gen과 바이트 대조). 호출 하나에 구성 하나(컴파일이 길어 10분 안쪽으로 나눈다)."""
    from nkidnn.kernels.block_gen import block_gen_fm, run_stages
    lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
    out = os.path.expanduser(a.out_dir)
    os.makedirs(out, exist_ok=True)
    if a.what == "compare":
        base = np.load(os.path.join(out, "gen.npy"))
        rows, bad = [], []
        for f in sorted(os.listdir(out)):
            if not f.endswith(".npy") or f == "gen.npy":
                continue
            y = np.load(os.path.join(out, f))
            wrong = "reverse" in f
            d = {"name": f[:-4], "wrong": wrong, "bytes_equal": bool(y.shape == base.shape and y.tobytes() == base.tobytes()),
                 "rel_l2": float(np.linalg.norm(y.astype(np.float64) - base) / np.linalg.norm(base.astype(np.float64)))}
            d["ok"] = (not d["bytes_equal"]) if wrong else d["bytes_equal"]
            rows.append(d)
            if not d["ok"]:
                bad.append(d["name"])
            print("RESULT " + json.dumps(d), flush=True)
        print(json.dumps({"summary": {"checked": len(rows), "failed": bad}}), flush=True)
        return 0 if rows and not bad else 1
    import torch_neuronx  # noqa: F401
    mi = mask_inputs(a.n_img, a.bucket, a.pad, a.seed)
    sp = moss_like_spec(True)
    plan = mask_plan(sp, mi, mi["L"], a.bucket, a.path, lnc)
    args = {k_: _to_neuron(v_) for k_, v_ in mask_gen_args(mi, False).items()}
    t0 = time.time()
    if a.what == "gen":
        y = _from_torch(block_gen_fm(**args, spec=sp, plan=plan))
        name = "gen"
    else:
        from nkidnn.spec.stage_calls import head_group_call
        x, rope, km = args.pop("x_T"), args.pop("rope_T"), args.pop("key_mask")
        g = int(a.groups)
        hg = None
        if g > 1 or a.reverse:
            hg = head_group_call(MOSS_HEADS, g, lnc, join_order=list(reversed(range(g))) if a.reverse else None)
        y = _from_torch(run_stages(x, sp, plan, rope_T=rope, key_mask=km, call=hg, **args))
        name = f"stages_G{g}" + ("_reverse" if a.reverse else "")
    np.save(os.path.join(out, name + ".npy"), np.asarray(y))
    print(json.dumps({"saved": name, "shape": list(np.asarray(y).shape), "dtype": str(np.asarray(y).dtype),
                      "seconds": round(time.time() - t0, 1), "finite": bool(np.isfinite(np.asarray(y)).all())}),
          flush=True)
    return 0


def cmd_dispatch_profile(a):
    """(칩, eager) block_gen_fm과 dit_block_fused_fm 호출 a.profile번씩을 cProfile로 보고(동기화 없이 이어서 낸 발행),
    누적 시간 상위 함수와 그 파일을 찍는다(파이썬 쪽 발행 비용이 어디서 드는지)."""
    import cProfile
    import io
    import pstats

    import torch
    import torch_neuronx  # noqa: F401
    ns = argparse.Namespace(shape="anima", B=1, res=a.res, cross="fused", seed=a.seed)
    inp, spec = build(ns)
    out = {}
    for v in ("gen", "ref"):
        k, args, kw, _ = variant_call(v, inp, spec)
        args = {kk: _to_neuron(vv) for kk, vv in args.items()}
        k(**args, **kw)
        torch.neuron.synchronize()
        pr = cProfile.Profile()
        n = int(a.profile)
        for r in range(max(1, n // 6)):
            pr.enable()
            for _ in range(min(6, n)):
                k(**args, **kw)
            pr.disable()
            torch.neuron.synchronize()
        buf = io.StringIO()
        st = pstats.Stats(pr, stream=buf)
        st.sort_stats("tottime").print_stats(18)
        print(f"===== {v} ({k.__name__ if hasattr(k, '__name__') else k}) tottime top", flush=True)
        print(buf.getvalue(), flush=True)
        buf = io.StringIO()
        st = pstats.Stats(pr, stream=buf)
        st.sort_stats("cumulative").print_stats(25)
        print(f"===== {v} cumulative top", flush=True)
        print(buf.getvalue(), flush=True)
        out[v] = {"calls": n}
    return 0


def cmd_dispatch_chip(a):
    """(칩, eager) 블록 커널 호출 하나의 호스트 발행 시간: block_gen_fm 대 dit_block_fused_fm(Anima 꼴, 같은 입력). 동기화
    없이 이어서 낸 호출마다 (전체 발행 시간, 그 안의 C++ 디스패치 torch_neuronx._C._nki_dispatch_eager 시간)을 재고
    파이썬 몫 = 전체 - C++로 나눈다. 둘째 호출부터(컴파일·적재 뒤). 번갈아 rounds번."""
    import statistics

    import torch
    import torch_neuronx  # noqa: F401
    import torch_neuronx._C as _C
    ns = argparse.Namespace(shape="anima", B=1, res=a.res, cross="fused", seed=a.seed)
    inp, spec = build(ns)
    runs = {}
    for v in ("gen", "ref"):
        k, args, kw, _ = variant_call(v, inp, spec)
        runs[v] = (k, {kk: _to_neuron(vv) for kk, vv in args.items()}, kw)
    orig = _C._nki_dispatch_eager
    cpp = []

    def timed(*p, **k):
        t0 = time.perf_counter()
        r = orig(*p, **k)
        cpp.append((time.perf_counter() - t0) * 1e6)
        return r
    _C._nki_dispatch_eager = timed
    res = {v: {"total": [], "cpp": []} for v in runs}
    try:
        for v, (k, args, kw) in runs.items():
            k(**args, **kw)
            torch.neuron.synchronize()
        for _ in range(a.rounds):
            for v, (k, args, kw) in runs.items():
                for _i in range(a.calls):
                    del cpp[:]
                    t0 = time.perf_counter()
                    k(**args, **kw)
                    res[v]["total"].append((time.perf_counter() - t0) * 1e6)
                    res[v]["cpp"].append(sum(cpp))
                torch.neuron.synchronize()
    finally:
        _C._nki_dispatch_eager = orig
    out = {}
    for v, d in res.items():
        tot, cp = d["total"], d["cpp"]
        out[v] = {"total_us_median": round(statistics.median(tot), 1), "cpp_us_median": round(statistics.median(cp), 1),
                  "python_us_median": round(statistics.median([t - c for t, c in zip(tot, cp)]), 1),
                  "total_us_min": round(min(tot), 1), "n": len(tot)}
    out["extra_total_us"] = round(out["gen"]["total_us_median"] - out["ref"]["total_us_median"], 1)
    out["extra_cpp_us"] = round(out["gen"]["cpp_us_median"] - out["ref"]["cpp_us_median"], 1)
    out["load_avg"] = [round(x, 2) for x in os.getloadavg()]
    print(json.dumps(out), flush=True)
    if a.out:
        with open(os.path.expanduser(a.out), "w") as f:
            json.dump({**out, "raw": res}, f)
    return 0


def cmd_dispatch_sig(a):
    """(칩, eager) 커널 함수에 __signature__를 달기 전(off)과 단 뒤(on)의 호출당 발행 시간: block_gen_fm(SpecRunner)과
    dit_block_fused_fm(KernelDiT), Anima 1024² 같은 입력. 한 프로세스에서 라운드마다 순서를 바꿔(짝수 off -> on, 홀수
    on -> off) 재고, 라운드별 중앙값의 차(off - on)를 낸다. 같이 확인: 출력 바이트(off, on, 다시 off),
    torch-neuronx 등록 번호(register_kernel_to_torch가 돌려주는 값 = 디스패치 캐시 항목), 단 뒤 첫 호출 시간(다시
    추적하면 수백 ms 이상). nkidnn.models.spec_runner.pin_kernel_signatures가 다는 것과 같은 서명이다."""
    import inspect
    import statistics

    import torch
    import torch_neuronx  # noqa: F401
    import torch_neuronx._C as _C
    import torch_neuronx.nki_hop as hop
    ns = argparse.Namespace(shape="anima", B=1, res=a.res, cross="fused", seed=a.seed)
    inp, spec = build(ns)
    runs = {}
    for v in ("gen", "ref"):
        k, args, kw, _ = variant_call(v, inp, spec)
        runs[v] = (k, {kk: _to_neuron(vv) for kk, vv in args.items()}, kw)
    for v, (k, _, _) in runs.items():
        if "__signature__" in k.func.__dict__:
            raise RuntimeError(f"{v}: the kernel function already has __signature__ (run in a fresh process)")
    sigs = {v: inspect.signature(k.func) for v, (k, _, _) in runs.items()}

    def pin(on):
        for v, (k, _, _) in runs.items():
            if on:
                k.func.__signature__ = sigs[v]
            elif "__signature__" in k.func.__dict__:
                del k.func.__signature__
    reg_log, cpp = [], []
    orig_reg, orig_cpp = hop.register_kernel_to_torch, _C._nki_dispatch_eager

    def logged_reg(*p, **k):
        r = orig_reg(*p, **k)
        reg_log.append(r)
        return r

    def timed_cpp(*p, **k):
        t0 = time.perf_counter()
        r = orig_cpp(*p, **k)
        cpp.append((time.perf_counter() - t0) * 1e6)
        return r

    def outputs():
        o = {}
        for v, (k, args, kw) in runs.items():
            del reg_log[:]
            y = _from_torch(k(**args, **kw))
            o[v] = {"sha": hashlib.sha256(np.asarray(y).tobytes()).hexdigest()[:16], "registry": list(reg_log)}
        return o
    hop.register_kernel_to_torch, _C._nki_dispatch_eager = logged_reg, timed_cpp
    rep = {"params": {v: len(s.parameters) for v, s in sigs.items()}}
    samples = {(v, c): [] for v in runs for c in ("off", "on")}
    rmed = {(v, c): [] for v in runs for c in ("off", "on")}
    try:
        for v, (k, args, kw) in runs.items():     # 컴파일·적재
            k(**args, **kw)
            torch.neuron.synchronize()
        rep["out_off"] = outputs()
        pin(True)
        first = {}
        for v, (k, args, kw) in runs.items():
            t0 = time.perf_counter()
            k(**args, **kw)
            first[v] = round((time.perf_counter() - t0) * 1e3, 3)
            torch.neuron.synchronize()
        rep["first_call_after_pin_ms"] = first
        rep["out_on"] = outputs()
        for r in range(a.rounds):
            for c in (("off", "on") if r % 2 == 0 else ("on", "off")):
                pin(c == "on")
                for v, (k, args, kw) in runs.items():
                    tot = []
                    for _ in range(a.calls):
                        del cpp[:]
                        t0 = time.perf_counter()
                        k(**args, **kw)
                        tot.append(((time.perf_counter() - t0) * 1e6, sum(cpp)))
                    torch.neuron.synchronize()
                    samples[(v, c)] += tot
                    rmed[(v, c)].append(statistics.median(t for t, _ in tot))
        pin(False)
        rep["out_off_again"] = outputs()
    finally:
        pin(False)
        hop.register_kernel_to_torch, _C._nki_dispatch_eager = orig_reg, orig_cpp
    for v in runs:
        d = [x - y for x, y in zip(rmed[(v, "off")], rmed[(v, "on")])]
        row = {}
        for c in ("off", "on"):
            s = samples[(v, c)]
            row[c] = {"total_us_median": round(statistics.median(t for t, _ in s), 1),
                      "cpp_us_median": round(statistics.median(x for _, x in s), 1),
                      "python_us_median": round(statistics.median(t - x for t, x in s), 1),
                      "total_us_min": round(min(t for t, _ in s), 1), "n": len(s)}
        row["saving_us_per_round"] = {"mean": round(statistics.mean(d), 1), "stdev": round(statistics.stdev(d), 1),
                                      "median": round(statistics.median(d), 1), "positive": sum(x > 0 for x in d),
                                      "rounds": len(d)}
        rep[v] = row
    rep["bytes_same"] = {v: rep["out_off"][v]["sha"] == rep["out_on"][v]["sha"] == rep["out_off_again"][v]["sha"]
                         for v in runs}
    rep["registry_same"] = {v: rep["out_off"][v]["registry"] == rep["out_on"][v]["registry"]
                            == rep["out_off_again"][v]["registry"] for v in runs}
    rep["load_avg"] = [round(x, 2) for x in os.getloadavg()]
    print(json.dumps(rep), flush=True)
    if a.out:
        with open(os.path.expanduser(a.out), "w") as f:
            json.dump({**rep, "round_medians": {f"{v}_{c}": m for (v, c), m in rmed.items()}}, f, indent=1)
    return 0 if all(rep["bytes_same"].values()) and all(rep["registry_same"].values()) else 1


# ---------------------------------------------------------------- 컴파일 시점 코어 장벽 검사(인스턴스, 코어 안 씀)

MUT_LINE = "        if si in barriers:\n"      # block_gen_fm이 장벽을 내는 줄(변이는 이 줄만 바꾼다)


def mutant_src(drop, root):
    """block_gen.py의 장벽 내기 줄을 바꿔 drop 경계의 장벽을 빼는 소스 사본을 root 아래에 만든다. 계획(plan.barriers)은
    그대로라 check_plan은 지나고, 커널에서만 장벽이 빠진다(리뷰가 쓴 변이와 같은 방식)."""
    import shutil
    dst = os.path.join(root, "src_bar" + "".join(map(str, drop)))
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(os.path.join(SRC, "nkidnn"), os.path.join(dst, "nkidnn"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    path = os.path.join(dst, "nkidnn", "kernels", "block_gen.py")
    with open(path) as f:
        text = f.read()
    if text.count(MUT_LINE) != 1:
        raise RuntimeError(f"mutation site not found exactly once in {path}")
    text = text.replace(MUT_LINE, f"        if si in barriers and si not in {tuple(drop)!r}:  # MUT: 장벽 {drop}을 뺀다\n")
    with open(path, "w") as f:
        f.write(text)
    return dst


def cross_core_dependency(B, L, lnc):
    """어텐션 경계에서 한 코어가 다른 코어가 쓴 것을 읽는가. 토큰 커널은 split.core_token_ranges의 구간을 맡고
    attention2_fm은 (샘플·head, query 블록) unit을 고르게 나눈다. 샘플 수가 코어 수의 배수이고 토큰 구간이 정확히 샘플
    경계(코어마다 샘플 B/n개)면 두 분할이 같은 샘플 묶음을 같은 코어에 줘서 의존이 없다(그때 장벽을 빼도 검사기는
    통과한다. 계획기는 이 경우에도 장벽을 둔다: 분할이 같다고 확인된 경계만 생략한다)."""
    from nkidnn.kernels.split import core_token_ranges
    if lnc <= 1:
        return False
    if B % lnc:
        return True
    per = B // lnc * L                      # 코어마다 샘플 B/n개
    return core_token_ranges(B * L, lnc) != [(c * per, per) for c in range(lnc)]


def _check_one(kern, kwargs):
    from nkidnn.spec.barrier import barrier_check
    t0 = time.time()
    try:
        barrier_check(kern, kwargs)
        return {"result": "OK", "seconds": round(time.time() - t0, 1)}
    except RuntimeError as e:
        msg = str(e)
        i = msg.find("NCC_")
        code = msg[i:i + 11] if i >= 0 else None
        return {"result": "FAILED", "code": code, "seconds": round(time.time() - t0, 1),
                "msg": msg[:500].replace("\n", " | ")}


def plan_segments(inp, spec, lnc, rung=None):
    """계획기 일정(rung: 사다리 칸, None이면 계획기가 고른 칸)의 생성기 구간: [(이름, 커널, 인자, 키워드, 계획)].
    컴파일러 구간과 stages 구간(단계 커널을 따로 부르므로 생성기 호출이 아니다)은 빠진다."""
    from nkidnn.kernels.block_gen import block_gen_fm
    from nkidnn.spec.planner import PlanInput, plan_block
    D, F, dh, H, L, N = SHAPES[inp["shape"]]
    sched = plan_block(spec, PlanInput(tokens=L, batch=inp["B"], lnc=lnc, n_ctx=N), inp["c_self"], inp["c_cross"],
                       rung=rung)
    out = []
    for n, seg in enumerate(sched.segments):
        if seg.kind != "kernel":
            continue
        roles = tuple(ROLES[h] for h in seg.halves)
        out.append((f"plan_seg{n}_h{''.join(map(str, seg.halves))}", block_gen_fm, gen_args(inp, seg.spec, roles),
                    {"spec": seg.spec, "plan": seg.plan}, seg.plan))
    return out, sched


def cmd_barrier_check(a):
    """변형마다 barrier.barrier_check(컴파일만, 코어 장벽 검사기)를 돌린다. 기대: gen·gen_all·ref·plan(계획기 일정의
    구간마다)은 통과, 장벽을 뺀 변이(barN...)는 축이 바뀌는 경계를 하나라도 뺐으면 NCC_IXLB034로 실패(아니면 통과).
    결과는 한 줄에 하나의 JSON(RESULT). 기대와 모두 맞으면 종료 코드 0."""
    import subprocess
    import tempfile

    from nkidnn.kernels.block_gen import block_gen_fm, split_changes
    from nkidnn.kernels.ffn_glu import glu_split
    lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1"))
    glu = a.block == "glu"
    if glu:
        if a.shape != "small":
            raise SystemExit("--block glu uses --shape small")
        inp, spec = glu_inputs(a.B, a.res, a.bias, True, a.seed), glu_spec(a.res, a.bias)
    else:
        ns = argparse.Namespace(shape=a.shape, B=a.B, res=a.res, cross=a.cross, seed=a.seed)
        inp, spec = build(ns)
    inp["shape"] = a.shape
    base = {"block": a.block, "shape": a.shape, "B": a.B, "res": a.res, "cross": a.cross, "lnc": lnc}
    if glu:
        base["glu_split"] = glu_split(inp["x"].shape[1], spec.dim, spec.halves[1].hidden, lnc)
    rows = []

    def gen_call(v):
        if not glu:
            return variant_call(v, inp, spec)
        plan = glu_plan_for(spec, inp, "split" if v == "gen" else "all", lnc)
        return block_gen_fm, glu_gen_args(inp), {"spec": spec, "plan": plan}, plan

    def emit(row):
        row = {**base, **row}
        if "as_expected_code" in row:
            row["as_expected"] = row["result"] == "FAILED" and row.pop("as_expected_code")
        elif "expect" in row:
            row["as_expected"] = (row["result"] == "OK") == (row["expect"] == "OK") and (
                row["expect"] == "OK" or row.get("code") == "NCC_IXLB034")
        rows.append(row)
        print("RESULT " + json.dumps(row), flush=True)

    for v in a.variants.split(","):
        if v in ("gen", "gen_all", "ref"):
            if glu and v == "ref":
                raise SystemExit("--block glu has no ref variant")
            k, args, kw, plan = gen_call(v)
            r = _check_one(k, {**args, **kw})
            emit({"variant": v, "barriers": list(plan.barriers) if plan is not None else "all(block.py)",
                  "expect": "OK", **r})
        elif v == "plan" or v.startswith("plan:"):
            # plan: 계획기가 고른 칸. plan:<칸>: 그 칸(예: plan:default는 알려진 실패를 다시 확인한다: 기대 --expect-fail)
            rung = v.split(":", 1)[1] if ":" in v else None
            if glu:
                from nkidnn.spec.planner import PlanInput, plan_block
                sched = plan_block(spec, PlanInput(tokens=SHAPES["small"][4], batch=a.B, lnc=lnc), inp["c_self"], None,
                                   rung=rung)
                if not sched.single_kernel:
                    raise SystemExit(f"--block glu plan expects one generator call, got {sched.describe()}")
                seg = sched.segments[0]
                segs = [("plan_seg0_h01", block_gen_fm, glu_gen_args(inp), {"spec": seg.spec, "plan": seg.plan},
                         seg.plan)]
            else:
                segs, sched = plan_segments(inp, spec, lnc, rung)
            want = "FAILED" if (rung and rung in a.expect_fail.split(",")) else "OK"
            for name, k, args, kw, plan in segs:
                r = _check_one(k, {**args, **kw})
                row = {"variant": f"{v}/{name}", "rung": sched.rung, "barriers": list(plan.barriers),
                       "fallbacks": [list(map(str, f)) for f in sched.fallbacks], "expect": want, **r}
                if want == "FAILED":       # 알려진 SBUF 할당 실패: 코드까지 맞아야 한다
                    row["as_expected_code"] = r.get("code") in ("NCC_EGCA111", "NCC_IBIR229")
                emit(row)
        elif v.startswith("bar"):
            drop = tuple(int(c) for c in v[3:])
            plan = gen_call("gen")[3]
            T = inp["x"].shape[1]
            need = set(split_changes(plan.stages, T, lnc, spec))
            dep = cross_core_dependency(a.B, SHAPES[a.shape][4], lnc)
            # 어텐션 경계(0, 1)는 샘플이 코어에 맞춰 나뉘면 의존이 없다. ffn_glu_fm이 은닉을 나누면(토큰 512 이하) 코어마다
            # 모든 토큰을 읽으므로 그 앞 경계(2)는 늘 의존이 있다
            dep_b = {b: (base.get("glu_split") == "hidden" if (glu and b == 2) else dep) for b in drop}
            expect = "FAILED" if any(b in need and dep_b[b] for b in drop) else "OK"
            root = tempfile.mkdtemp(prefix="nkidnn_mut_")
            src = mutant_src(drop, root)
            cmd = [sys.executable, os.path.abspath(__file__), "barrier-check", "--shape", a.shape, "--B", str(a.B),
                   "--res", a.res, "--cross", a.cross, "--seed", str(a.seed), "--variants", "gen",
                   "--block", a.block] + (["--bias"] if a.bias else [])
            p = subprocess.run(cmd, env=dict(os.environ, NKIDNN_SRC=src), capture_output=True, text=True)
            got = [json.loads(ln[7:]) for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
            if not got:
                emit({"variant": v, "result": "ERROR", "expect": expect, "dropped": list(drop),
                      "msg": (p.stderr or p.stdout)[-600:]})
                continue
            g = got[0]
            emit({"variant": v, "dropped": list(drop), "barriers": [b for b in g["barriers"] if b not in drop],
                  "expect": expect, "dropped_split_change": sorted(need & set(drop)),
                  "cross_core_dependency": {str(b): d for b, d in dep_b.items()},
                  **{k: g[k] for k in ("result", "code", "seconds", "msg") if k in g}})
            import shutil
            shutil.rmtree(root, ignore_errors=True)
        else:
            raise SystemExit(f"unknown variant {v}")
    bad = [r["variant"] for r in rows if not r.get("as_expected", False)]
    print(json.dumps({"summary": {**base, "checked": len(rows), "not_as_expected": bad}}), flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(os.path.expanduser(a.out))), exist_ok=True)
        with open(os.path.expanduser(a.out), "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return 0 if not bad else 1


# ---------------------------------------------------------------- gate형 FFN 블록을 칩에서(nki.execute)

# ---------------------------------------------------------------- 키 마스크(MOSS 꼴 블록, L-T5a)

MOSS_D, MOSS_HEADS, MOSS_DH, MOSS_H = 3072, 24, 128, 8192


def moss_like_spec(key_mask, residual="fp32"):
    """MOSS 결합 블록 꼴: 셀프 어텐션(RMSNorm, q·k RMSNorm, split-half RoPE) + SiTU gate형 FFN, fp32 잔차."""
    return BlockSpec(dim=MOSS_D, residual=residual, halves=(
        AttnHalf(kind="self", heads=MOSS_HEADS, kv_heads=MOSS_HEADS, head_dim=MOSS_DH, norm="rms", norm_eps=EPS,
                 qk_norm="rms", qk_norm_eps=EPS, rope="split_half", qkv_bias=False, out_bias=False,
                 key_mask=key_mask, softmax_scale=None, fused=False),
        FfnHalf(norm="rms", norm_eps=EPS, hidden=MOSS_H, kind="glu", act="situ", act_params=(4.0, 25.0), bias=False)))


def mask_inputs(n_img, bucket, pad, seed=0):
    """채운 실행의 입력(numpy). 토큰 [이미지 n_img | 텍스트 bucket], 끝 pad개가 채움(마스크 0). 채운 토큰의 x와 RoPE
    값도 0이 아닌 값으로 둔다(마스크가 정말 빼는지 보려고)."""
    from nkidnn.kernels.ffn_glu import glu_kernel_args
    rng = np.random.default_rng(seed)
    D, F, dh = MOSS_D, MOSS_HEADS * MOSS_DH, MOSS_DH
    L = n_img + bucket
    x = (rng.standard_normal((D, L)) * 30.0).astype(np.float32)
    ang = rng.uniform(-math.pi, math.pi, size=(L, dh // 2))
    rope = attn_rope_table_fm(np.stack([np.cos(ang), np.sin(ang)]).astype(np.float32))
    sc0, sh0, ga0 = mods(rng, 1, D)
    sa = {"s1p": s1p(sc0), "shift": sh0, "gate": ga0}
    wq, wk, wv, wo = weight(rng, F, D), weight(rng, F, D), weight(rng, F, D), weight(rng, D, F)
    qn = bf_vals(1.0 + 0.2 * rng.standard_normal(dh))
    kn = bf_vals(1.0 + 0.2 * rng.standard_normal(dh))
    sa.update(wq=attn_tile_qk_weight(bf(wq), dh), wk=attn_tile_qk_weight(bf(wk), dh), wv=attn_tile_v_weight_tm(bf(wv)),
              wo=attn_tile_weight(bf(wo)), qn=qn, kn=kn)
    sc, sh, ga = mods(rng, 1, D)
    ga_ = glu_kernel_args(weight(rng, MOSS_H, D), weight(rng, MOSS_H, D), weight(rng, D, MOSS_H))
    ff = {"s1p": s1p(sc), "shift": sh, "gate": ga, "w1": ga_["w_ug_t"], "w2": ga_["w_d_t"]}
    mask = np.ones((1, L), np.float32)
    mask[0, L - pad:] = 0.0
    return {"x": x, "rope": rope, "sa": sa, "ff": ff, "mask": mask, "n_img": n_img, "bucket": bucket, "pad": pad,
            "L": L, "valid": L - pad, "c_self": self_score_max(qn, kn, dh)}


def mask_regarbage(mi, seed=99):
    """채운 토큰의 x와 RoPE 값만 다른 값으로 바꾼 입력(유효 토큰과 마스크는 그대로)."""
    rng = np.random.default_rng(seed)
    out = dict(mi)
    x = mi["x"].copy()
    x[:, mi["valid"]:] = (rng.standard_normal((x.shape[0], mi["L"] - mi["valid"])) * 1000.0).astype(np.float32)
    rope = mi["rope"].copy()
    ang = rng.uniform(-math.pi, math.pi, size=(rope.shape[1], mi["L"] - mi["valid"]))
    rope[0, :, mi["valid"]:] = np.cos(ang)
    rope[1, :, mi["valid"]:] = np.sin(ang)
    out.update(x=x, rope=rope)
    return out


def mask_gen_args(mi, valid_only):
    """block_gen_fm 인자. valid_only면 채운 토큰을 뺀 실행(x, RoPE 앞 valid열, 마스크 없음)."""
    n = mi["valid"] if valid_only else mi["L"]
    a = {"x_T": np.ascontiguousarray(mi["x"][:, :n]), "rope_T": np.ascontiguousarray(mi["rope"][:, :, :n])}
    for k_, v_ in mi["sa"].items():
        a[f"h0_{k_}"] = v_
    for k_, v_ in mi["ff"].items():
        a[f"h1_{k_}"] = v_
    if not valid_only:
        a["key_mask"] = mi["mask"]
    return a


def mask_plan(spec, mi, n_tokens, tail, path, lnc):
    from nkidnn.kernels.block_gen import simple_plan
    c = mi["c_self"] if path == "fast" else None
    return simple_plan(spec, score_max={0: c}, n_tokens=n_tokens, n_cores=lnc, mask_tail=tail)


def mask_manual(mi, mode, front_mask, attn_mask, tail, path):
    """틀린 변형용: 단계 커널을 따로 부르고 마스크를 앞단·어텐션에 골라 넘긴다(채운 실행)."""
    from nkidnn.kernels.attention2 import attention2_fm
    from nkidnn.kernels.attn_proj import attn_back_fm, attn_front_fm
    from nkidnn.kernels.ffn_glu import ffn_glu_fm
    sa, ff = mi["sa"], mi["ff"]
    mt = None if tail == mi["L"] else tail
    mk = {"key_mask": mi["mask"], "mask_tail": mt}
    q, k, v = call(attn_front_fm, mode, dict(x_T=mi["x"], scale1p=sa["s1p"], shift=sa["shift"], wq_t=sa["wq"],
                                             wk_t=sa["wk"], wv_t=sa["wv"], q_norm_w=sa["qn"], k_norm_w=sa["kn"],
                                             rope_T=mi["rope"], **(mk if front_mask else {})),
                   dict(head_dim=MOSS_DH, eps=EPS, norm_eps=EPS, x_norm="rms"))
    c = mi["c_self"] if path == "fast" else None
    o = call(attention2_fm, mode, dict(q_T=q, k_T=k, v=v, **(mk if attn_mask else {})),
             dict(heads=MOSS_HEADS, score_max=c))
    x = call(attn_back_fm, mode, dict(x_T=mi["x"], o_T=o, gate=sa["gate"], wo_t=sa["wo"]), {})
    return call(ffn_glu_fm, mode, dict(x_T=x, scale1p=ff["s1p"], shift=ff["shift"], gate=ff["gate"], w_ug_t=ff["w1"],
                                       w_d_t=ff["w2"]),
                dict(act="situ", act_params=(4.0, 25.0), norm="rms", eps=EPS))


def _valid_diff(y_pad, y_valid, valid):
    a = np.asarray(y_pad)[:, :valid].astype(np.float64)
    b = np.asarray(y_valid).astype(np.float64)
    ra = np.ascontiguousarray(np.asarray(y_pad)[:, :valid]).view(np.uint32)
    rb = np.ascontiguousarray(np.asarray(y_valid)).view(np.uint32)
    return {"bytes_equal": bool(ra.shape == rb.shape and (ra == rb).all()), "n_diff": int((ra != rb).sum()),
            "max_abs": float(np.abs(a - b).max()),
            "rel_l2": float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)),
            "finite": bool(np.isfinite(a).all())}


def mask_neff(a, mi, sp_m, sp_p, lnc):
    """칩 확인을 컴파일(코어 없음, --mode compile)과 실행(코어, --mode neff)으로 나눈다. 구성마다 NEFF 둘(채움 + 마스크,
    유효 토큰만)을 <neff-root>/<path>_{masked,valid}/kernel.neff에 두고, 실행은 nrtpy로 한 번씩 돌려 대조한다."""
    from nkidnn.kernels.block_gen import block_gen_fm
    from nkidnn.spec.barrier import barrier_check
    root = os.path.expanduser(a.neff_root)
    rows, bad = [], []
    for path in a.paths.split(","):
        runs = {"masked": (mask_gen_args(mi, False), sp_m, mask_plan(sp_m, mi, mi["L"], a.bucket, path, lnc)),
                "valid": (mask_gen_args(mi, True), sp_p, mask_plan(sp_p, mi, mi["valid"], 0, path, lnc))}
        if a.mode == "compile":
            for name, (args, spec, plan) in runs.items():
                t0 = time.time()
                barrier_check(block_gen_fm, {**args, "spec": spec, "plan": plan},
                              artifacts_dir=os.path.join(root, f"{path}_{name}"), checker=a.checker)
                print(json.dumps({"compiled": f"{path}_{name}", "checker": a.checker,
                                  "seconds": round(time.time() - t0, 1)}), flush=True)
            continue
        outs = {}
        for name, (args, spec, plan) in runs.items():
            outs[name] = _nrt_run(os.path.join(root, f"{path}_{name}", "kernel.neff"), args)[0]
        # 같은 NEFF(채운 실행)에 채운 토큰의 값만 바꾼 입력: 유효 토큰 출력이 비트까지 같아야 한다
        g_out = _nrt_run(os.path.join(root, f"{path}_masked", "kernel.neff"),
                         mask_gen_args(mask_regarbage(mi), False))[0]
        g = _valid_diff(g_out, np.asarray(outs["masked"])[:, :mi["valid"]], mi["valid"])
        print("RESULT " + json.dumps({"mode": "chip", "path": path, "variant": "pad_garbage", "ok": g["bytes_equal"],
                                      **g}), flush=True)
        if not g["bytes_equal"]:
            bad.append(f"{path}/pad_garbage")
        d = _valid_diff(outs["masked"], outs["valid"], mi["valid"])
        np.savez(os.path.join(root, f"{path}_outputs.npz"), masked=outs["masked"], valid=outs["valid"])
        neq = np.ascontiguousarray(outs["masked"][:, :mi["valid"]]).view(np.uint32) !=             np.ascontiguousarray(outs["valid"]).view(np.uint32)
        cols = np.nonzero(neq.any(0))[0]
        d["diff_cols"] = {"count": int(cols.size), "min": int(cols.min()) if cols.size else None,
                          "max": int(cols.max()) if cols.size else None,
                          "per_512": np.bincount(cols // 512, minlength=-(-mi["valid"] // 512)).tolist()}
        row = {"mode": "chip", "lnc": lnc, "path": path, "variant": "gen", "wrong": False, "n_img": a.n_img,
               "bucket": a.bucket, "pad": a.pad, "tail": a.bucket,
               "ok": d["finite"] and (d["bytes_equal"] if a.strict else d["rel_l2"] < 1e-4), **d}
        rows.append(row)
        if not row["ok"]:
            bad.append(path)
        print("RESULT " + json.dumps(row), flush=True)
    if a.mode == "neff":
        print(json.dumps({"summary": {"mode": "chip", "lnc": lnc, "checked": len(rows), "failed": bad}}), flush=True)
        if a.out:
            os.makedirs(os.path.dirname(os.path.abspath(os.path.expanduser(a.out))), exist_ok=True)
            with open(os.path.expanduser(a.out), "a") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
    return 0 if not bad else 1


def _nrt_decode(info, tensor):
    """nrtpy 출력 텐서 -> numpy(정보의 dtype과 모양으로 바이트를 다시 읽는다. .numpy()는 바이트 배열을 줄 수 있다)."""
    import ml_dtypes
    raw = np.ascontiguousarray(tensor.numpy()).view(np.uint8).reshape(-1)
    dt = str(getattr(info, "dtype", ""))
    if dt == "bfloat16":
        arr = raw.view(np.uint16).view(ml_dtypes.bfloat16)
    elif dt == "float32":
        arr = raw.view(np.float32)
    else:
        raise ValueError(f"unhandled output dtype {dt}")
    return arr.reshape(tuple(info.shape))


def _nrt_run(path, args):
    """NEFF 하나를 nrtpy로 한 번 돌린다 -> 출력 numpy 목록(output_0, output_1, ... 순서). 출력 정보의 사전 순서는
    거꾸로일 수 있어(output_2, output_1, output_0) 이름의 번호로 정렬한다."""
    from nrtpy import NrtpyModel, NrtpyTensor
    m = NrtpyModel.load_from_neff(path)
    feed = {t: NrtpyTensor.from_numpy(np.ascontiguousarray(args[t]), name=t) for t in m.input_tensors_info}
    names = list(m.output_tensors_info.keys())
    out = dict(zip(names, m.allocate_output_tensors()))
    m.benchmark(inputs=feed, outputs=out, warmup_iter=0, benchmark_iter=1, mode="device")
    order = sorted(names, key=lambda n: int(n.rsplit("_", 1)[-1]) if n.rsplit("_", 1)[-1].isdigit() else 0)
    return [_nrt_decode(m.output_tensors_info[n], out[n]) for n in order]


def cmd_mask_stages(a):
    """칩에서 채운 실행과 유효 토큰만 넣은 실행이 어느 단계에서 갈리는지 본다(--mode compile: 단계 NEFF만, 코어 없음 /
    neff: nrtpy로 돌려 대조). 단계마다 두 가지를 본다:
      chain  각 실행을 처음부터 이어 돌린 출력의 유효 열 대조
      local  같은 입력(채운 실행의 그 단계 입력, 유효 토큰만 잘라)으로 그 단계 하나만 돌린 대조(그 단계의 민감도)."""
    import ml_dtypes
    from nkidnn.kernels.attention2 import attention2_fm
    from nkidnn.kernels.attn_proj import attn_back_fm, attn_front_fm
    from nkidnn.spec.barrier import barrier_check
    from nkidnn.kernels.ffn_glu import ffn_glu_fm
    bf16 = ml_dtypes.bfloat16
    mi = mask_inputs(a.n_img, a.bucket, a.pad, a.seed)
    sa, ff = mi["sa"], mi["ff"]
    L, V = mi["L"], mi["valid"]
    F = MOSS_HEADS * MOSS_DH
    root = os.path.expanduser(a.neff_root)
    c = mi["c_self"] if a.paths.split(",")[0] == "fast" else None

    def specs(n, masked):
        mk = {"key_mask": mi["mask"], "mask_tail": a.bucket} if masked else {}
        z = lambda *sh, dt=bf16: np.zeros(sh, dt)       # noqa: E731
        return {
            "front": (attn_front_fm, dict(x_T=np.ascontiguousarray(mi["x"][:, :n]), scale1p=sa["s1p"], shift=sa["shift"],
                                          wq_t=sa["wq"], wk_t=sa["wk"], wv_t=sa["wv"], q_norm_w=sa["qn"],
                                          k_norm_w=sa["kn"], rope_T=np.ascontiguousarray(mi["rope"][:, :, :n]), **mk),
                      dict(head_dim=MOSS_DH, eps=EPS, norm_eps=EPS, x_norm="rms")),
            "attn": (attention2_fm, dict(q_T=z(F, n), k_T=z(F, n), v=z(n, F), **mk),
                     dict(heads=MOSS_HEADS, score_max=c)),
            "back": (attn_back_fm, dict(x_T=z(MOSS_D, n, dt=np.float32), o_T=z(F, n), gate=sa["gate"], wo_t=sa["wo"]), {}),
            "glu": (ffn_glu_fm, dict(x_T=z(MOSS_D, n, dt=np.float32), scale1p=ff["s1p"], shift=ff["shift"],
                                     gate=ff["gate"], w_ug_t=ff["w1"], w_d_t=ff["w2"]),
                    dict(act="situ", act_params=(4.0, 25.0), norm="rms", eps=EPS)),
            # 원인 확인용: 첫 토큰 블록도 나머지 블록과 같은 방법(VectorE로 먼저 더하기)으로 제곱합을 구한다
            "glu_fold": (ffn_glu_fm, dict(x_T=z(MOSS_D, n, dt=np.float32), scale1p=ff["s1p"], shift=ff["shift"],
                                          gate=ff["gate"], w_ug_t=ff["w1"], w_d_t=ff["w2"]),
                         dict(act="situ", act_params=(4.0, 25.0), norm="rms", eps=EPS, ln_first_fold=True)),
        }
    runs = {"masked": specs(L, True), "valid": specs(V, False)}
    tag = "fast" if c is not None else "general"
    if a.mode == "compile":
        for run, st in runs.items():
            for name, (k, args, kw) in st.items():
                if os.path.exists(os.path.join(root, f"{tag}_{run}_{name}", "kernel.neff")):
                    continue
                t0 = time.time()
                barrier_check(k, {**args, **kw}, artifacts_dir=os.path.join(root, f"{tag}_{run}_{name}"), checker=False)
                print(json.dumps({"compiled": f"{tag}_{run}_{name}", "seconds": round(time.time() - t0, 1)}), flush=True)
        return 0

    def run_stage(run, name, inputs):
        k, args, kw = runs[run][name]
        return _nrt_run(os.path.join(root, f"{tag}_{run}_{name}", "kernel.neff"), {**args, **inputs})

    def cmp(xm, xv, axis_tokens=1):
        xm = np.asarray(xm)
        xv = np.asarray(xv)
        sl = xm[:, :V] if axis_tokens == 1 else xm[:V]
        a_, b_ = np.ascontiguousarray(sl), np.ascontiguousarray(xv)
        eq = a_.view(np.uint8) == b_.view(np.uint8)
        ne = (a_.astype(np.float64) != b_.astype(np.float64))
        toks = np.nonzero(ne.any(0 if axis_tokens == 1 else 1))[0]
        return {"bytes_equal": bool(eq.all()), "n_diff": int(ne.sum()), "tokens": toks[:20].tolist(),
                "n_tokens": int(toks.size)}
    rows = {}
    # chain
    qm, km, vm = run_stage("masked", "front", {})
    qv, kv, vv = run_stage("valid", "front", {})
    rows["front_q"], rows["front_k"], rows["front_v"] = cmp(qm, qv), cmp(km, kv), cmp(vm, vv, 0)
    om, = run_stage("masked", "attn", {"q_T": qm, "k_T": km, "v": vm})
    ov, = run_stage("valid", "attn", {"q_T": qv, "k_T": kv, "v": vv})
    rows["attn_chain"] = cmp(om, ov)
    ol, = run_stage("valid", "attn", {"q_T": np.ascontiguousarray(qm[:, :V]), "k_T": np.ascontiguousarray(km[:, :V]),
                                      "v": np.ascontiguousarray(vm[:V])})
    rows["attn_local"] = cmp(om, ol)
    xm, = run_stage("masked", "back", {"x_T": mi["x"], "o_T": om})
    xv, = run_stage("valid", "back", {"x_T": np.ascontiguousarray(mi["x"][:, :V]), "o_T": ov})
    rows["back_chain"] = cmp(xm, xv)
    xl, = run_stage("valid", "back", {"x_T": np.ascontiguousarray(mi["x"][:, :V]), "o_T": np.ascontiguousarray(om[:, :V])})
    rows["back_local"] = cmp(xm, xl)
    ym, = run_stage("masked", "glu", {"x_T": xm})
    yv, = run_stage("valid", "glu", {"x_T": xv})
    rows["glu_chain"] = cmp(ym, yv)
    yl, = run_stage("valid", "glu", {"x_T": np.ascontiguousarray(xm[:, :V])})
    rows["glu_local"] = cmp(ym, yl)
    if os.path.exists(os.path.join(root, f"{tag}_valid_glu_fold", "kernel.neff")):
        fm, = run_stage("masked", "glu_fold", {"x_T": xm})
        fl, = run_stage("valid", "glu_fold", {"x_T": np.ascontiguousarray(xm[:, :V])})
        rows["glu_fold_local"] = cmp(fm, fl)
    for k_, v_ in rows.items():
        print(json.dumps({"path": tag, "stage": k_, **v_}), flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(os.path.expanduser(a.out))), exist_ok=True)
        with open(os.path.expanduser(a.out), "a") as f:
            f.write(json.dumps({"path": tag, "stages": rows}) + "\n")
    return 0


def cmd_mask_check(a):
    """MOSS 꼴 블록(fp32 잔차)에 텍스트 채움을 넣은 실행(key_mask, mask_tail)의 유효 토큰 출력을 채움 없이 유효 토큰만
    넣은 실행과 대조한다. 변형:
      gen      block_gen_fm(마스크) 대 block_gen_fm(유효 토큰만)
      stages   run_stages(마스크) 대 같은 기준
      front_only / attn_only / tail_short: 틀린 변형(앞단만 마스크, 어텐션만 마스크, mask_tail을 한 타일 짧게). 차이가
               커야 한다(검증의 검증)
    --mode sim이면 nki.simulate, chip이면 nki.execute. 결과는 JSON 줄(RESULT)."""
    from nkidnn.kernels.block_gen import block_gen_fm, check_key_mask, run_stages
    lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1"))
    mi = mask_inputs(a.n_img, a.bucket, a.pad, a.seed)
    check_key_mask(mi["mask"], a.bucket)
    sp_m, sp_p = moss_like_spec(True), moss_like_spec(False)
    if a.mode in ("compile", "neff"):
        return mask_neff(a, mi, sp_m, sp_p, lnc)
    rows, bad = [], []
    runner = (lambda k, *p, **kw: nki.simulate(k)(*p, **kw)) if a.mode == "sim" else \
        (lambda k, *p, **kw: nki.execute(k, *p, **kw))
    for path in a.paths.split(","):
        plan_p = mask_plan(sp_p, mi, mi["valid"], 0, path, lnc)
        t0 = time.time()
        y_valid = np.asarray(runner(block_gen_fm, **mask_gen_args(mi, True), spec=sp_p, plan=plan_p))
        t_valid = time.time() - t0
        for v in a.variants.split(","):
            t0 = time.time()
            tail = a.bucket
            if v == "gen":
                y = runner(block_gen_fm, **mask_gen_args(mi, False), spec=sp_m,
                           plan=mask_plan(sp_m, mi, mi["L"], tail, path, lnc))
            elif v == "stages":
                ag = mask_gen_args(mi, False)
                x_, r_, m_ = ag.pop("x_T"), ag.pop("rope_T"), ag.pop("key_mask")
                y = run_stages(x_, sp_m, mask_plan(sp_m, mi, mi["L"], tail, path, lnc), rope_T=r_, key_mask=m_,
                               call=runner, **ag)
            elif v == "pad_garbage":
                # 같은 토큰 수에서 채운 토큰의 값만 바꾼다: 유효 토큰 출력이 비트까지 같아야 한다(채움이 새지 않는다)
                plan_m = mask_plan(sp_m, mi, mi["L"], tail, path, lnc)
                y = runner(block_gen_fm, **mask_gen_args(mask_regarbage(mi), False), spec=sp_m, plan=plan_m)
                y_ref = runner(block_gen_fm, **mask_gen_args(mi, False), spec=sp_m, plan=plan_m)
            elif v == "tail_short":
                tail = a.bucket - 128
                if tail <= 0 or a.pad <= tail:
                    raise SystemExit("tail_short needs bucket > 128 and pad > bucket - 128")
                y = runner(block_gen_fm, **mask_gen_args(mi, False), spec=sp_m,
                           plan=mask_plan(sp_m, mi, mi["L"], tail, path, lnc))
            elif v in ("front_only", "attn_only", "manual"):
                y = mask_manual(mi, "sim" if a.mode == "sim" else "chip", v != "attn_only", v != "front_only", tail,
                                path)
            else:
                raise SystemExit(f"unknown variant {v}")
            if v == "pad_garbage":
                d = _valid_diff(np.asarray(y), np.asarray(y_ref)[:, :mi["valid"]], mi["valid"])
            else:
                d = _valid_diff(np.asarray(y), y_valid, mi["valid"])
            wrong = v in ("front_only", "attn_only", "tail_short")
            # 기준: 채운 토큰 값만 바꾼 실행은 비트 동일. 유효 토큰만 넣은 실행과는 상대 1e-4 이하(시뮬레이터는 numpy
            # 행렬곱의 합 순서가 열 수에 따라 달라 비트 동일이 될 수 없다: 같은 열의 fp32 결과가 N 192와 142에서
            # 18176개 중 297개 달랐다. 칩은 비트 동일을 본다). 틀린 변형은 상대 1e-3 이상이어야 한다.
            if v == "pad_garbage":
                ok = d["bytes_equal"]
            elif wrong:
                ok = d["rel_l2"] > 1e-3
            else:
                ok = d["finite"] and (d["bytes_equal"] if a.mode == "chip" and a.strict else d["rel_l2"] < 1e-4)
            row = {"mode": a.mode, "lnc": lnc, "path": path, "variant": v, "wrong": wrong, "n_img": a.n_img,
                   "bucket": a.bucket, "pad": a.pad, "tail": tail, "ok": ok, **d,
                   "seconds": round(time.time() - t0, 1), "valid_run_seconds": round(t_valid, 1)}
            rows.append(row)
            if not ok:
                bad.append(f"{path}/{v}")
            print("RESULT " + json.dumps(row), flush=True)
    print(json.dumps({"summary": {"mode": a.mode, "lnc": lnc, "checked": len(rows), "failed": bad}}), flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(os.path.expanduser(a.out))), exist_ok=True)
        with open(os.path.expanduser(a.out), "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return 0 if not bad else 1


def cmd_glu_chip(a):
    """셀프 어텐션 + ffn_glu_fm 블록: 생성기(gen, gen_all), 단계 커널 따로(seq), run_stages(stages)를 칩에서 돌려
    바이트를 대조한다. 구성: 토큰 512(은닉 나누기)·1024(토큰 나누기) x bf16·fp32 x bias. 종료 코드 0이면 모두 같다."""
    from nkidnn.kernels.block_gen import block_gen_fm, run_stages
    from nkidnn.kernels.ffn_glu import glu_split
    lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1"))
    ex = lambda k, *p, **kw: nki.execute(k, *p, **kw)   # noqa: E731
    rows, bad = [], []
    for cfg in a.configs.split(","):
        B, res, bias = cfg.split(":")
        B, bias = int(B), bias == "bias"
        spec = glu_spec(res, bias)
        inp = glu_inputs(B, res, bias, True, a.seed)
        T = inp["x"].shape[1]
        ys = {"seq": np.asarray(glu_seq(inp, spec, "chip"))}
        for v, bv in (("gen", "split"), ("gen_all", "all")):
            plan = glu_plan_for(spec, inp, bv, lnc)
            ys[v] = np.asarray(nki.execute(block_gen_fm, **glu_gen_args(inp), spec=spec, plan=plan))
        ag = glu_gen_args(inp)
        xg, rg = ag.pop("x_T"), ag.pop("rope_T")
        ys["stages"] = np.asarray(run_stages(xg, spec, glu_plan_for(spec, inp, "split", lnc), rope_T=rg, call=ex, **ag))
        row = {"B": B, "res": res, "bias": bias, "T": T, "glu_split": glu_split(T, spec.dim, GLU_H, lnc),
               "barriers": list(glu_plan_for(spec, inp, "split", lnc).barriers),
               "sha": {v: hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest()[:16] for v, y in ys.items()},
               "finite": all(bool(np.isfinite(y.astype(np.float32)).all()) for y in ys.values())}
        row["bytes_equal"] = len(set(row["sha"].values())) == 1
        rows.append(row)
        if not (row["bytes_equal"] and row["finite"]):
            bad.append(cfg)
        print(json.dumps(row), flush=True)
    print(json.dumps({"summary": {"lnc": lnc, "configs": len(rows), "failed": bad}}), flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(os.path.expanduser(a.out))), exist_ok=True)
        with open(os.path.expanduser(a.out), "w") as f:
            json.dump(rows, f, indent=1)
    return 0 if not bad else 1


# ---------------------------------------------------------------- 사다리 칸끼리 블록 시간(relaxed 대 split 등)

def _rung_segments(a, lnc, rung):
    ns = argparse.Namespace(shape=a.shape, B=a.B, res=a.res, cross="fused", seed=a.seed)
    inp, spec = build(ns)
    inp["shape"] = a.shape
    segs, sched = plan_segments(inp, spec, lnc, rung)
    return segs, sched


def cmd_compile(a):
    """(코어 없음) 칸마다 계획기 일정의 생성기 구간을 검사기 없이 컴파일만 해 <neff-root>/<칸>_b<B>_<res>/seg<n>/
    kernel.neff로 남긴다(rung-time이 nrtpy로 잰다)."""
    from nkidnn.spec.barrier import barrier_check
    lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1"))
    ok = True
    for rung in a.rungs.split(","):
        segs, sched = _rung_segments(a, lnc, rung)
        for n, (name, k, args, kw, plan) in enumerate(segs):
            d = os.path.join(os.path.expanduser(a.neff_root), f"{rung}_b{a.B}_{a.res}", f"seg{n}")
            t0 = time.time()
            try:
                barrier_check(k, {**args, **kw}, artifacts_dir=d, checker=False)
                r = {"result": "OK"}
            except RuntimeError as e:
                r = {"result": "FAILED", "code": getattr(e, "code", None), "msg": str(e)[:300]}
                ok = False
            print(json.dumps({"rung": sched.rung, "segment": name, "dir": d, "seconds": round(time.time() - t0, 1),
                              "plan": repr(plan)[:300], **r}), flush=True)
    return 0 if ok else 1


def cmd_rung_time(a):
    """칸마다 구간 NEFF들을 같은 입력으로 잰다(nrtpy device). 칸의 블록 시간 = 구간 평균 시간의 합(구간 사이의 호출
    전환 비용은 빠진다: 호출당 약 30 µs, CLAUDE.md "배치 1 통과의 시간 구성"). 라운드마다 칸 순서를 바꿔 번갈아 잰다."""
    from nrtpy import NrtpyModel, NrtpyTensor
    lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1"))
    rungs = a.rungs.split(",")
    models = {}
    for rung in rungs:
        segs, sched = _rung_segments(a, lnc, rung)
        lst = []
        for n, (name, k, args, kw, plan) in enumerate(segs):
            path = os.path.join(os.path.expanduser(a.neff_root), f"{rung}_b{a.B}_{a.res}", f"seg{n}", "kernel.neff")
            m = NrtpyModel.load_from_neff(path)
            feed = {t: NrtpyTensor.from_numpy(np.ascontiguousarray(args[t]), name=t) for t in m.input_tensors_info}
            lst.append((name, m, feed))
        models[rung] = lst
    rows = {r: [] for r in rungs}
    summ = {"condition": {"shape": a.shape, "B": a.B, "res": a.res, "rounds": a.rounds, "iters": a.iters,
                          "cores": os.environ.get("NEURON_RT_VISIBLE_CORES"), "thermal_before": _thermal()}}
    for rd in range(a.rounds):
        for rung in (rungs if rd % 2 == 0 else rungs[::-1]):
            segs = []
            for name, m, feed in models[rung]:
                st = m.benchmark(inputs=feed, warmup_iter=a.warmup, benchmark_iter=a.iters, mode="device")
                segs.append({"segment": name, "mean_ms": round(st.mean_ms, 4), "min_ms": round(st.min_ms, 4)})
            tot = round(sum(s["mean_ms"] for s in segs), 4)
            rows[rung].append({"round": rd, "block_ms": tot, "segments": segs})
            print(json.dumps({"round": rd, "rung": rung, "block_ms": tot}), flush=True)
    for rung in rungs:
        v = sorted(x["block_ms"] for x in rows[rung])
        summ[rung] = {"median_block_ms": v[len(v) // 2], "min_block_ms": v[0], "segments": len(models[rung]),
                      "rounds": rows[rung]}
    if len(rungs) == 2:
        a0, b0 = summ[rungs[0]]["median_block_ms"], summ[rungs[1]]["median_block_ms"]
        summ[f"diff_pct_{rungs[1]}_vs_{rungs[0]}"] = round(100 * (b0 - a0) / a0, 3)
    summ["thermal_after"] = _thermal()
    print(json.dumps({k: (v if not isinstance(v, dict) or "rounds" not in v else
                          {kk: vv for kk, vv in v.items() if kk != "rounds"}) for k, v in summ.items()}, indent=1))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(os.path.expanduser(a.out))), exist_ok=True)
        with open(os.path.expanduser(a.out), "w") as f:
            json.dump(summ, f, indent=1)
    return 0


def _thermal():
    base = "/sys/devices/virtual/neuron_device/neuron0"
    out = {}
    for rel in ("stats/hardware/temperature", "stats/hardware/power/utilization"):
        try:
            with open(os.path.join(base, rel)) as f:
                out[rel.split("/")[-1]] = f.read().strip()
        except OSError:
            pass
    return out


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--shape", choices=sorted(SHAPES), default="small")
    r.add_argument("--B", type=int, default=1)
    r.add_argument("--res", choices=["bf16", "fp32"], default="bf16")
    r.add_argument("--cross", choices=["fused", "unfused"], default="fused")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", default=None)
    r.add_argument("--mode", choices=["sim", "chip", "eager"], required=True,
                   help="chip: nki.execute(NEFF가 --art에 남는다). eager: neuron 텐서로 직접 호출(실행기 경로)")
    r.add_argument("--variant", choices=["ref", "gen", "gen_all", "seq"], required=True)
    r.add_argument("--art", default=None)
    r.add_argument("--halves", default=",".join(ROLES), help="gen의 절반 부분집합(예: sa / ca,ff). 원인 찾기용")
    r.add_argument("--attn", default="a2", choices=["a2", "fm"], help="ref의 셀프 어텐션 커널")
    t = sub.add_parser("time")
    t.add_argument("--shape", choices=sorted(SHAPES), default="anima")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", default=None)
    t.add_argument("--neff-root", required=True, help="<변형>_b<B>_<res>/kernel.neff가 있는 폴더")
    t.add_argument("--configs", default="1:bf16,1:fp32,2:bf16,2:fp32")
    t.add_argument("--variants", default="ref,gen")
    t.add_argument("--rounds", type=int, default=5)
    t.add_argument("--iters", type=int, default=20)
    t.add_argument("--warmup", type=int, default=5)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--expect-differ", action="store_true")
    g = sub.add_parser("sim-gate")
    g.add_argument("--shape", choices=sorted(SHAPES), default="small")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", default=None)
    b = sub.add_parser("barrier-check")
    b.add_argument("--shape", choices=sorted(SHAPES), default="anima")
    b.add_argument("--B", type=int, default=1)
    b.add_argument("--res", choices=["bf16", "fp32"], default="bf16")
    b.add_argument("--cross", choices=["fused", "unfused"], default="fused")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--variants", default="gen,gen_all,ref,plan,bar0,bar1,bar01",
                   help="gen, gen_all, ref, plan(계획기 일정의 구간마다), bar<경계 번호들>(장벽을 뺀 변이, 예: bar0, bar01)")
    b.add_argument("--out", default=None, help="결과 JSON 줄을 덧붙일 파일")
    b.add_argument("--expect-fail", default="", help="plan:<칸>에서 SBUF 할당 실패를 기대하는 칸들(예: default)")
    b.add_argument("--block", choices=["anima", "glu"], default="anima",
                   help="glu: 셀프 어텐션 + gate형 FFN(ffn_glu_fm) 작은 블록(--shape small)")
    b.add_argument("--bias", action="store_true", help="--block glu: gate형 FFN bias")
    cp = sub.add_parser("compile")
    cp.add_argument("--shape", choices=sorted(SHAPES), default="anima")
    cp.add_argument("--B", type=int, default=2)
    cp.add_argument("--res", choices=["bf16", "fp32"], default="bf16")
    cp.add_argument("--seed", type=int, default=0)
    cp.add_argument("--rungs", default="relaxed,split")
    cp.add_argument("--neff-root", required=True)
    mk = sub.add_parser("mask-check")
    mk.add_argument("--mode", choices=["sim", "chip", "compile", "neff"], default="sim",
                    help="compile: NEFF만 만든다(코어 없음), neff: 만든 NEFF를 nrtpy로 돌려 대조(코어)")
    mk.add_argument("--neff-root", default="~/nkidnn/out/link/l_t5/mask_neff")
    mk.add_argument("--checker", action="store_true", help="compile 때 코어 장벽 검사기도 켠다")
    mk.add_argument("--n-img", type=int, default=256)
    mk.add_argument("--bucket", type=int, default=128)
    mk.add_argument("--pad", type=int, default=50)
    mk.add_argument("--paths", default="fast,general")
    mk.add_argument("--variants", default="gen,stages,pad_garbage,front_only,attn_only")
    mk.add_argument("--strict", action="store_true", help="chip: 유효 토큰만 넣은 실행과 비트 동일을 요구")
    mk.add_argument("--stages", action="store_true", help="단계별로 어디서 갈리는지(compile/neff 모드)")
    mk.add_argument("--seed", type=int, default=0)
    mk.add_argument("--out", default=None)
    gc = sub.add_parser("glu-chip")
    gc.add_argument("--configs", default="1:bf16:nobias,2:bf16:nobias,1:fp32:bias,2:fp32:bias")
    gc.add_argument("--seed", type=int, default=0)
    gc.add_argument("--out", default=None)
    rt = sub.add_parser("rung-time")
    rt.add_argument("--shape", choices=sorted(SHAPES), default="anima")
    rt.add_argument("--B", type=int, default=2)
    rt.add_argument("--res", choices=["bf16", "fp32"], default="bf16")
    rt.add_argument("--seed", type=int, default=0)
    rt.add_argument("--rungs", default="relaxed,split")
    rt.add_argument("--neff-root", required=True)
    rt.add_argument("--rounds", type=int, default=6)
    rt.add_argument("--iters", type=int, default=20)
    rt.add_argument("--warmup", type=int, default=5)
    rt.add_argument("--out", default=None)
    hg = sub.add_parser("hg-check")
    hg.add_argument("--what", choices=["gen", "stages", "compare"], required=True)
    hg.add_argument("--groups", type=int, default=1)
    hg.add_argument("--reverse", action="store_true", help="틀린 변형: 묶음 출력을 거꾸로 잇는다")
    hg.add_argument("--n-img", type=int, default=4096)
    hg.add_argument("--bucket", type=int, default=128)
    hg.add_argument("--pad", type=int, default=50)
    hg.add_argument("--path", choices=["fast", "general"], default="fast")
    hg.add_argument("--seed", type=int, default=0)
    hg.add_argument("--out-dir", required=True)
    dch = sub.add_parser("dispatch-chip")
    dch.add_argument("--res", choices=["bf16", "fp32"], default="bf16")
    dch.add_argument("--rounds", type=int, default=6)
    dch.add_argument("--calls", type=int, default=6)
    dch.add_argument("--seed", type=int, default=0)
    dch.add_argument("--out", default=None)
    dch.add_argument("--profile", type=int, default=0, help="N이면 block_gen_fm 호출 N번을 cProfile로 보고 상위 함수를 찍는다")
    dch.add_argument("--signature", action="store_true",
                     help="커널 함수에 __signature__를 달기 전후를 번갈아 잰다(cmd_dispatch_sig)")
    a = p.parse_args()
    if a.cmd == "hg-check":
        return cmd_hg_check(a)
    if a.cmd == "dispatch-chip":
        if a.signature:
            return cmd_dispatch_sig(a)
        return cmd_dispatch_profile(a) if a.profile else cmd_dispatch_chip(a)
    if a.cmd == "run":
        if not a.out:
            p.error("run needs --out")
        return cmd_run(a)
    if a.cmd == "compare":
        return cmd_compare(a)
    if a.cmd == "sim-gate":
        return cmd_sim_gate(a)
    if a.cmd == "barrier-check":
        return cmd_barrier_check(a)
    if a.cmd == "compile":
        return cmd_compile(a)
    if a.cmd == "rung-time":
        return cmd_rung_time(a)
    if a.cmd == "glu-chip":
        return cmd_glu_chip(a)
    if a.cmd == "mask-check":
        return cmd_mask_stages(a) if a.stages else cmd_mask_check(a)
    return cmd_time(a)


if __name__ == "__main__":
    sys.exit(main())
