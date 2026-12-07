"""K1 트랙의 대조 구성 목록: 이름 -> (커널, 위치 인자, 키워드 인자, LNC). NumPy와 ml_dtypes만 쓴다.

같은 이름은 같은 입력(seed 고정)이라 두 소스 트리(고치기 전 / 고친 뒤)를 같은 구성으로 부를 수 있다.
    k1_ir.py       : 추적만 해서 NKI IR(MLIR, 위치 정보 뺌)을 비교한다(시뮬레이터 환경, 칩 없이).
    k1_bytecmp.py  : 칩에서 nki.execute로 돌려 출력 바이트를 비교한다.

이름 꼴
    b:<bench 문제>   nkidnn.bench 드라이버의 문제 기술자(입력, 커널 호출, 틀린 변형을 그대로 쓴다).
    fp8:<구성>       ffn_half_fp8_fm (Anima 폭, 실행기가 쓰는 꼴).
    block:<구성>     블록 연결 커널(nkidnn/kernels/block.py).
목록
    anima           Anima 형상(D=2048, H=8192, head 16, 토큰 4096/8192, context 512)의 모든 커널과 검증 변형
    chip            anima 가운데 칩에서 바이트 대조할 것(실제 구성: 잔차 bf16·fp32, 블록 커널 attn="a2")
    knobs           정규화 조각의 기본값이 아닌 변종(커널 인자)과 동결한 block_tail_fm. IR 비교용
이름 뒤에 +키=값(파이썬 리터럴)을 이어 붙이면 커널 키워드 인자를 더하거나 바꾼다(예: ...+ln_sum_on_pe=True).
    suite:<이름>    bench 묶음 파일의 문제 전부(nkidnn/bench/suites/<이름>.txt)
"""

import math
import os

import numpy as np

ANIMA_BENCH = [
    "ffn:D=2048,H=8192,L=4096,B=1",
    "ffn:D=2048,H=8192,L=4096,B=1,res=fp32,out=fp32",
    "ffn:D=2048,H=8192,L=4096,B=1,out=fp32",
    "ffn:D=2048,H=8192,L=4096,B=2",
    "ffn:D=2048,H=8192,L=4096,B=2,res=fp32,out=fp32",
    "front:D=2048,L=4096,B=1",
    "front:D=2048,L=4096,B=1,res=fp32",
    "front:D=2048,L=4096,B=2",
    "front:D=2048,L=4096,B=1,proj=q",
    "front:D=2048,L=4096,B=1,proj=q,res=fp32",
    "front:D=2048,F=256,L=4096,B=1,proj=v",
    "front:D=2048,F=256,L=4096,B=1,proj=v,res=fp32",
    "back:D=2048,L=4096,B=1",
    "back:D=2048,L=4096,B=1,res=fp32,out=fp32",
    "back:D=2048,L=4096,B=1,out=fp32",
    "back:D=2048,L=4096,B=2",
    "cross:D=2048,N=512,L=4096,B=1",
    "cross:D=2048,N=512,L=4096,B=1,res=fp32,out=fp32",
    "cross:D=2048,N=512,L=4096,B=1,out=fp32",
    "cross:D=2048,N=512,L=4096,B=2",
    "cross:D=2048,N=512,L=4096,B=2,res=fp32,out=fp32",
    "attn:G=16,Tq=4096,kernel=fm",
    "attn:G=16,Tq=4096,kernel=fm,path=general",
    "attn:G=16,Tq=4096,Tk=512,kernel=fm",
    "attn:G=32,Tq=4096,kernel=fm",
    "attn:G=16,Tq=4096,kernel=a2",
]
ANIMA_CUSTOM = ["fp8:plain", "fp8:x32", "fp8:center512", "block:a2", "block:a2:x32", "block:fm", "block:fp8"]

_F = "b:ffn:D=2048,H=8192,L=4096,B=1"
_FR = "b:front:D=2048,L=4096,B=1"
_C = "b:cross:D=2048,N=512,L=4096,B=1"
KNOBS = [
    _F + ",ln_keep_d=0", _F + ",ln_presum=0", _F + ",ln_first_fp32=0", _F + ",x_dma_split=1",
    _F + ",res=fp32,out=fp32,ln_keep_d=0", _F + ",res=fp32,out=fp32,ln_first_fp32=0", _F + ",bias=1,act=silu",
    "b:ffn:D=384,H=1024,L=4173,B=2", "b:ffn:D=384,H=1024,L=4173,B=2,ln_keep_d=0,res=fp32,out=fp32",
    _FR + ",ln_keep_d=0", _FR + ",ln_presum=0", _FR + ",rsqrt_engine=gpsimd", _FR + ",res=fp32,ln_keep_d=0",
    _FR + "+ln_sum_on_pe=True", _FR + "+ln_presum_engine='gpsimd'", _FR + "+psum_ring=True",
    _FR + ",proj=q,first_block=256", "b:front:D=2048,F=256,L=4096,B=1,proj=v,ln_keep_d=0",
    _C + ",keep_d=0", _C + ",ln1_pe=0", _C + ",ln_sum_pe=1", _C + "+ln_rstd='gpsimd'", _C + "+ln_rstd='gpsimd_s'",
    _C + "+ln0_affine='alt'", _C + ",res=fp32,out=fp32+x32_load='norms'", _C + ",res=fp32,out=fp32,keep_d=0",
    _C + "+rms_rstd='gpsimd'", "b:cross:D=2048,N=512,L=4096,B=2,n_hn=1",
    "fp8:plain+ln_keep_d=False", "fp8:plain+ln_presum=False", "fp8:plain+ln_first_fp32=False",
    "fp8:x32+ln_keep_d=False", "fp8:center512+x_dma_split=2",
    "block:tail", "block:tail:last",
]

CHIP = [
    "b:ffn:D=2048,H=8192,L=4096,B=1",
    "b:ffn:D=2048,H=8192,L=4096,B=1,res=fp32,out=fp32",
    "b:front:D=2048,L=4096,B=1",
    "b:front:D=2048,L=4096,B=1,res=fp32",
    "b:front:D=2048,F=256,L=4096,B=1,proj=v",
    "b:front:D=2048,F=256,L=4096,B=1,proj=v,res=fp32",
    "b:back:D=2048,L=4096,B=1",
    "b:back:D=2048,L=4096,B=1,res=fp32,out=fp32",
    "b:cross:D=2048,N=512,L=4096,B=1",
    "b:cross:D=2048,N=512,L=4096,B=1,res=fp32,out=fp32",
    "b:attn:G=16,Tq=4096,kernel=fm",
    "b:attn:G=16,Tq=4096,Tk=512,kernel=fm",
    "fp8:plain",
    "fp8:center512",
    "block:a2",
    "block:a2:x32",
]


def suite_problems(name, root):
    """bench 묶음 파일의 문제(xfail·expect_assert 줄 포함, 주석 뺌)."""
    path = os.path.join(root, "nkidnn", "bench", "suites", f"{name}.txt")
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                out.append(line.split()[0])
    return out


def names(which, root):
    if which == "anima":
        return ["b:" + s for s in ANIMA_BENCH] + ANIMA_CUSTOM
    if which == "chip":
        return list(CHIP)
    if which == "knobs":
        return list(KNOBS)
    if which.startswith("suite:"):
        return ["b:" + s for s in suite_problems(which.split(":", 1)[1], root)]
    return [which]


def _split_kw(name):
    """'<이름>+k=v+k=v' -> (이름, {k: v})."""
    import ast
    parts = name.split("+")
    kw = {}
    for p in parts[1:]:
        k, v = p.split("=", 1)
        kw[k] = ast.literal_eval(v)
    return parts[0], kw


def lnc_of(name):
    base, _ = _split_kw(name)
    if base.startswith("b:"):
        from nkidnn.bench.problem import parse
        return parse(base[2:]).lnc
    return 2


# ----------------------------------------------------------------------------- 구성 만들기

def _bench(problem):
    from nkidnn.bench.drivers._common import apply_wrong
    from nkidnn.bench.problem import driver_module, parse
    p = parse(problem)
    m = driver_module(p.driver)
    rng = np.random.default_rng(p.seed)
    x = m.make_inputs(p, rng)
    call = m.kernel_call(p, x)
    call = apply_wrong(m, p, x, call)
    return call.kernel, list(call.args.values()), dict(call.kw), p.lnc


def _anima_vectors(rng, B, D):
    from nkidnn.bench.drivers._common import mods, s1p
    scale, shift, gate = mods(rng, B, D)
    return s1p(scale), shift, gate


def _fp8(cfg):
    from nkidnn.bench.drivers._common import kernel_residual, residual, weight
    from nkidnn.bench.refs import bf
    from nkidnn.kernels.ffn_fp8 import ffn_fp8_pack_vectors, ffn_fp8_prepare, ffn_half_fp8_fm
    D, H, B, L = 2048, 8192, 1, 4096
    rng = np.random.default_rng(11)
    res = "fp32" if cfg in ("x32", "center512") else "bf16"
    x = residual(rng, B, L, D, "bal", res)
    s1p_, shift, gate = _anima_vectors(rng, B, D)
    w1, w2 = bf(weight(rng, H, D)).astype(np.float32), bf(weight(rng, D, H)).astype(np.float32)
    kw = {}
    if cfg == "center512":
        prep = ffn_fp8_prepare(w1, w2, s1p_, shift, gate, a2_amax=4.0, n_prot1=512, prot_mode="x")
        v = prep["vec"]
        vecs, flags = ffn_fp8_pack_vectors(v["a1_scale"], v["a1_bias"], v["o1_scale"], v["o2_scale"], v["a2_scale"],
                                           o1_bias=(0.1 * rng.standard_normal((B, H))).astype(np.float32),
                                           a2_sub=(0.1 * rng.standard_normal((B, H))).astype(np.float32),
                                           o2_bias=(0.1 * rng.standard_normal((B, D))).astype(np.float32))
        kw.update(prep["kw"])
        kw.update(flags)
        kw.update(a2_min=-240.0, sums=True)
    else:
        prep = ffn_fp8_prepare(w1, w2, s1p_, shift, gate, a2_amax=4.0)
        vecs = prep["vecs"]
        kw.update(prep["kw"])
    args = [kernel_residual(x, res), prep["w1q"].view(np.uint8), prep["w2q"].view(np.uint8), vecs]
    return ffn_half_fp8_fm, args, kw, 2


def _block(cfg):
    """Anima 블록 하나(B=1, 토큰 4096, context 512). 입력은 bench 드라이버와 같은 분포."""
    from nkidnn.bench.drivers._common import kernel_residual, residual, unit_rows, weight
    from nkidnn.bench.refs import bf, bf_vals, r16
    from nkidnn.kernels.attention import qk_norm_score_bound
    from nkidnn.kernels.attn_proj import (attn_rope_table_fm, attn_tile_qk_weight, attn_tile_v_weight_tm,
                                          attn_tile_weight)
    from nkidnn.kernels.block import dit_block_fm, dit_block_fused_fm, dit_block_fused_fp8_fm
    from nkidnn.kernels.cross_half import cross_score_bias, cross_tile_weight
    from nkidnn.kernels.ffn import ffn_tile_weight
    from nkidnn.kernels.ffn_fp8 import ffn_fp8_prepare
    parts = cfg.split(":")
    kind = parts[0]
    res = "fp32" if "x32" in parts[1:] else "bf16"
    if kind == "tail":
        return _block_tail("last" in parts[1:])
    D, H, B, L, N, dh = 2048, 8192, 1, 4096, 512, 128
    heads = B * D // dh
    rng = np.random.default_rng(7)
    x = residual(rng, B, L, D, "bal", res)
    sa = _anima_vectors(rng, B, D)
    ca = _anima_vectors(rng, B, D)
    ff = _anima_vectors(rng, B, D)
    w = {n: weight(rng, D, D) for n in ("sa_wq", "sa_wk", "sa_wv", "sa_wo", "ca_wq", "ca_wo")}
    w1, w2 = weight(rng, H, D), weight(rng, D, H)
    qn, kn, cqn = (bf_vals(1.0 + 0.2 * rng.standard_normal(dh)) for _ in range(3))
    ang = rng.uniform(-math.pi, math.pi, size=(L, dh // 2))
    rope_T = attn_rope_table_fm(np.stack([np.cos(ang), np.sin(ang)]).astype(np.float32))
    k = r16(unit_rows(rng, (B, D // dh, N, dh), 1.0))
    v = r16(rng.standard_normal((B, D // dh, N, dh)))
    k_T = bf(np.ascontiguousarray(k.transpose(0, 1, 3, 2).reshape(B * D, N)))
    v_t = bf(np.ascontiguousarray(v.transpose(2, 0, 1, 3).reshape(N, B * D)))
    c_self = qk_norm_score_bound(qn, kn, dh, rope_split_half=True)
    c_cross = (1.0 / math.sqrt(dh)) * dh * float(np.abs(cqn).max()) * (1 + 2.0 ** -8) ** 2
    x_T = kernel_residual(x, res)
    self_args = [x_T, *sa, attn_tile_qk_weight(bf(w["sa_wq"]), dh), attn_tile_qk_weight(bf(w["sa_wk"]), dh),
                 attn_tile_v_weight_tm(bf(w["sa_wv"])), qn, kn, rope_T, attn_tile_weight(bf(w["sa_wo"]))]
    if kind == "fm":
        args = self_args + [*ca, attn_tile_qk_weight(bf(w["ca_wq"]), dh), cqn, k_T, v_t,
                            attn_tile_weight(bf(w["ca_wo"])), *ff, ffn_tile_weight(bf(w1)), ffn_tile_weight(bf(w2))]
        kw = dict(heads=heads, head_dim=dh, self_score_max=c_self, cross_score_max=c_cross)
        return dit_block_fm, args, kw, 2
    cross = [*ca, cross_tile_weight(bf(w["ca_wq"])), cqn, cross_tile_weight(bf(w["ca_wo"])), k_T, v_t,
             cross_score_bias(c_cross)]
    if kind == "a2":
        args = self_args + cross + [*ff, ffn_tile_weight(bf(w1)), ffn_tile_weight(bf(w2))]
        kw = dict(heads=heads, head_dim=dh, self_score_max=c_self, attn="a2")
        return dit_block_fused_fm, args, kw, 2
    assert kind == "fp8", cfg
    prep = ffn_fp8_prepare(bf(w1).astype(np.float32), bf(w2).astype(np.float32), *ff, a2_amax=4.0)
    args = self_args + cross + [prep["w1q"].view(np.uint8), prep["w2q"].view(np.uint8), prep["vecs"]]
    kw = dict(heads=heads, head_dim=dh, self_score_max=c_self, attn="a2", batch=B)
    return dit_block_fused_fp8_fm, args, kw, 2


def _block_tail(last):
    """동결한 block_tail_fm(Anima 크기, B=1). K1이 고친 모듈(attn_proj, cross_half의 _rstd)을 가져다 쓰므로 IR을 본다."""
    from nkidnn.bench.drivers._common import residual, unit_rows, weight
    from nkidnn.bench.refs import bf, bf_vals, r16
    from nkidnn.kernels.attn_proj import (attn_rope_table_fm, attn_tile_qk_weight, attn_tile_v_weight_tm,
                                          attn_tile_weight)
    from nkidnn.kernels.block_tail import block_tail_fm
    from nkidnn.kernels.cross_half import cross_score_bias, cross_tile_weight
    from nkidnn.kernels.ffn import ffn_tile_weight
    D, H, B, L, N, dh = 2048, 8192, 1, 4096, 512, 128
    rng = np.random.default_rng(5)
    x = residual(rng, B, L, D, "bal", "bf16")
    o_sa = bf(r16(rng.standard_normal((B * D, L))))
    _, _, sa_gate = _anima_vectors(rng, B, D)
    ca = _anima_vectors(rng, B, D)
    ff = _anima_vectors(rng, B, D)
    nx = _anima_vectors(rng, B, D)
    w = {n: weight(rng, D, D) for n in ("sa_wo", "ca_wq", "ca_wo", "nx_wq", "nx_wk", "nx_wv")}
    w1, w2 = weight(rng, H, D), weight(rng, D, H)
    cqn, qn, kn = (bf_vals(1.0 + 0.2 * rng.standard_normal(dh)) for _ in range(3))
    k = r16(unit_rows(rng, (B, D // dh, N, dh), 1.0))
    v = r16(rng.standard_normal((B, D // dh, N, dh)))
    k_T = bf(np.ascontiguousarray(k.transpose(0, 1, 3, 2).reshape(B * D, N)))
    v_t = bf(np.ascontiguousarray(v.transpose(2, 0, 1, 3).reshape(N, B * D)))
    c_cross = (1.0 / math.sqrt(dh)) * dh * float(np.abs(cqn).max()) * (1 + 2.0 ** -8) ** 2
    args = [bf(np.ascontiguousarray(x.reshape(B * L, D).T)), o_sa, sa_gate, attn_tile_weight(bf(w["sa_wo"])),
            *ca, cross_tile_weight(bf(w["ca_wq"])), cqn, cross_tile_weight(bf(w["ca_wo"])), k_T, v_t,
            cross_score_bias(c_cross), *ff, ffn_tile_weight(bf(w1)), ffn_tile_weight(bf(w2))]
    kw = dict(head_dim=dh)
    if not last:
        ang = rng.uniform(-math.pi, math.pi, size=(L, dh // 2))
        kw.update(nx_s1p=nx[0], nx_shift=nx[1], nx_wq=attn_tile_qk_weight(bf(w["nx_wq"]), dh),
                  nx_wk=attn_tile_qk_weight(bf(w["nx_wk"]), dh), nx_wv=attn_tile_v_weight_tm(bf(w["nx_wv"])),
                  nx_qn=qn, nx_kn=kn,
                  rope_T=attn_rope_table_fm(np.stack([np.cos(ang), np.sin(ang)]).astype(np.float32)))
    return block_tail_fm, args, kw, 2


def build(name):
    """-> (커널, 위치 인자 목록, 키워드 인자, LNC)."""
    base, extra = _split_kw(name)
    if base.startswith("b:"):
        r = _bench(base[2:])
    elif base.startswith("fp8:"):
        r = _fp8(base.split(":", 1)[1])
    elif base.startswith("block:"):
        r = _block(base.split(":", 1)[1])
    else:
        raise ValueError(f"unknown case {name!r}")
    r[2].update(extra)
    return r
