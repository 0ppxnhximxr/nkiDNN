"""Scalar Engine 활성 함수 표와 gate형 FFN 활성(SiTU, SwiGLU)의 명령 비용·정확도를 칩에서 잰다(K3-T1).

인스턴스에서 실행한다. 칩을 쓰는 단계는 잠금 래퍼(corerun.sh)로 부른다.

    # 1) 커널 컴파일과 NEFF 남기기(group 하나 = 커널 하나). 값은 의미 없고 명령 순서만 본다.
    corerun.sh 3 bash ~/nkidnn/remote/run.sh act_table_probe.py compile --group pairs_psum --out <dir>
    # 2) 정확도: g, u를 고르게 뽑은 [128, 512] fp32에서 칩 결과를 NumPy fp64와 비교한다.
    corerun.sh 3 bash ~/nkidnn/remote/run.sh act_table_probe.py acc --out <dir>
    # 3) 시간(조용한 칩): 폴더마다 nrtpy device 시간과 프로파일(NTFF), 온도·스로틀 sysfs를 남긴다.
    corerun.sh --perf 3 bash ~/nkidnn/remote/run.sh act_table_probe.py bench <dir> [<dir> ...] --profile
    # 4) 분석(칩 안 씀): NTFF를 parquet로 적재하고 case별 표 교체 수, 명령 간격, 표 이름을 뽑는다.
    bash ~/nkidnn/remote/run.sh act_table_probe.py analyze <dir>

WSL 시뮬레이터에서는 acc만 돈다(--sim): scripts/sim.sh scripts/remote/act_table_probe.py acc --sim --out <dir>

group 커널의 구조(attention2_ubench.py 방식): 같은 엔진의 case들을 차례로 이어 붙인다. Scalar Engine case는
PSUM(행렬곱 결과) 또는 SBUF의 [128, 512] fp32를 읽어 bf16(또는 fp32) ring 칸에 쓴다. 프로파일에서 활성 명령을
case별 명령 수로 나누고, 그 구간 안의 ACT_TABLE_LOAD를 센다. Vector Engine case는 Scalar Engine case가 다
끝난 뒤에 돌게 의존성 하나로 묶어 두 엔진이 SBUF·PSUM을 동시에 쓰지 않게 한다. 앞뒤 정리 명령은 GpSimd에 둔다.

case 종류:
  solo_<f>       f를 n번
  seq_<a>_<b>    a를 n번, 이어서 b를 n번(경계에서 표 교체가 한 번 생기는지)
  alt_<a>_<b>    a, b를 번갈아 n번씩(표가 다르면 안쪽 교체가 2n-1번)
  <합성>         gate형 FFN 한 은닉 타일의 Scalar Engine 명령 묶음을 타일 수만큼(situ_a/b/c, swiglu_*)
  lnexp_<합성>   정규화 rstd를 ScalarE ln·exp로 구할 때(토큰 블록마다 ln, exp 뒤에 은닉 타일 8개)
"""

import argparse
import contextlib
import glob
import itertools
import json
import os
import subprocess
import sys
import time

import numpy as np

P = 128
N = 512

# 표 탐침에 쓰는 함수(플랜 K3-T1). 라벨 -> (nl 이름, scale 배수)
OPS = {
    "exp": ("exp", 1.0),
    "tanh": ("tanh", 1.0),
    "sigmoid": ("sigmoid", 1.0),
    "silu": ("silu", 1.0),
    "gelu": ("gelu", 1.0),
    "ln": ("log", 1.0),
    "copy": ("copy", 1.0),
    "square": ("square", 1.0),
    "situ4": ("situ4", 1.0),
    "tanh_q": ("tanh", 0.25),      # tanh(g/4)
    "tanh_h": ("tanh", 0.5),       # tanh(g/2): sigmoid(g) = 1/2 + tanh(g/2)/2
    "tanh_u": ("tanh", 1.0 / 25.0),  # tanh(u/25)
}
FUNCS = ("exp", "tanh", "sigmoid", "silu", "gelu", "ln", "copy", "square")
NREP = 8          # solo, seq, alt의 반복 수
TILES = 16        # 합성 case의 은닉 타일 수


def _case(name, ops, src="psum", out="bf16", engine="Scalar"):
    return {"name": name, "engine": engine, "src": src, "out": out, "ops": list(ops), "n": len(ops)}


def pairs_cases(src):
    cs = [_case(f"solo_{f}", [f] * NREP, src) for f in FUNCS]
    for a, b in itertools.combinations(FUNCS, 2):
        cs.append(_case(f"seq_{a}_{b}", [a] * NREP + [b] * NREP, src))
        cs.append(_case(f"alt_{a}_{b}", [a, b] * NREP, src))
    return cs


SITU_SEQS = {
    "situ_a": ["tanh_q", "sigmoid", "tanh_u"],       # 4tanh(g/4)·σ(g)·25tanh(u/25) 직접
    "situ_b": ["tanh_q", "tanh_h", "tanh_u"],        # σ(g) = (1 + tanh(g/2))/2
    "situ_c": ["situ4", "tanh_u"],                   # situ4(g) = 4tanh(g/4)σ(g) 한 명령
    "swiglu_silu": ["silu"],                         # silu(g)·u
    "swiglu_sig": ["sigmoid"],                       # g·σ(g)·u (곱은 VectorE)
}

VEC_CASES = (
    # 이름, 종류, 반복 수
    ("dve_stt_f32_f32_bf16", 16),     # (a·25)·b, a·b fp32 SBUF -> bf16
    ("dve_stt_f32_f32_f32", 16),      # 같은데 fp32 출력
    ("dve_stt_psum_f32_bf16", 16),    # (u_psum·1)·silu(g)_sbuf -> bf16 (SwiGLU 곱)
    ("dve_tt_bf16_psum_bf16", 16),    # tensor_tensor: bf16 SBUF × fp32 PSUM -> bf16
    ("dve_tt_f32_f32_bf16", 16),      # tensor_tensor: fp32 SBUF × fp32 SBUF -> bf16
    ("dve_ts_f32_f32", 16),           # tensor_scalar: 0.5·t + 0.5 (σ를 tanh로 만들 때)
)


def situ_cases():
    cs = [_case("solo_situ4", ["situ4"] * NREP), _case("solo_situ4_sbuf", ["situ4"] * NREP, "sbuf")]
    for b in ("tanh", "sigmoid", "silu", "exp", "gelu", "ln", "copy", "square"):
        cs.append(_case(f"seq_situ4_{b}", ["situ4"] * NREP + [b] * NREP))
        cs.append(_case(f"alt_situ4_{b}", ["situ4", b] * NREP))
    for name, seq in SITU_SEQS.items():
        cs.append(_case(name, seq * TILES))
    for name in ("situ_a", "situ_c", "swiglu_silu"):
        blk = ["ln", "exp"] + SITU_SEQS[name] * 8
        cs.append(_case(f"lnexp_{name}", blk * 2))
    for f in ("tanh_q", "sigmoid", "situ4", "silu"):
        cs.append(_case(f"solo_{f}_f32out", [f] * NREP, out="f32"))
    for name, n in VEC_CASES:
        cs.append(_case(name, [name] * n, engine="Vector"))
    return cs


GROUPS = {
    "pairs_psum": lambda: pairs_cases("psum"),
    "pairs_sbuf": lambda: pairs_cases("sbuf"),
    "situ": situ_cases,
}


# ----------------------------------------------------------------------------------------------------------------
# 커널
# ----------------------------------------------------------------------------------------------------------------

def _nl_op(name):
    import nki
    import nki.experimental  # noqa: F401  (situ4)
    import nki.language as nl
    if name == "situ4":
        return nki.experimental.situ4
    return getattr(nl, name)


def tprobe(x, group, noreorder):
    """x: [128, 2048] fp32(양수). 출력은 결과가 지워지지 않게 하려는 것뿐이다."""
    import nki.isa as nisa
    import nki.language as nl

    out = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.shared_hbm)
    x32 = nl.ndarray((P, 2048), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=x32, src=x)
    xb = nl.ndarray((P, 2048), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=xb, src=x32, engine=nisa.engine.gpsimd)
    # PSUM 입력: 양수 bf16 행렬곱(합 약 128)을 bank 4개에. 활성 명령은 scale 1/128로 값을 1 근처에 둔다.
    ps = nl.ndarray((P, 4, N), dtype=nl.float32, buffer=nl.psum)
    for b in range(4):
        nisa.nc_matmul(dst=ps[0:P, b, 0:N], stationary=xb[0:P, b * P:(b + 1) * P], moving=xb[0:P, 1024:1024 + N],
                       accumulate=False)
    ring = nl.ndarray((P, 8, N), dtype=nl.bfloat16, buffer=nl.sbuf)
    ring32 = nl.ndarray((P, 4, N), dtype=nl.float32, buffer=nl.sbuf)
    vring = nl.ndarray((P, 8, N), dtype=nl.bfloat16, buffer=nl.sbuf)
    vring32 = nl.ndarray((P, 4, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ring, value=0.0, engine=nisa.engine.gpsimd)
    nisa.memset(dst=ring32, value=0.0, engine=nisa.engine.gpsimd)
    nisa.memset(dst=vring, value=0.0, engine=nisa.engine.gpsimd)
    nisa.memset(dst=vring32, value=0.0, engine=nisa.engine.gpsimd)

    cases = GROUPS[group]()
    def ctx():
        # 컴파일러 스케줄러는 서로 독립인 ScalarE 명령을 case 사이로 섞는다(첫 탐침에서 확인). 순서를 고정한다.
        return nl.no_reorder() if noreorder else contextlib.nullcontext()
    k = 0
    last_scalar_slot = None
    with ctx():
        for c in cases:
            if c["engine"] != "Scalar":
                continue
            for lab in c["ops"]:
                name, mult = OPS[lab]
                if c["src"] == "psum":
                    src = ps[0:P, k % 4, 0:N]
                    scale = mult / 128.0
                else:
                    src = x32[0:P, (k % 4) * N:(k % 4 + 1) * N]
                    scale = mult
                if c["out"] == "f32":
                    dst = ring32[0:P, k % 4, 0:N]
                else:
                    dst = ring[0:P, k % 8, 0:N]
                    last_scalar_slot = k % 8
                nisa.activation(dst=dst, op=_nl_op(name), data=src, scale=scale)
                k += 1
    vec = [c for c in cases if c["engine"] == "Vector"]
    if vec:
        # Vector case는 Scalar case가 다 끝난 뒤에(마지막 ScalarE 출력을 읽는 의존성 하나)
        gate = nl.ndarray((P, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
        if last_scalar_slot is None:
            last_scalar_slot = 0
        nisa.tensor_copy(dst=gate, src=ring[0:P, last_scalar_slot, 0:1], engine=nisa.engine.vector)
        nisa.tensor_copy(dst=vring[0:P, 0, 0:1], src=gate, engine=nisa.engine.vector)
        j = 0
        with ctx():
            for c in vec:
                for _ in range(c["n"]):
                    a = x32[0:P, (j % 4) * N:(j % 4 + 1) * N]
                    b = x32[0:P, ((j + 1) % 4) * N:((j + 1) % 4 + 1) * N]
                    ab = xb[0:P, (j % 4) * N:(j % 4 + 1) * N]
                    pp = ps[0:P, j % 4, 0:N]
                    d16 = vring[0:P, j % 8, 0:N]
                    d32 = vring32[0:P, j % 4, 0:N]
                    nm = c["name"]
                    if nm == "dve_stt_f32_f32_bf16":
                        nisa.scalar_tensor_tensor(dst=d16, data=a, op0=nl.multiply, operand0=25.0,
                                                  op1=nl.multiply, operand1=b)
                    elif nm == "dve_stt_f32_f32_f32":
                        nisa.scalar_tensor_tensor(dst=d32, data=a, op0=nl.multiply, operand0=25.0,
                                                  op1=nl.multiply, operand1=b)
                    elif nm == "dve_stt_psum_f32_bf16":
                        nisa.scalar_tensor_tensor(dst=d16, data=pp, op0=nl.multiply, operand0=1.0,
                                                  op1=nl.multiply, operand1=b)
                    elif nm == "dve_tt_bf16_psum_bf16":
                        nisa.tensor_tensor(dst=d16, data1=ab, data2=pp, op=nl.multiply, engine=nisa.engine.vector)
                    elif nm == "dve_tt_f32_f32_bf16":
                        nisa.tensor_tensor(dst=d16, data1=a, data2=b, op=nl.multiply, engine=nisa.engine.vector)
                    elif nm == "dve_ts_f32_f32":
                        nisa.tensor_scalar(dst=d32, data=a, op0=nl.multiply, operand0=0.5, op1=nl.add,
                                           operand1=0.5, engine=nisa.engine.vector)
                    else:
                        raise ValueError(nm)
                    j += 1
    # 정리: ring 칸을 모두 더해 내보낸다(GpSimd. 케이스 엔진의 명령 흐름에 섞이지 않게).
    fin = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=fin, src=ring[0:P, 0, 0:N], engine=nisa.engine.gpsimd)
    for r, nslot in ((ring, 8), (ring32, 4), (vring, 8), (vring32, 4)):
        for s in range(nslot):
            if r is ring and s == 0:
                continue
            nisa.tensor_tensor(dst=fin, data1=fin, data2=r[0:P, s, 0:N], op=nl.add, engine=nisa.engine.gpsimd)
    nisa.dma_copy(dst=out, src=fin)
    return out


# 정확도 커널의 출력 목록(순서 = 출력 축 1)
ACC_OUTS = (
    "g_roundtrip",        # PSUM에 옮긴 g를 ScalarE copy로 되읽음(입력 경로 확인)
    "tanh_q", "sigmoid", "tanh_u", "tanh_h", "situ4", "silu",            # PSUM 입력, fp32 출력
    "situ_a_f32", "situ_b_f32", "situ_c_f32", "swiglu_a_f32", "swiglu_b_f32",
    "situ_a_bf16", "situ_b_bf16", "situ_c_bf16", "swiglu_a_bf16", "swiglu_b_bf16",
    "tanh_q_sbuf", "sigmoid_sbuf", "tanh_u_sbuf", "situ4_sbuf", "silu_sbuf",  # SBUF 입력
)


def acc_kernel(g, u, wrong):
    """g, u: [S, 128, 512] fp32. 출력 [S, len(ACC_OUTS), 128, 512] fp32.

    wrong=True면 tanh(u/25)를 tanh(u/24)로 낸다(검증의 검증: β 25 -> 24가 판정에서 걸려야 한다).
    """
    import nki
    import nki.experimental  # noqa: F401  (situ4)
    import nki.isa as nisa
    import nki.language as nl

    S = g.shape[0]
    K = len(ACC_OUTS)
    out = nl.ndarray((S, K, P, N), dtype=nl.float32, buffer=nl.shared_hbm)
    ub = 1.0 / (24.0 if wrong else 25.0)
    for s in range(S):
        g_sb = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf)
        u_sb = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=g_sb, src=g[s])
        nisa.dma_copy(dst=u_sb, src=u[s])
        g_ps = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.psum)
        u_ps = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.psum)
        nisa.tensor_copy(dst=g_ps, src=g_sb, engine=nisa.engine.vector)
        nisa.tensor_copy(dst=u_ps, src=u_sb, engine=nisa.engine.vector)
        res = nl.ndarray((P, K, N), dtype=nl.float32, buffer=nl.sbuf)

        def act(i, op, data, scale=1.0):
            nisa.activation(dst=res[0:P, i, 0:N], op=op, data=data, scale=scale)

        i = ACC_OUTS.index
        act(i("g_roundtrip"), nl.copy, g_ps)
        act(i("tanh_q"), nl.tanh, g_ps, 0.25)
        act(i("sigmoid"), nl.sigmoid, g_ps)
        act(i("tanh_u"), nl.tanh, u_ps, ub)
        act(i("tanh_h"), nl.tanh, g_ps, 0.5)
        act(i("situ4"), nki.experimental.situ4, g_ps)
        act(i("silu"), nl.silu, g_ps)
        t1 = res[0:P, i("tanh_q"), 0:N]
        sg = res[0:P, i("sigmoid"), 0:N]
        t2 = res[0:P, i("tanh_u"), 0:N]
        t3 = res[0:P, i("tanh_h"), 0:N]
        s4 = res[0:P, i("situ4"), 0:N]
        sl = res[0:P, i("silu"), 0:N]
        tmp = nl.ndarray((P, 2, N), dtype=nl.float32, buffer=nl.sbuf)
        sb = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=sb, data=t3, op0=nl.multiply, operand0=0.5, op1=nl.add, operand1=0.5,
                           engine=nisa.engine.vector)
        o16 = nl.ndarray((P, 5, N), dtype=nl.bfloat16, buffer=nl.sbuf)
        for kind, base in (("f32", None), ("bf16", o16)):
            def dst(name, j):
                if kind == "f32":
                    return res[0:P, i(name + "_f32"), 0:N]
                return base[0:P, j, 0:N]
            # (a) 4tanh(g/4)·σ(g) 다음 25tanh(u/25)
            nisa.scalar_tensor_tensor(dst=tmp[0:P, 0, 0:N], data=t1, op0=nl.multiply, operand0=4.0,
                                      op1=nl.multiply, operand1=sg)
            nisa.scalar_tensor_tensor(dst=dst("situ_a", 0), data=t2, op0=nl.multiply, operand0=25.0,
                                      op1=nl.multiply, operand1=tmp[0:P, 0, 0:N])
            # (b) σ를 tanh로
            nisa.scalar_tensor_tensor(dst=tmp[0:P, 1, 0:N], data=t1, op0=nl.multiply, operand0=4.0,
                                      op1=nl.multiply, operand1=sb)
            nisa.scalar_tensor_tensor(dst=dst("situ_b", 1), data=t2, op0=nl.multiply, operand0=25.0,
                                      op1=nl.multiply, operand1=tmp[0:P, 1, 0:N])
            # (c) situ4 한 명령
            nisa.scalar_tensor_tensor(dst=dst("situ_c", 2), data=t2, op0=nl.multiply, operand0=25.0,
                                      op1=nl.multiply, operand1=s4)
            # SwiGLU (a) silu(g)·u, u는 PSUM에서 바로
            nisa.tensor_tensor(dst=dst("swiglu_a", 3), data1=sl, data2=u_ps, op=nl.multiply,
                               engine=nisa.engine.vector)
            # SwiGLU (b) (g·σ(g))·u
            nisa.tensor_tensor(dst=tmp[0:P, 0, 0:N], data1=g_ps, data2=sg, op=nl.multiply,
                               engine=nisa.engine.vector)
            nisa.tensor_tensor(dst=dst("swiglu_b", 4), data1=tmp[0:P, 0, 0:N], data2=u_ps, op=nl.multiply,
                               engine=nisa.engine.vector)
        for j, name in enumerate(("situ_a", "situ_b", "situ_c", "swiglu_a", "swiglu_b")):
            nisa.tensor_copy(dst=res[0:P, i(name + "_bf16"), 0:N], src=o16[0:P, j, 0:N], engine=nisa.engine.vector)
        act(i("tanh_q_sbuf"), nl.tanh, g_sb, 0.25)
        act(i("sigmoid_sbuf"), nl.sigmoid, g_sb)
        act(i("tanh_u_sbuf"), nl.tanh, u_sb, ub)
        act(i("situ4_sbuf"), nki.experimental.situ4, g_sb)
        act(i("silu_sbuf"), nl.silu, g_sb)
        for kk in range(K):
            nisa.dma_copy(dst=out[s, kk], src=res[0:P, kk, 0:N])
    return out


# ----------------------------------------------------------------------------------------------------------------
# 정확도 기준과 판정
# ----------------------------------------------------------------------------------------------------------------

def _sig(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))   # fp64에서 넘침 없는 꼴


def acc_inputs():
    """세트 0: 플랜의 U(-60, 60). 세트 1: U(-8, 8)(값이 몰리는 곳). g, u는 독립."""
    rng = np.random.default_rng(20261207)
    g = np.stack([rng.uniform(-60, 60, (P, N)), rng.uniform(-8, 8, (P, N))]).astype(np.float32)
    u = np.stack([rng.uniform(-60, 60, (P, N)), rng.uniform(-8, 8, (P, N))]).astype(np.float32)
    return g, u


def refs_fp64(g, u):
    g = g.astype(np.float64)
    u = u.astype(np.float64)
    situ = 4.0 * np.tanh(g / 4.0) * _sig(g) * 25.0 * np.tanh(u / 25.0)
    swiglu = g * _sig(g) * u
    return {
        "g_roundtrip": g, "tanh_q": np.tanh(g / 4), "sigmoid": _sig(g), "tanh_u": np.tanh(u / 25),
        "tanh_h": np.tanh(g / 2), "situ4": 4.0 * np.tanh(g / 4.0) * _sig(g), "silu": g * _sig(g),
        "situ": situ, "swiglu": swiglu,
    }


def bf16_emul(g, u):
    """PyTorch BF16의 연산 순서를 연산 경계마다 bf16 반올림으로 모사한다(입력 g, u도 bf16. 선형층 출력이 bf16).

    SiTU: (4.0 * tanh(gate / 4.0) * sigmoid(gate)) * (25.0 * tanh(hidden / 25.0))  (공식 pipeline_moss_image._situ)
    SwiGLU: silu(gate) * up  (Qwen MLP)
    """
    import ml_dtypes
    bf = ml_dtypes.bfloat16

    def r(x):
        return np.asarray(x, dtype=np.float64).astype(np.float32).astype(bf).astype(np.float64)

    g = r(g)
    u = r(u)
    a = r(np.tanh(r(g / 4.0)))
    a = r(4.0 * a)
    a = r(a * r(_sig(g)))
    b = r(np.tanh(r(u / 25.0)))
    b = r(25.0 * b)
    situ = r(a * b)
    swiglu = r(r(g * _sig(g)) * u)
    return {"situ": situ, "swiglu": swiglu}


def torch_bf16(g, u):
    try:
        import torch
    except ImportError:
        return None
    gt = torch.from_numpy(g).to(torch.bfloat16)
    ut = torch.from_numpy(u).to(torch.bfloat16)
    situ = (4.0 * torch.tanh(gt / 4.0) * torch.sigmoid(gt)) * (25.0 * torch.tanh(ut / 25.0))
    swiglu = torch.nn.functional.silu(gt) * ut
    return {"situ": situ.float().numpy().astype(np.float64), "swiglu": swiglu.float().numpy().astype(np.float64)}


def metrics(y, ref):
    y = np.asarray(y, dtype=np.float64)
    d = y - ref
    rms_ref = float(np.sqrt(np.mean(ref ** 2)))
    sel = np.abs(ref) >= 1e-3 * rms_ref
    rel = np.abs(d[sel]) / np.abs(ref[sel])
    return {
        "finite": bool(np.isfinite(y).all()),
        "rel_l2": float(np.linalg.norm(d) / np.linalg.norm(ref)),
        "max_abs_over_rms": float(np.abs(d).max() / rms_ref),
        "max_rel": float(rel.max()),
        "rms_rel": float(np.sqrt(np.mean(rel ** 2))),
        "excluded_small_frac": float(1.0 - sel.mean()),
    }


def cmd_acc(args):
    os.makedirs(args.out, exist_ok=True)
    import nki
    g, u = acc_inputs()
    t0 = time.time()
    if args.sim:
        y = np.asarray(nki.simulate(nki.jit(acc_kernel))(g, u, args.wrong))
    else:
        os.environ["NKI_ARTIFACTS_DIR"] = os.path.join(args.out, "neff")
        y = np.asarray(nki.execute(nki.jit(acc_kernel), g, u, args.wrong))
    elapsed = time.time() - t0
    np.save(os.path.join(args.out, "acc_out.npy"), y)
    report = {"mode": "sim" if args.sim else "chip", "wrong": args.wrong, "seconds": round(elapsed, 1),
              "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG"), "target": os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE"),
              "sets": []}
    names = ("U(-60,60)", "U(-8,8)")
    for s in range(g.shape[0]):
        ref = refs_fp64(g[s], u[s])
        emul = bf16_emul(g[s], u[s])
        tb = torch_bf16(g[s], u[s])
        rows = {}
        for k, name in enumerate(ACC_OUTS):
            base = name.replace("_sbuf", "").replace("_f32", "").replace("_bf16", "")
            key = {"situ_a": "situ", "situ_b": "situ", "situ_c": "situ", "swiglu_a": "swiglu",
                   "swiglu_b": "swiglu"}.get(base, base)
            rows[name] = metrics(y[s, k], ref[key])
        bf = {"emul_situ": metrics(emul["situ"], ref["situ"]), "emul_swiglu": metrics(emul["swiglu"], ref["swiglu"])}
        if tb is not None:
            bf["torch_situ"] = metrics(tb["situ"], ref["situ"])
            bf["torch_swiglu"] = metrics(tb["swiglu"], ref["swiglu"])
        ratio = {}
        for name in ("situ_a_bf16", "situ_b_bf16", "situ_c_bf16", "swiglu_a_bf16", "swiglu_b_bf16"):
            fam = "situ" if name.startswith("situ") else "swiglu"
            ratio[name] = rows[name]["rel_l2"] / bf[f"emul_{fam}"]["rel_l2"]
            if tb is not None:
                ratio[name + "_vs_torch"] = rows[name]["rel_l2"] / bf[f"torch_{fam}"]["rel_l2"]
        report["sets"].append({"set": names[s], "chip": rows, "bf16": bf, "ratio_to_bf16": ratio})
    txt = json.dumps(report, indent=1)
    with open(os.path.join(args.out, "acc.json"), "w") as f:
        f.write(txt)
    # 사람이 읽을 표
    for st in report["sets"]:
        print(f"== {st['set']}")
        print(f"{'output':16s} {'rel_l2':>10s} {'max_rel':>10s} {'rms_rel':>10s} {'maxabs/rms':>10s} {'excl':>6s}")
        for name, m in st["chip"].items():
            print(f"{name:16s} {m['rel_l2']:10.3e} {m['max_rel']:10.3e} {m['rms_rel']:10.3e} "
                  f"{m['max_abs_over_rms']:10.3e} {m['excluded_small_frac']:6.3f}{'' if m['finite'] else ' NONFINITE'}")
        for name, m in st["bf16"].items():
            print(f"{'bf16 ' + name:16s} {m['rel_l2']:10.3e} {m['max_rel']:10.3e} {m['rms_rel']:10.3e} "
                  f"{m['max_abs_over_rms']:10.3e}")
        print("ratio to bf16:", json.dumps({k: round(v, 3) for k, v in st["ratio_to_bf16"].items()}))
    # 판정: bf16 출력 꼴이 1.5 × BF16 모사 이하(틀린 변형이면 FAIL이어야 한다)
    worst = max(v for st in report["sets"] for k, v in st["ratio_to_bf16"].items() if not k.endswith("_vs_torch"))
    verdict = "PASS" if worst <= 1.5 else "FAIL"
    print(f"VERDICT {verdict} worst_ratio={worst:.3f} wrong={args.wrong}")
    return 0


# ----------------------------------------------------------------------------------------------------------------
# 컴파일, 시간, 분석
# ----------------------------------------------------------------------------------------------------------------

def cmd_compile(args):
    import nki
    os.makedirs(args.out, exist_ok=True)
    os.environ["NKI_ARTIFACTS_DIR"] = args.out
    for stale in glob.glob(os.path.join(args.out, "*.neff")):
        os.remove(stale)
    rng = np.random.default_rng(0)
    x = rng.uniform(0.5, 1.5, (P, 2048)).astype(np.float32)
    cases = GROUPS[args.group]()
    t0 = time.time()
    noreorder = not args.allow_reorder
    y = nki.execute(nki.jit(tprobe), x, args.group, noreorder)
    meta = {"kind": "act_probe", "group": args.group, "no_reorder": noreorder, "cases": cases,
            "compile_s": round(time.time() - t0, 1), "out_finite": bool(np.isfinite(np.asarray(y)).all()),
            "gflop": 0.0}
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k != "cases"}))
    print("neff:", glob.glob(os.path.join(args.out, "*.neff")))
    return 0


SYSFS = "/sys/devices/virtual/neuron_device/neuron0"


def _read(path, tries=3):
    for _ in range(tries):
        try:
            with open(path) as f:
                return f.read().strip()
        except OSError:
            time.sleep(0.05)
    return None


def chip_state():
    st = {"t": time.time()}
    t = _read(f"{SYSFS}/stats/hardware/temperature")
    st["temperature"] = t.split() if t else None
    try:
        with open(f"{SYSFS}/stats/hardware/power/utilization") as f:
            st["power_util"] = f.read().strip()
    except OSError:
        st["power_util"] = None
    thr = {}
    for path in sorted(glob.glob(f"{SYSFS}/neuron_core*/stats/hardware/ham_throttle/throttle")):
        core = path.split("neuron_core")[1].split("/")[0]
        v = _read(path)
        # 첫 줄의 "mean=.../255"만 남긴다(물리 코어별. 쉴 때 128/255)
        thr[core] = v.split()[1] if v and len(v.split()) > 1 else v
    st["ham_throttle"] = thr
    return st


def cmd_bench(args):
    """폴더마다 kbench.py(nrtpy device)를 돌린다. --perf 잠금 안에서 한 번에 부르도록 여러 폴더를 받는다."""
    kb = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kbench.py")
    for rnd in range(args.rounds):
        for d in args.dirs:
            _bench_one(kb, os.path.expanduser(d), args, rnd)
    return 0


def _bench_one(kb, d, args, rnd):
    meta = json.load(open(os.path.join(d, "meta.json")))
    neffs = sorted(glob.glob(os.path.join(d, "*.neff")))
    if not neffs:
        print(f"== {d}: no neff")
        return
    cmd = [sys.executable, kb, neffs[0], "--cores", "2", "--iters", str(args.iters)]
    if meta.get("gflop"):
        cmd += ["--gflop", str(meta["gflop"])]
    prof_on = args.profile and rnd == 0     # 프로파일은 첫 바퀴에서만(NTFF는 덮어쓴다)
    if prof_on:
        cmd += ["--profile"]
    before = chip_state()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    after = chip_state()
    text = proc.stdout
    start = text.find("{")
    try:
        res = json.loads(text[start:]) if start >= 0 else {"error": text[-2000:] + proc.stderr[-2000:]}
    except json.JSONDecodeError:
        res = {"error": text[-2000:] + proc.stderr[-2000:]}
    rec = {"dir": d, "round": rnd, "profile": prof_on, "kbench": res, "before": before, "after": after,
           "visible_cores": os.environ.get("NEURON_RT_VISIBLE_CORES")}
    with open(os.path.join(d, "bench.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    prof = res.get("profile", {}) if isinstance(res, dict) else {}
    keep = {k.split(".")[-1]: (round(v, 3) if isinstance(v, float) else v) for k, v in prof.items()
            if any(w in k for w in ("mfu_estimated_percent", "tensor_engine_active_time_percent",
                                    "scalar_engine_active_time_percent", "vector_engine_active_time_percent",
                                    "gpsimd_engine_active_time_percent", "throttl"))}
    print(f"== r{rnd} {os.path.basename(d.rstrip('/'))} device_ms min {res.get('device_ms_min')} mean "
          f"{res.get('device_ms_mean')} pct_of_peak {res.get('pct_of_peak')} {json.dumps(keep)}")
    print(f"   temp {before['temperature']} -> {after['temperature']} power {before['power_util']} -> "
          f"{after['power_util']} ham_throttle(after) {after['ham_throttle']}")
    if "error" in res:
        print("   error:", res["error"][-1500:])


def _load(d, table):
    import pandas as pd
    files = sorted(glob.glob(f"{d}/{table}_*.parquet")) or sorted(glob.glob(f"{d}/{table}.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def ingest(d):
    data = os.path.join(d, "prof")
    name = "act_" + os.path.basename(d.rstrip("/"))
    pq = os.path.join(data, "profiles", "global", name + "@latest")
    if not glob.glob(os.path.join(pq, "Instruction*.parquet")):
        neff = sorted(glob.glob(os.path.join(d, "*.neff")))[0]
        ntff = os.path.join(d, "profile.ntff")
        subprocess.run(["neuron-explorer", "view", "-n", neff, "-s", ntff, "--data-path", data, "--display-name", name,
                        "--ingest-only"], check=True, capture_output=True, text=True)
    return pq


def throttle_summary(pq):
    """프로파일의 Throttle 표(스로틀 구간이 있을 때만 생긴다)를 요약한다."""
    files = glob.glob(f"{pq}/Throttle*.parquet")
    if not files:
        return {"throttle_table": "absent (no throttle interval in the profiled run)"}
    th = _load(pq, "Throttle")
    out = {"rows": int(len(th))}
    if "type" in th.columns and "duration" in th.columns:
        out["duration_by_type"] = {str(k): float(v) for k, v in th.groupby("type").duration.sum().items()}
    return out


def cmd_analyze(args):
    import pandas as pd
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    d = os.path.expanduser(args.dir)
    meta = json.load(open(os.path.join(d, "meta.json")))
    pq = ingest(d)
    inst = _load(pq, "Instruction")
    inst = inst[inst.pcore_idx == 0].sort_values("start_ts").reset_index(drop=True)
    thr = throttle_summary(pq)
    print("throttle:", json.dumps(thr))
    if meta.get("kind") != "act_probe":
        eng = {}
        span = inst.end_ts.max() - inst.start_ts.min() if "end_ts" in inst else None
        for e, g in inst.groupby(inst.engine.astype(str)):
            eng[e] = {"n": int(len(g)), "busy_ns_sum": float(g.duration_ns.sum())}
        ld = inst[inst.opcode.astype(str).str.contains("TABLE")]
        res = {"dir": d, "kind": meta.get("kind"), "throttle": thr, "span_ns": float(span) if span is not None else None,
               "engines": eng, "act_table_loads": int(len(ld)),
               "tables_loaded": ld.activation_table.astype(str).value_counts().to_dict() if len(ld) else {}}
        print(json.dumps(res, indent=1))
        with open(os.path.join(d, "analysis.json"), "w") as f:
            json.dump(res, f, indent=1, default=str)
        return 0
    cases = meta["cases"]
    at = _load(pq, "ActivationTable")
    print("[ActivationTable] special functions per table (common ones omitted):")
    common = {"identity", "copy", "leaky_relu", "parametric_relu", "relu", "abs", "sign", "memset_zero", "square",
              "is_finite", "derivative_relu", "derivative_leaky_relu", "derivative_identity"}
    for _, r in at.iterrows():
        print(f"   {r['name']:42s} {sorted(set(r['activation_functions']) - common)}")
    sc = inst[inst.engine == "Scalar"].reset_index(drop=True)
    op = sc.opcode.astype(str)
    is_load = op.str.contains("TABLE")
    fn = sc.scalar_activation_fn if "scalar_activation_fn" in sc.columns else pd.Series([None] * len(sc))
    is_act = op.str.startswith("ACT") & ~is_load
    print(f"Scalar instructions: {len(sc)}; opcodes {op.value_counts().to_dict()}")
    loads = sc[is_load]
    acts = sc[is_act].reset_index(drop=True)
    exp_scalar = sum(c["n"] for c in cases if c["engine"] == "Scalar")
    print(f"activation instructions {len(acts)} (expected {exp_scalar}); table loads {len(loads)}; "
          f"load duration ns mean {loads.duration_ns.mean():.1f} median {loads.duration_ns.median():.1f} "
          f"min {loads.duration_ns.min()} max {loads.duration_ns.max()}")
    if "activation_table" in sc.columns:
        print("tables loaded (count):", loads.activation_table.astype(str).value_counts().to_dict())
    rows = []
    i = 0
    label_to_fn = {}
    mismatch = 0
    lt = loads.start_ts.values
    prev_end = None
    for c in cases:
        if c["engine"] != "Scalar":
            continue
        g = acts.iloc[i:i + c["n"]]
        i += c["n"]
        if len(g) < c["n"]:
            rows.append({"case": c["name"], "n": len(g)})
            continue
        for lab, f in zip(c["ops"], g.scalar_activation_fn.astype(str)):
            if lab in label_to_fn and label_to_fn[lab] != f:
                mismatch += 1
            label_to_fn.setdefault(lab, f)
        st = g.start_ts.values
        inner = int(((lt > st[0]) & (lt <= st[-1])).sum())
        entry = int(((lt > (prev_end if prev_end is not None else -1)) & (lt <= st[0])).sum())
        prev_end = st[-1]
        ld = loads[(loads.start_ts > st[0]) & (loads.start_ts <= st[-1])]
        gaps = np.diff(st)
        rows.append({
            "case": c["name"], "src": c["src"], "out": c["out"], "n": len(g), "inner_loads": inner, "entry_load": entry,
            "gap_mean": float((st[-1] - st[0]) / (len(g) - 1)), "gap_p50": float(np.median(gaps)),
            "dur_p50": float(g.duration_ns.median()),
            "load_dur": float(ld.duration_ns.mean()) if len(ld) else None,
            "act_tables": ",".join(sorted(set(g.activation_table.astype(str)))) if "activation_table" in g else "",
            "fns": ",".join(dict.fromkeys(g.scalar_activation_fn.astype(str))),
        })
    df = pd.DataFrame(rows)
    print(f"label -> profile fn: {label_to_fn}; order mismatches: {mismatch}; consumed {i} of {len(acts)}")
    print(df.round(1).to_string())
    # Vector Engine case
    vec = [c for c in cases if c["engine"] == "Vector"]
    vrows = []
    if vec:
        ve = inst[inst.engine == "Vector"].reset_index(drop=True)
        print(f"Vector instructions: {len(ve)}; opcodes {ve.opcode.astype(str).value_counts().to_dict()}")
        ve = ve[ve.opcode.astype(str).isin(["SCALAR_TENSOR_TENSOR", "TENSOR_TENSOR", "TENSOR_SCALAR",
                                            "TENSOR_SCALAR_PTR"])].reset_index(drop=True)
        nv = sum(c["n"] for c in vec)
        print(f"Vector compute instructions {len(ve)} (expected {nv}, the first one is the sync copy if present)")
        ve = ve.iloc[len(ve) - nv:].reset_index(drop=True)
        j = 0
        for c in vec:
            g = ve.iloc[j:j + c["n"]]
            j += c["n"]
            st = g.start_ts.values
            vrows.append({"case": c["name"], "n": len(g), "gap_mean": float((st[-1] - st[0]) / (len(g) - 1)),
                          "gap_p50": float(np.median(np.diff(st))), "dur_p50": float(g.duration_ns.median()),
                          "opcodes": ",".join(sorted(set(g.opcode.astype(str))))})
        print(pd.DataFrame(vrows).round(1).to_string())
    # 표 교체가 어떤 함수 바뀜에서 생겼나(cross_half_act_tables.py 방식)
    seq = sc[is_act | is_load].reset_index(drop=True)
    from collections import Counter
    cnt = Counter()
    prev = None
    for k, r in seq.iterrows():
        if "TABLE" in str(r.opcode):
            nxt = seq.iloc[k + 1].scalar_activation_fn if k + 1 < len(seq) else None
            cnt[(str(prev), str(nxt), str(r.get("activation_table")))] += 1
        else:
            prev = r.scalar_activation_fn
    print("loads by (prev fn, next fn, table):")
    for key, v in cnt.most_common(60):
        print("  ", key, v)
    res = {"dir": d, "group": meta.get("group"), "throttle": thr, "n_acts": len(acts), "expected_acts": exp_scalar,
           "n_loads": int(len(loads)), "load_dur_mean": float(loads.duration_ns.mean()) if len(loads) else None,
           "label_to_fn": label_to_fn, "order_mismatch": mismatch, "cases": rows, "vector_cases": vrows,
           "loads_by_transition": [[list(k), v] for k, v in cnt.most_common()]}
    with open(os.path.join(d, "analysis.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
    if args.pairs:
        pair_table(rows)
    return 0


def pair_table(rows):
    """solo/seq/alt case에서 쌍별 표 교체 여부와 비용을 만든다."""
    by = {r["case"]: r for r in rows if "gap_mean" in r}
    print("[pairs] a b | same_table(alt inner loads) | seq inner | gap a, b | alt gap | switch cost est (ns)")
    for name, r in by.items():
        if not name.startswith("alt_"):
            continue
        a, b = name[4:].split("_", 1) if name.count("_") == 2 else (None, None)
        if a is None:
            continue
        sa, sb_ = by.get(f"solo_{a}"), by.get(f"solo_{b}")
        sq = by.get(f"seq_{a}_{b}")
        ga = sa["gap_mean"] if sa else float("nan")
        gb = sb_["gap_mean"] if sb_ else float("nan")
        cost = r["gap_mean"] - 0.5 * (ga + gb)
        print(f"  {a:8s} {b:8s} | {'same' if r['inner_loads'] == 0 else 'DIFF':4s}({r['inner_loads']:2d}) | "
              f"{sq['inner_loads'] if sq else '-'} | {ga:7.1f} {gb:7.1f} | {r['gap_mean']:7.1f} | "
              f"{cost:7.1f} | load_dur {r['load_dur']}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compile")
    c.add_argument("--group", required=True, choices=sorted(GROUPS))
    c.add_argument("--out", required=True)
    c.add_argument("--allow-reorder", action="store_true",
                   help="case 구간을 nl.no_reorder()로 감싸지 않는다(스케줄러가 case를 섞는다. 비교용)")
    a = sub.add_parser("acc")
    a.add_argument("--out", required=True)
    a.add_argument("--sim", action="store_true")
    a.add_argument("--wrong", action="store_true", help="β_u 25 -> 24 변형(판정에서 FAIL이어야 한다)")
    b = sub.add_parser("bench")
    b.add_argument("dirs", nargs="+")
    b.add_argument("--iters", type=int, default=20)
    b.add_argument("--profile", action="store_true", help="첫 바퀴에서 프로파일(NTFF)도 뜬다")
    b.add_argument("--rounds", type=int, default=1, help="폴더 목록을 이 횟수만큼 번갈아 돈다")
    z = sub.add_parser("analyze")
    z.add_argument("dir")
    z.add_argument("--pairs", action="store_true")
    l = sub.add_parser("list")
    l.add_argument("--group", required=True, choices=sorted(GROUPS))
    args = p.parse_args()
    for k in ("out",):
        if hasattr(args, k) and getattr(args, k):
            setattr(args, k, os.path.expanduser(getattr(args, k)))
    if args.cmd == "list":
        cs = GROUPS[args.group]()
        print(json.dumps([(c["name"], c["engine"], c["n"]) for c in cs]))
        print("scalar instructions", sum(c["n"] for c in cs if c["engine"] == "Scalar"))
        return 0
    return {"compile": cmd_compile, "acc": cmd_acc, "bench": cmd_bench, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
