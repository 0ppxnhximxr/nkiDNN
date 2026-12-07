"""gdn_chunk_fm(nkidnn/kernels/gdn.py) 검증. 기준은 fp64 토큰별 점화식(gdn_recurrent_np)이다.

    # WSL(시뮬레이터 전용 가상환경, torch 없음)
    bash scripts/sim.sh scripts/remote/gdn_check.py emul
    NEURON_LOGICAL_NC_CONFIG=2 bash scripts/sim.sh scripts/remote/gdn_check.py sim --cases all
    NEURON_LOGICAL_NC_CONFIG=2 bash scripts/sim.sh scripts/remote/gdn_check.py wrong
    # 인스턴스(칩, 잠금 래퍼 안에서)
    bash ~/nkidnn/remote/run.sh ~/nkidnn/te/remote/gdn_check.py chip --S 4096 --real --nkilib --out <폴더>

emul  커널과 같은 계산 순서의 NumPy 판(fp32)을 fp64 점화식과 비교한다(식 확인).
sim   시뮬레이터 결과를 fp64 점화식, fp32 NumPy 판과 비교한다.
wrong 커널 소스를 일부러 고친 변형(청크 사이 상태 감쇠 누락, causal 마스크 열기, head 공유 방향 등)을 시뮬레이터로
      돌려 검사가 걸러내는지 본다.
fsim·fwrong·fchip  앞뒤 단계까지 한 커널(gdn_fused_fm)을 시뮬레이터·틀린 변형·칩으로.
guards 인자로 줄 수 있는 값에서 조용히 틀린 결과가 나오지 않는지(T-T6 리뷰 권고 1, 2): 코어당 묶음이 하나인 구성
      (LNC 1이면 Hk 1·Hv 2, LNC 2면 Hk 1·Hv 4, D 128, L 512, hg 2)을 depth 8·12·16으로 돌린다. 고친 커널은 통과해야
      하고, 예전 간격(max(1, 23 // depth))은 순서 확인이 assert로 멈춰야 하며, 순서 확인까지 끈 예전 커널은 리뷰의
      재현(깊이 12 이상에서 틀린 출력)을 보인다. 그리고 d_k ≠ d_v 입력(d_k 64·Hk 4, d_v 128·Hv 4)을 두 커널이 assert로
      거부하는지.
chip  nki.execute로 칩에서 돌린다(<out>/gdn_S<L>/kernel.neff가 남는다). --nkilib이면 같은 입력으로 nkilib gdn_cte도
      돌려(<out>/cte_S<L>/) fp64 대비 오차를 나란히 적는다. --real이면 te_gdn_gap.py capture가 저장한 실제 층 0 입력.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for cand in (os.environ.get("NKIDNN_SRC", ""), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "src")):
    if cand and os.path.isdir(os.path.join(os.path.expanduser(cand), "nkidnn")):
        sys.path.insert(0, os.path.abspath(os.path.expanduser(cand)))
        break

import nki  # noqa: E402

from nkidnn.kernels import gdn as gk  # noqa: E402

# (Hk, Hv, D, L, 입력 종류)
CASES = {
    "small": (2, 4, 128, 384, "rand"),
    "d64": (2, 4, 64, 256, "rand"),
    "rep4": (1, 4, 128, 256, "rand"),       # v head 넷이 k head 하나
    "rep1": (4, 4, 128, 256, "rand"),       # head 공유 없음
    "strong": (2, 4, 128, 384, "strong"),   # 청크 안 누적 log 감쇠가 -1000 아래로
    "nodecay": (2, 4, 128, 384, "nodecay"),  # g = 0, β = 1(T의 조건이 가장 나쁘다)
    "pad": (2, 4, 128, 384, "pad"),         # 끝 100토큰이 중립 패딩(q = k = v = 0, g = 0, β = 0)
    "long": (2, 4, 128, 1024, "rand"),
    "grp2": (2, 8, 128, 384, "rand"),       # LNC 2에서 코어당 v head 4 = 묶음 둘(hg 2): 묶음 사이 엇갈림
}
# guards: 코어당 묶음이 하나인 구성(NEURON_LOGICAL_NC_CONFIG별)
STAG_CASES = {1: ("stag_h2", (1, 2, 128, 512, "rand")), 2: ("stag_h4", (1, 4, 128, 512, "rand"))}


def make_inputs(Hk, Hv, D, L, kind, seed=0):
    rng = np.random.default_rng(seed)

    def l2(x):
        return x / np.sqrt((x * x).sum(0, keepdims=True) + 1e-6)
    q = np.concatenate([l2(rng.standard_normal((D, L))) for _ in range(Hk)])
    k = np.concatenate([l2(rng.standard_normal((D, L))) for _ in range(Hk)])
    v = rng.standard_normal((Hv * D, L))
    a_log = np.log(rng.uniform(1, 16, Hv))
    dt = rng.standard_normal(Hv) * 0.5
    a = rng.standard_normal((Hv, L)) * 1.5
    g = -np.exp(a_log)[:, None] * np.log1p(np.exp(a + dt[:, None]))
    beta = 1 / (1 + np.exp(-rng.standard_normal((Hv, L)) * 1.5))
    if kind == "strong":
        g = -rng.uniform(4, 10, (Hv, L))
    elif kind == "nodecay":
        g = np.zeros((Hv, L))
        beta = np.ones((Hv, L))
    elif kind == "pad":
        n = 100
        q[:, -n:] = 0
        k[:, -n:] = 0
        v[:, -n:] = 0
        g[:, -n:] = 0
        beta[:, -n:] = 0
    f = lambda x: np.ascontiguousarray(x, dtype=np.float32)  # noqa: E731
    return f(q), f(k), f(v), f(g), f(beta)


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def scale_of(D):
    return float(D) ** -0.5


def run_sim(kernel, ins, D, Hk, **kw):
    return np.asarray(nki.simulate(kernel)(*ins, gk.gdn_consts(), n_k_heads=Hk, scale=scale_of(D), **kw))


def cmd_emul(args):
    rows = []
    for name in args.cases:
        Hk, Hv, D, L, kind = CASES[name]
        ins = make_inputs(Hk, Hv, D, L, kind)
        ref = gk.gdn_recurrent_np(*ins, scale=scale_of(D))
        em32 = gk.gdn_chunk_emul(*ins, scale=scale_of(D))
        em64 = gk.gdn_chunk_emul(*ins, scale=scale_of(D), dtype=np.float64)
        r = {"case": name, "emul_fp32": rel(em32, ref), "emul_fp64": rel(em64, ref)}
        rows.append(r)
        print(json.dumps(r), flush=True)
    ok = all(r["emul_fp64"] < 1e-12 and r["emul_fp32"] < 1e-5 for r in rows)
    print("PASS" if ok else "FAIL", flush=True)


def cmd_sim(args):
    rows = []
    for name in args.cases:
        Hk, Hv, D, L, kind = CASES[name]
        ins = make_inputs(Hk, Hv, D, L, kind)
        ref = gk.gdn_recurrent_np(*ins, scale=scale_of(D))
        em32 = gk.gdn_chunk_emul(*ins, scale=scale_of(D))
        t0 = time.time()
        out = run_sim(gk.gdn_chunk_fm, ins, D, Hk, hg=args.hg, depth=args.depth)
        r = {"case": name, "sim_s": round(time.time() - t0, 1), "kernel": rel(out, ref), "emul_fp32": rel(em32, ref),
             "kernel_vs_emul": rel(out, em32), "finite": bool(np.isfinite(out).all())}
        r["pass"] = r["finite"] and r["kernel"] <= 3 * r["emul_fp32"] + 1e-6
        rows.append(r)
        print(json.dumps(r), flush=True)
    print("PASS" if all(r["pass"] for r in rows) else "FAIL", flush=True)


# 커널 소스를 고친 변형: (이름, 바꿀 글귀, 새 글귀, 바꿀 횟수 또는 None = 전부)
MUTANTS = [
    ("no_state_decay", "operand0=ch[\"e_tot\"][0:D, j:j + 1], op1=nl.add", "operand0=1.0, op1=nl.add", 1),
    ("open_causal_mask", "op1=nl.multiply, operand1=UINC)", "op1=nl.multiply, operand1=ONES)", 1),
    ("head_share_mod", "// rep", "% Hk", None),
    ("no_state_output", "operand0=float(scale), op1=nl.multiply, operand1=Ebc[0:D, i, 0:C])",
     "operand0=0.0, op1=nl.multiply, operand1=Ebc[0:D, i, 0:C])", 1),
    ("decay_off_by_one", "stationary=LSTR, moving=Gg.reshape((C, ng * C)))",
     "stationary=UINC, moving=Gg.reshape((C, ng * C)))", 1),
    ("schur_level_missing", "for lvl in range(1, N_LEVELS):\n        mask = _sq",
     "for lvl in range(1, N_LEVELS - 1):\n        mask = _sq", 1),
    ("beta_missing_in_A", "operand0=b_tm[0:C, j:j + 1],\n                                  op1=nl.multiply, "
     "operand1=kk_m[khj[j]])", "operand0=1.0,\n                                  op1=nl.multiply, "
     "operand1=kk_m[khj[j]])", 1),
    ("state_key_decay_wrong", "scale=ch[\"e_suf\"][0:C, j:j + 1])", "scale=ch[\"e_tot\"][0:C, j:j + 1])", 1),
    ("query_state_no_decay", "operand1=Ebc[0:D, i, 0:C])", "operand1=ONES[0:D, 0:C])", 1),
    # 감쇠 부호를 뒤집는다(g -> -g): 커널 대 fp64 점화식 대조에서 걸린다(T-T6 리뷰 권고 3)
    ("decay_sign_flipped", "nisa.dma_copy(dst=g_all, src=self.g[h0:h0 + Hc, 0:L])",
     "nisa.dma_copy(dst=g_all, src=self.g[h0:h0 + Hc, 0:L])\n        nisa.tensor_scalar(dst=g_all, data=g_all, "
     "op0=nl.multiply, operand0=-1.0, engine=nisa.engine.vector)", 1),
    # 청크 출력 DMA를 마지막 묶음 대신 첫 묶음이 낸다: 코어당 묶음이 둘 이상(grp2)일 때만 드러난다(권고 4 나)
    ("end_chunk_by_first_group", "yield from _group(io, k, ch, grp, cst, gi == len(groups) - 1)",
     "yield from _group(io, k, ch, grp, cst, gi == 0)", 1),
]


def mutant_module(old, new, count, name="m", more=()):
    """고친 소스를 임시 파일로 써서 별도 모듈로 불러온다. count = 1이면 글귀가 소스에 정확히 한 번 있어야 한다
    (같은 글귀가 다른 함수에도 있으면 엉뚱한 곳이 바뀐다). more: 더 바꿀 (글귀, 새 글귀) 쌍들(각각 정확히 한 번)."""
    import importlib.util
    import tempfile
    src = open(gk.__file__, encoding="utf-8").read()
    n = src.count(old)
    if n == 0 or (count == 1 and n != 1) or (count is not None and n < count):
        raise RuntimeError(f"mutant snippet not found or not unique ({n}): {old!r}")
    src2 = src.replace(old, new) if count is None else src.replace(old, new, count)
    for o, w in more:
        if src2.count(o) != 1:
            raise RuntimeError(f"mutant snippet not found or not unique ({src2.count(o)}): {o!r}")
        src2 = src2.replace(o, w)
    d = tempfile.mkdtemp(prefix="gdn_mut_")
    path = os.path.join(d, f"gdn_mut_{name}.py")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(src2)
    spec = importlib.util.spec_from_file_location(f"gdn_mut_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def cmd_wrong(args):
    """변형마다 세 입력(보통 감쇠 small, 감쇠 없음 nodecay, 코어당 묶음 둘 grp2)으로 돌린다. 감쇠가 세면 64토큰 넘게
    떨어진 결합이 0에 가까워 마지막 Schur 단 누락 같은 변형이 드러나지 않고, 코어당 묶음이 하나면 묶음 사이의 일이
    시험되지 않으므로, 하나라도 걸러내면 걸러진 것으로 센다."""
    names = ["small", "nodecay", "grp2"] if args.cases == list(CASES) else args.cases
    data = {}
    for name in names:
        Hk, Hv, D, L, kind = CASES[name]
        ins = make_inputs(Hk, Hv, D, L, kind)
        ref = gk.gdn_recurrent_np(*ins, scale=scale_of(D))
        em32 = gk.gdn_chunk_emul(*ins, scale=scale_of(D))
        data[name] = (ins, D, Hk, ref, 3 * rel(em32, ref) + 1e-6)
    caught = []
    base = {name: run_sim(gk.gdn_chunk_fm, ins, D, Hk, hg=args.hg, depth=args.depth)
            for name, (ins, D, Hk, _, _) in data.items()}
    for mname, old, new, cnt in MUTANTS:
        mod = mutant_module(old, new, cnt, mname)
        hit = False
        for name, (ins, D, Hk, ref, thr) in data.items():
            out = run_sim(mod.gdn_chunk_fm, ins, D, Hk, hg=args.hg, depth=args.depth)
            e = rel(out, ref) if np.isfinite(out).all() else float("inf")
            hit = hit or e > thr
            print(json.dumps({"mutant": mname, "case": name, "rel": e, "threshold": thr, "caught": e > thr,
                              "differs_from_kernel": bool(not np.array_equal(out, base[name]))}), flush=True)
        caught.append(hit)
    print(f"caught {sum(caught)}/{len(caught)}", flush=True)


def cmd_guards(args):
    """T-T6 리뷰 권고 1, 2: 인자로 줄 수 있는 값에서 조용히 틀린 결과가 나오지 않는지. 결과는 "통과" 또는 "assert로
    멈춤"이어야 한다(예전 커널을 그대로 돌린 재현 줄은 비교용이다)."""
    lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1"))
    name, (Hk, Hv, D, L, kind) = STAG_CASES[lnc]
    ins = make_inputs(Hk, Hv, D, L, kind)
    ref = gk.gdn_recurrent_np(*ins, scale=scale_of(D))
    thr = 3 * rel(gk.gdn_chunk_emul(*ins, scale=scale_of(D)), ref) + 1e-6
    rows = []

    def attempt(label, kernel, depth, expect):
        try:
            out = run_sim(kernel, ins, D, Hk, hg=2, depth=depth)
            e = rel(out, ref) if np.isfinite(out).all() else float("inf")
            outcome = "pass" if e <= thr else "WRONG"
            msg = ""
        except AssertionError as ex:
            e, outcome, msg = None, "stopped", str(ex)[:160]
        r = {"what": label, "case": name, "lnc": lnc, "depth": depth, "rel": e, "threshold": thr, "outcome": outcome,
             "expected": expect, "ok": outcome == expect, "assert": msg}
        rows.append(r)
        print(json.dumps(r), flush=True)

    old_offset = ("max(min_offset, n_steps // depth)", "max(1, n_steps // depth)")
    m_old = mutant_module(*old_offset, 1, "old_offset")
    m_old_noguard = mutant_module(*old_offset, 1, "old_offset_noguard",
                                  more=[("def _state_order(k, n, grp, what):\n", "def _state_order(k, n, grp, what):\n"
                                         "    return\n")])
    for depth in (8, 12, 16):
        attempt("fixed", gk.gdn_chunk_fm, depth, "pass")
    for depth in (8, 12, 16):
        attempt("old offset + order check", m_old.gdn_chunk_fm, depth, "pass" if depth < 12 else "stopped")
    for depth in (8, 12, 16):     # 리뷰의 재현(고치기 전 커널): 기대값은 재현된 결과다
        attempt("old offset, no order check (before the fix)", m_old_noguard.gdn_chunk_fm, depth,
                "pass" if depth < 12 else "WRONG")
    # d_k != d_v: d_k 64·Hk 4, d_v 128·Hv 4. 예전 커널은 head 크기를 v에서 거꾸로 세어 "k head 2개 × 128"로 계산했다
    rng = np.random.default_rng(1)
    f32 = lambda x: np.ascontiguousarray(x, dtype=np.float32)  # noqa: E731
    Lx = 256
    q, kk = f32(rng.standard_normal((4 * 64, Lx)) * 0.1), f32(rng.standard_normal((4 * 64, Lx)) * 0.1)
    v, g, b = f32(rng.standard_normal((4 * 128, Lx))), f32(-np.ones((4, Lx)) * 0.1), f32(np.full((4, Lx), 0.5))
    for label, fn in (
            ("d_k != d_v, gdn_chunk_fm", lambda: nki.simulate(gk.gdn_chunk_fm)(q, kk, v, g, b, gk.gdn_consts(),
                                                                                 n_k_heads=4)),
            ("d_k != d_v, gdn_fused_fm", lambda: nki.simulate(gk.gdn_fused_fm)(*dkdv_fused_inputs(Lx), gk.gdn_consts(),
                                                                                 n_k_heads=4))):
        try:
            fn()
            outcome, msg = "ran", ""
        except AssertionError as ex:
            outcome, msg = "stopped", str(ex)[:160]
        r = {"what": label, "outcome": outcome, "expected": "stopped", "ok": outcome == "stopped", "assert": msg}
        rows.append(r)
        print(json.dumps(r), flush=True)
    print("PASS" if all(r["ok"] for r in rows) else "FAIL", flush=True)


def dkdv_fused_inputs(L):
    """gdn_fused_fm 입력에서 d_k 64·Hk 4, d_v 128·Hv 4(conv 행 2·4·64 + 4·128)."""
    import ml_dtypes
    bf = ml_dtypes.bfloat16
    rng = np.random.default_rng(2)
    conv = (rng.standard_normal((2 * 4 * 64 + 4 * 128, L)) * 0.5).astype(bf)
    z = rng.standard_normal((4 * 128, L)).astype(bf)
    a = rng.standard_normal((4, L)).astype(bf)
    b = rng.standard_normal((4, L)).astype(bf)
    return (conv, z, a, b, np.ones((1, L), np.float32), np.zeros((4, 1), np.float32), np.zeros((4, 1), np.float32),
            np.ones((128, 1), np.float32))


# --------------------------------------------------------------------------- 앞뒤 단계까지(gdn_fused_fm)


def make_fused_inputs(Hk, Hv, D, L, kind, seed=0, conv_taps=0):
    """conv(q|k|v, bf16), z, a, b(bf16), valid [1, L], a_log·dt_bias [Hv, 1], norm_w [D, 1](bf16 값의 fp32).
    conv_taps > 0이면 conv_w [채널, K](bf16)를 끝에 붙인다(conv는 conv1d 앞 값)."""
    import ml_dtypes
    bf = ml_dtypes.bfloat16
    rng = np.random.default_rng(seed)
    conv = (rng.standard_normal((2 * Hk * D + Hv * D, L)) * 0.5).astype(bf)
    z = rng.standard_normal((Hv * D, L)).astype(bf)
    a = (rng.standard_normal((Hv, L)) * 1.5).astype(bf)
    b = (rng.standard_normal((Hv, L)) * 1.5).astype(bf)
    valid = np.ones((1, L), np.float32)
    if kind == "pad":
        valid[0, -100:] = 0
    elif kind == "strong":
        a = (rng.uniform(4, 8, (Hv, L))).astype(bf)
    a_log = np.log(rng.uniform(1, 16, (Hv, 1))).astype(np.float32)
    if kind == "weak":     # 감쇠가 약하다: exp(a_log) 0.002~0.01, 청크(128토큰)의 누적 log 감쇠가 -1 안팎
        a_log = np.log(rng.uniform(0.002, 0.01, (Hv, 1))).astype(np.float32)
    dt_bias = (rng.standard_normal((Hv, 1)) * 0.5).astype(np.float32)
    norm_w = (1 + rng.standard_normal((D, 1)) * 0.1).astype(bf).astype(np.float32)
    if conv_taps:
        conv_w = (rng.standard_normal((conv.shape[0], conv_taps)) * 0.5).astype(bf)
        return conv, z, a, b, valid, a_log, dt_bias, norm_w, conv_w
    return conv, z, a, b, valid, a_log, dt_bias, norm_w


def bf16_ulps(y, ref):
    """|y - ref|를 ref의 bf16 한 칸(ulp) 단위로. ref = 0이면 bf16 최소 정규수 칸."""
    r = np.abs(np.asarray(ref, np.float64))
    ulp = 2.0 ** (np.floor(np.log2(np.maximum(r, 2.0 ** -126))) - 7)
    return np.abs(np.asarray(y, np.float64) - np.asarray(ref, np.float64)) / ulp


def run_fused_sim(kernel, ins, D, Hk, **kw):
    """ins가 9개면 마지막은 conv_w다."""
    extra = {"conv_w": ins[8]} if len(ins) == 9 else {}
    return np.asarray(nki.simulate(kernel)(*ins[:8], gk.gdn_consts(), n_k_heads=Hk, scale=scale_of(D), **extra, **kw)
                      ).astype(np.float32)


def fused_ref(ins, D):
    extra = {"conv_w": ins[8]} if len(ins) == 9 else {}
    return gk.gdn_fused_ref(*ins[:8], scale=scale_of(D), **extra)


# (Hk, Hv, D, L, 입력 종류[, conv 탭 수])
FCASES = {"fsmall": (2, 4, 128, 384, "rand"), "fpad": (2, 4, 128, 384, "pad"), "fd64": (2, 4, 64, 256, "rand"),
          "fconv": (2, 4, 128, 384, "pad", 4), "fconv_d64": (2, 4, 64, 256, "rand", 4),
          "fstrong": (2, 4, 128, 256, "strong"), "frep4": (1, 4, 128, 256, "rand"),
          "fqwen": (16, 32, 128, 256, "pad"),     # Qwen3.5 head 수(코어당 v head 16, k head 8)
          "fweak": (2, 4, 128, 384, "weak")}      # 감쇠가 약해 청크 안 먼 결합이 크다(Schur 단들이 모두 일한다)


def fused_compare(y, ref):
    """칸 단위 비교는 |ref|가 RMS의 1/64 이상인 원소만 본다. 핵심의 fp32 오차는 벡터 크기에 비례하므로 0 근처
    원소에서는 상대 오차가 커지는 것이 정상이다(그 원소들은 상대 L2에 들어 있다)."""
    if not np.isfinite(y).all():
        return {"rel": float("inf"), "ulp_max": float("inf"), "frac_gt1ulp": 1.0, "finite": False}
    r = np.asarray(ref, np.float64)
    big = np.abs(r) >= np.sqrt((r * r).mean()) / 64
    u = bf16_ulps(np.asarray(y)[big], r[big])
    return {"rel": rel(y, ref), "ulp_max": float(u.max()), "frac_gt1ulp": float((u > 1.0).mean()), "finite": True}


def fused_ok(c):
    return c["finite"] and c["rel"] < 1e-3 and c["ulp_max"] <= 4 and c["frac_gt1ulp"] < 1e-3


def cmd_fsim(args):
    """시뮬레이터 결과 y를 기준(gdn_fused_ref)과 bf16 칸 단위로 비교한다. 기준과 커널은 bf16 반올림 자리(y1, y2, y)가
    같고 그 앞 값이 fp32 오차만큼 달라서, y1에서 갈린 반올림이 y2, y를 거치며 몇 칸까지 번질 수 있다. 칩의 ScalarE
    함수(silu, exp, ln)는 수 ULP~수백 ULP 근사라 시뮬레이터(정확한 함수)보다 반올림이 더 자주 갈린다. 그래서 상대
    L2 1e-3 미만, 최대 4칸, 한 칸을 넘는 원소 비율 1e-3 미만으로 본다. 틀린 변형은 상대 L2가 0.08 이상이었다."""
    names = [n for n in args.cases if n in FCASES] or list(FCASES)
    rows = []
    for name in names:
        Hk, Hv, D, L, kind, *taps = FCASES[name]
        ins = make_fused_inputs(Hk, Hv, D, L, kind, conv_taps=taps[0] if taps else 0)
        ref = fused_ref(ins, D)
        t0 = time.time()
        y = run_fused_sim(gk.gdn_fused_fm, ins, D, Hk, hg=args.hg, depth=args.depth, rstd_mode=args.rstd)
        r = {"case": name, "rstd": args.rstd, "sim_s": round(time.time() - t0, 1), **fused_compare(y, ref)}
        r["pass"] = fused_ok(r)
        rows.append(r)
        print(json.dumps(r), flush=True)
    print("PASS" if all(r["pass"] for r in rows) else "FAIL", flush=True)


# (이름, 바꿀 글귀, 새 글귀, 횟수, 케이스). conv 경로 변형은 conv 케이스로 돌린다.
FMUTANTS = [
    ("no_valid_mask", "operand0=nea, op1=nl.multiply, operand1=val)", "operand0=nea, op1=nl.multiply, operand1=sp)", 1,
     "fpad"),
    ("no_k_l2norm", "data1=raw2[0:D, s0:s0 + w], data2=rn[0:D, 0:w]",
     "data1=raw2[0:D, s0:s0 + w], data2=raw2[0:D, s0:s0 + w]", 1, "fpad"),
    ("no_norm_weight", "op=nl.copy, data=y1[0:D], scale=self.w[0:D, 0:1])", "op=nl.copy, data=y1[0:D], scale=1.0)", 1,
     "fpad"),
    ("gate_without_silu", "nisa.activation(dst=zs[0:D], op=nl.silu, data=za[0:D])",
     "nisa.activation(dst=zs[0:D], op=nl.copy, data=za[0:D])", 1, "fpad"),
    ("rms_mean_not_sum", "_rstd(rs[0:D], ps[0:D, 0:nh * C], 1.0 / D,", "_rstd(rs[0:D], ps[0:D, 0:nh * C], 1.0,", 1,
     "fpad"),
    ("v_head_offset", "_heads_ap(self.conv, (2 * Hk + h0) * D, D, Hc, L, c0, C)",
     "_heads_ap(self.conv, (2 * Hk) * D, D, Hc, L, c0, C)", 1, "fpad"),
    ("conv_taps_reversed", "data=u[0:D, i, j:j + C], op0=nl.multiply,", "data=u[0:D, i, K - 1 - j:K - 1 - j + C], "
     "op0=nl.multiply,", 1, "fconv"),
    ("conv_halo_zero_every_chunk", "        if c0 == 0:\n            nisa.memset(dst=u[0:D, 0:nh, 0:H]",
     "        if True:\n            nisa.memset(dst=u[0:D, 0:nh, 0:H]", 1, "fconv"),
    ("conv_q_weights_from_k", 'self._conv(ckq[0:P, 0:nk, 1, 0:C], uq, self.cw["q"], nk, C)',
     'self._conv(ckq[0:P, 0:nk, 1, 0:C], uq, self.cw["k"], nk, C)', 1, "fconv"),
    ("conv_without_silu", "nisa.activation(dst=va[0:D], op=nl.silu, data=cv[0:D])",
     "nisa.activation(dst=va[0:D], op=nl.copy, data=cv[0:D])", 1, "fconv"),
    # 청크 경계에서 conv 앞자리를 한 토큰 덜 읽는다(가장 먼 탭 자리가 0): 실행기 게이트(1.5 × C16)는 통과하고 이
    # fconv 대조만 잡는다(T-T6 리뷰어 측정 rel 0.065). 그래서 fsim·fchip의 conv 경우는 회귀 필수다(권고 4 다)
    ("conv_halo_one_short", "nisa.dma_copy(dst=u[0:D], src=_heads_ap(self.conv, row0, D, nh, L, c0 - H, C + H))",
     "nisa.memset(dst=u[0:D, 0:nh, 0:1], value=0.0)\n            nisa.dma_copy(dst=u[0:D, 0:nh, 1:C + H], "
     "src=_heads_ap(self.conv, row0, D, nh, L, c0 - H + 1, C + H - 1))", 1, "fconv"),
    # 감쇠 부호를 뒤집는다(-exp(a_log) -> +exp(a_log)): 기준 대조에서 걸린다(권고 3)
    ("decay_sign_flipped_a_log", "nisa.tensor_scalar(dst=nea, data=nea, op0=nl.multiply, operand0=-1.0, "
     "engine=nisa.engine.vector)", "nisa.tensor_scalar(dst=nea, data=nea, op0=nl.multiply, operand0=1.0, "
     "engine=nisa.engine.vector)", 1, "fpad"),
    # Schur 2단 뒤 전치를 건너뛴다(3단이 낡은 T_2를 쓴다): 감쇠가 센 입력(fpad)에서는 3.6e-5로 통과해서(리뷰어 측정)
    # 감쇠가 약한 fweak로 본다(권고 4 가)
    ("schur_transpose_skipped_l2", "        if lvl < N_LEVELS - 1:\n", "        if lvl < N_LEVELS - 1 and lvl != 2:\n",
     1, "fweak"),
]


def cmd_fwrong(args):
    data = {}
    for name in sorted(set(m[4] for m in FMUTANTS)):
        Hk, Hv, D, L, kind, *taps = FCASES[name]
        ins = make_fused_inputs(Hk, Hv, D, L, kind, conv_taps=taps[0] if taps else 0)
        data[name] = (ins, D, Hk, fused_ref(ins, D), run_fused_sim(gk.gdn_fused_fm, ins, D, Hk, hg=args.hg,
                                                                    depth=args.depth))
    caught = []
    for mname, old, new, cnt, case in FMUTANTS:
        mod = mutant_module(old, new, cnt, mname)
        ins, D, Hk, ref, base = data[case]
        y = run_fused_sim(mod.gdn_fused_fm, ins, D, Hk, hg=args.hg, depth=args.depth)
        c = fused_compare(y, ref)
        hit = not fused_ok(c)
        caught.append(hit)
        print(json.dumps({"mutant": mname, "case": case, **{k: c[k] for k in ("rel", "frac_gt1ulp")}, "caught": hit,
                          "differs_from_kernel": bool(not np.array_equal(y, base))}), flush=True)
    print(f"caught {sum(caught)}/{len(caught)}", flush=True)


def cmd_fchip(args):
    """gdn_fused_fm을 칩에서(Qwen3.5 크기: Hk 16, Hv 32, D 128) 무작위 입력으로 돌려 기준과 비교한다.
    NEFF는 <out>/fused_S<L>_<rstd>/kernel.neff에 남는다."""
    D, Hk, Hv, L = 128, 16, 32, args.S
    ins = make_fused_inputs(Hk, Hv, D, L, "pad" if args.pad else "rand", conv_taps=4 if args.conv else 0)
    t0 = time.time()
    ref = fused_ref(ins, D)
    res = {"L": L, "rstd": args.rstd, "pad": bool(args.pad), "conv": bool(args.conv), "ref_s": round(time.time() - t0, 1)}
    d = os.path.join(args.out, f"fused{args.tag}{'_conv' if args.conv else ''}_S{L}_{args.rstd}")
    os.makedirs(d, exist_ok=True)
    os.environ["NKI_ARTIFACTS_DIR"] = d
    t0 = time.time()
    extra = {"conv_w": ins[8]} if args.conv else {}
    y = np.asarray(nki.execute(gk.gdn_fused_fm, *ins[:8], gk.gdn_consts(), n_k_heads=Hk, scale=scale_of(D), hg=args.hg,
                               depth=args.depth, **extra, rstd_mode=args.rstd)).astype(np.float32)
    res["run_s"] = round(time.time() - t0, 1)
    res.update(fused_compare(y, ref))
    res["pass"] = fused_ok(res)
    print(json.dumps(res), flush=True)
    res.update(hg=args.hg, depth=args.depth, tag=args.tag)
    with open(os.path.join(args.out, f"fused{args.tag}{'_conv' if args.conv else ''}_chip_S{L}_{args.rstd}.json"),
              "w") as fh:
        json.dump(res, fh, indent=1)


def load_real(path, L):
    z = np.load(path)
    q, k, v, g, b = (np.asarray(z[n], np.float32) for n in ("q", "k", "v", "g", "b"))
    tm = lambda x: np.ascontiguousarray(x[0, :, :L].transpose(0, 2, 1).reshape(-1, L))  # noqa: E731
    return tm(q), tm(k), tm(v), np.ascontiguousarray(g[0, :, :L]), np.ascontiguousarray(b[0, :, :L])


def cmd_chip(args):
    D, Hk, Hv, L = 128, 16, 32, args.S
    if args.real:
        ins = load_real(args.real_path, L)
    else:
        ins = make_inputs(Hk, Hv, D, L, "rand")
    q_T, k_T, v_T, g, beta = ins
    res = {"L": L, "real": bool(args.real), "g_min": float(g.min())}
    t0 = time.time()
    ref = gk.gdn_recurrent_np(*ins, scale=scale_of(D))
    res["ref_s"] = round(time.time() - t0, 1)
    d = os.path.join(args.out, f"gdn{args.tag}_S{L}{'_real' if args.real else ''}")
    os.makedirs(d, exist_ok=True)
    os.environ["NKI_ARTIFACTS_DIR"] = d
    t0 = time.time()
    out = np.asarray(nki.execute(gk.gdn_chunk_fm, *ins, gk.gdn_consts(), n_k_heads=Hk, scale=scale_of(D), hg=args.hg,
                                 depth=args.depth))
    res["gdn_s"] = round(time.time() - t0, 1)
    res["gdn_rel"] = rel(out, ref)
    res["gdn_finite"] = bool(np.isfinite(out).all())
    if args.nkilib:
        from nkilib.experimental.gdn.gdn_cte import gdn_cte
        from nkilib.experimental.gdn.gdn_cte_utils import build_mask_pack
        tmaj = lambda x, H: np.ascontiguousarray(x.reshape(H, D, L).transpose(0, 2, 1)[None])  # noqa: E731
        d2 = os.path.join(args.out, f"cte_S{L}{'_real' if args.real else ''}")
        os.makedirs(d2, exist_ok=True)
        os.environ["NKI_ARTIFACTS_DIR"] = d2
        mp = np.ascontiguousarray(build_mask_pack(), dtype=np.float32)
        t0 = time.time()
        o2 = nki.execute(gdn_cte, tmaj(q_T, Hk), tmaj(k_T, Hk), tmaj(v_T, Hv), g[None], beta[None],
                         scale=scale_of(D), mask_pack=mp)
        o2 = np.asarray(o2[0] if isinstance(o2, (tuple, list)) else o2)
        res["cte_s"] = round(time.time() - t0, 1)
        o2_T = o2.reshape(Hv, L, D).transpose(0, 2, 1).reshape(Hv * D, L)
        res["cte_rel"] = rel(o2_T, ref)
        res["gdn_vs_cte"] = rel(out, o2_T)
    print(json.dumps(res), flush=True)
    res.update(hg=args.hg, depth=args.depth, tag=args.tag)
    with open(os.path.join(args.out, f"gdn{args.tag}_chip_S{L}{'_real' if args.real else ''}.json"), "w") as fh:
        json.dump(res, fh, indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("emul", "sim", "wrong", "guards", "chip", "fsim", "fwrong", "fchip"))
    p.add_argument("--pad", action="store_true", help="fchip: 끝 100토큰을 채운 토큰으로")
    p.add_argument("--conv", action="store_true", help="fchip: conv1d + SiLU까지 커널에서(conv_w)")
    p.add_argument("--cases", default="all")
    p.add_argument("--hg", type=int, default=2)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--tag", default="", help="chip·fchip: 결과 폴더 이름에 붙인다(변형 비교용)")
    p.add_argument("--rstd", default="lnexp", choices=("lnexp", "gpsimd"))
    p.add_argument("--S", type=int, default=4096)
    p.add_argument("--real", action="store_true")
    p.add_argument("--real-path", default=os.path.expanduser("~/nkidnn/out/te/gap/real_S4096.npz"))
    p.add_argument("--nkilib", action="store_true")
    p.add_argument("--out", default=os.path.expanduser("~/nkidnn/out/te/gdn"))
    args = p.parse_args()
    args.cases = list(CASES) if args.cases == "all" else args.cases.split(",")
    {"emul": cmd_emul, "sim": cmd_sim, "wrong": cmd_wrong, "guards": cmd_guards, "chip": cmd_chip, "fsim": cmd_fsim,
     "fwrong": cmd_fwrong, "fchip": cmd_fchip}[args.mode](args)


if __name__ == "__main__":
    main()
