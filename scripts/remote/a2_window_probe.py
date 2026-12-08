"""attention2_fm 빠른 경로의 창 검사(K2-T7): 점수가 C'를 넘는 입력과 log 분모가 깊은 입력에서 칩이 어디까지 맞는가.

    # WSL 시뮬레이터(작은 꼴: head 2, N 1152)
    wsl.exe -d Ubuntu -- bash -lc "cd /mnt/d/Claude_Project/nkiDNN-wt/k2-attn && OMP_NUM_THREADS=1 \\
        NEURON_LOGICAL_NC_CONFIG=2 NKIDNN_SRC=. bash scripts/sim.sh scripts/remote/a2_window_probe.py --mode sim \\
        --shape small --inputs normal,upP45,upA45,loF-50,mix38"
    # 칩: 칩 잠금 밖에서 NEFF만(compile), 잠금 안에서 그 NEFF를 nrtpy로(device). 변형 넷을 한 번에 돈다.
    NKIDNN_SRC=... bash ~/nkidnn/remote/run.sh a2_window_probe.py --mode compile --shape n4224 --art <폴더>
    NKIDNN_SRC=... bash ~/nkidnn/remote/corerun.sh 1 bash ~/nkidnn/remote/run.sh a2_window_probe.py --mode device \\
        --shape n4224 --art <폴더> --out <jsonl>

꼴(--shape): n4224 = head 24, N 4224(4096 + 128), n4224m = 같은 꼴에 키 마스크(버킷 128, 유효 62, 채운 k·v 0),
n8192 = head 24, N 8192, small = head 2, N 1152(시뮬레이터). 상수 C' = --cprime(기본 42·ln2 = 29.11, K2-T4 채택값).
커널 변형(--variants): base(check 끔), check(check=True, check_over=True: 분모와 위쪽 초과를 같이 받는다),
lo20(score_max = C' - 20: 넘치게 한 틀린 변형), hi40(C' + 40: 밑넘치게 한 틀린 변형). C' 밖의 값도 커널이 ln2 배수로 올린다.

입력(head마다 같은 구조, 결정적 seed). 각 head에 정규 직교 기저 e1, e2, 나머지를 두고
  키: k_j = e2 + 잡음(나머지 방향). 키 j0 하나만 e1 성분 1을 더 갖는다.
  보통 query: 잡음(나머지 방향)만. 점수는 표준편차 약 1.4.
  특수 query(위치는 special_positions: GpSimd가 exp를 맡는 열(512열 unit은 492~511)과 Scalar Engine 열, 마지막 두 unit을 섞는다):
    upP{X}  q = c e1: 키 j0만 점수 C' + X(초과 X), 나머지 0. 분모 약 e^X.
    upA{X}  q = c e2: 모든 키가 점수 C' + X. 분모 = N e^X(분모 쪽 한계 88.72 - ln N를 직접 잰다).
    loF{L}  q = c e2: 모든 키가 같은 점수 L + C' - ln N. log 분모 = L. P = e^(L - ln N)이라 밑넘침이 L 약 -87 + ln N.
    loP{L}  q = c1 e1 + c2 e2: 키 j0가 C' + L, 나머지는 20 낮다. log 분모 약 L. P 최대 = e^L.
    mix38   K2-T4의 블록 38 꼴: 특수 query 절반은 upP44.8, 절반은 loF-30.5.
    vB{V}_{X}  upA{X}에 v의 앞 8 특징을 모든 키에서 V로(분자 = N e^X V: 분자 쪽 한계 88.72 - ln N - ln V).
판정(입력 x 변형): 출력 전체가 유한, 고른 행(특수 query 전부 + 보통 query 48개, head 전부)의 fp64 기준 대비 상대 L2가
BF16 모사(torch CPU flash 꼴)의 1.5배 이하(특수 행만으로도: 1.5배 또는 2^-8 중 큰 값 이하)면 accurate. check 변형은 감시
출력(over, log 분모)이 고른 행 전부에서 유한하고 호스트 계산과 OVER_TOL(1e-3)·LOGDEN_TOL(0.02) 안이면 monitor_ok.
게이트(gate_fail, 하나라도 있으면 종료 코드 1): 약속 안의 입력(log 분모 >= -60, 초과 <= U)인데 출력이 틀림(base·check),
check에서 출력이 맞거나 약속 안인데 감시 출력이 틀림(비유한 포함), check 출력이 base와 바이트로 다름. 약속 밖 입력과 틀린
변형(lo20, hi40)은 깨지는 지점을 재는 기록이라 게이트에 넣지 않는다. 특수 query의 실제 초과·log 분모(bf16로 반올림된
입력으로 호스트가 계산)를 같이 적는다.
"""

import argparse
import json
import math
import os
import sys
import time

import ml_dtypes
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/src")))

import nki  # noqa: E402

from nkidnn.kernels import attention2 as a2mod  # noqa: E402

BF16 = ml_dtypes.bfloat16
LN2 = math.log(2.0)
# check 변형의 감시 출력(over, log 분모) 판정 한계. 고치지 않은 판(커밋 2ab0aa7)의 칩 창 검사 138행에서 over 오차는 모든
# 행에서 0(소수 넷째 자리까지), log 분모 오차는 출력이 맞은 104행에서 최대 0.010이었다(분모는 bf16로 반올림한 P를 fp32로
# 더한 값이라 fp64 정확값과 그만큼 다르다). 한계는 그 값의 두 배 남짓으로 둔다. 비유한 값은 실패다.
OVER_TOL = 1e-3
LOGDEN_TOL = 0.02
SHAPES = {   # 이름: (head, N, 마스크 꼬리, 유효 텍스트)
    "n4224": (24, 4224, None, None),
    "n4224m": (24, 4224, 128, 62),
    "n8192": (24, 8192, None, None),
    "n4096": (24, 4096, None, None),
    "n4352": (24, 4352, None, None),
    "n4608": (24, 4608, None, None),
    "n5120": (24, 5120, None, None),
    "n6144": (24, 6144, None, None),
    "small": (2, 1152, None, None),
    "smallm": (2, 1152, 128, 62),
}
UP_PEAK = [30, 45, 50, 60, 70, 75, 80, 85, 88, 90]
UP_ALL = [30, 45, 60, 70, 75, 78, 79, 80, 81, 82]
LO_FLAT = [-30, -50, -60, -70, -75, -78, -80, -82, -85, -90]
LO_PEAK = [-30, -50, -60, -70, -80, -85, -88, -90]
V_BIG = [(300, 60), (300, 70), (300, 75), (3000, 60), (3000, 70), (3000, 75)]
DEFAULT_INPUTS = (["normal"] + [f"upP{x}" for x in UP_PEAK] + [f"upA{x}" for x in UP_ALL]
                  + [f"loF{x}" for x in LO_FLAT] + [f"loP{x}" for x in LO_PEAK] + ["mix38"]
                  + [f"vB{v}_{x}" for v, x in V_BIG])


def unit_layout(N, qb=512):
    """attention2_fm 기본의 query unit (시작, 너비). N이 qb의 배수가 아니면 unit 수는 그대로 두고 query 128개 묶음을 고르게
    나눈다(q_balance, K2-T8: 4224 = 6 x 512 + 3 x 384)."""
    qb = min(qb, -(-N // 128) * 128)
    nqb = -(-N // qb)
    starts = [b * qb for b in range(nqb)]
    widths = [min(qb, N - x) for x in starts]
    if nqb >= 2 and N % qb != 0 and qb % 128 == 0:
        per, extra = divmod(-(-N // 128), nqb)
        counts = [per + 1] * extra + [per] * (nqb - extra)
        starts = [sum(counts[:b]) * 128 for b in range(nqb)]
        widths = [min(c * 128, N - x) for c, x in zip(counts, starts)]
    return list(zip(starts, widths))


def gp_of(w, gp_cols=20):
    """attention2_fm A2Shape.gp_of: 256열 미만은 0, 512열 미만은 너비에 비례(반올림), 512열은 gp_cols."""
    if w < 256:
        return 0
    return gp_cols if w >= 512 else max(1, (gp_cols * w + 256) // 512)


def special_positions(N, n_valid):
    """특수 query 위치: unit 0·1의 Scalar Engine 열과 GpSimd 열(unit의 마지막 gp_of(너비)열), 마지막 두 unit의 앞·가운데와
    GpSimd 열 처음·끝, 끝."""
    pos = [5, 100, 300, 495, 500, 511, 517, 900, 1020, 1023]
    for u0, w in unit_layout(N)[-2:]:
        pos += [u0 + 3, u0 + w // 2]
        g = gp_of(w)
        if g:
            pos += [u0 + w - g - 1, u0 + w - g, u0 + w - 1]
    pos += [N // 2 + 7, n_valid - 1]
    return sorted({p for p in pos if 0 <= p < n_valid})


def gp_columns(N):
    """GpSimd가 exp를 맡는 query 위치(attention2_fm 기본: gp_cols 20, unit의 마지막 gp_of(너비)열)."""
    cols = set()
    for u0, w in unit_layout(N):
        g = gp_of(w)
        cols.update(range(u0 + w - g, u0 + w))
    return cols


def parse_input(name):
    if name == "normal":
        return ("normal", None)
    if name == "mix38":
        return ("mix38", None)
    if name.startswith("vB"):
        v, x = name[2:].split("_")
        return ("vB", (float(v), float(x)))
    return (name[:3], float(name[3:]))


def make_input(name, G, N, n_valid, cprime, seed=0):
    """q, k, v (bf16 [G, N, 128]), 특수 위치와 종류."""
    dh = 128
    scale = 1.0 / math.sqrt(dh)
    kind, par = parse_input(name)
    lnn = math.log(n_valid)
    spec = special_positions(N, n_valid)
    q = np.empty((G, N, dh), np.float32)
    k = np.empty((G, N, dh), np.float32)
    v = np.empty((G, N, dh), np.float32)
    j0 = 777 % n_valid
    types = {}
    for g in range(G):
        rng = np.random.default_rng(seed * 1000 + g)
        B, _ = np.linalg.qr(rng.standard_normal((dh, dh)))
        e1, e2, rest = B[:, 0], B[:, 1], B[:, 2:]
        sig = 1.2
        kk = (rng.standard_normal((N, dh - 2)) * sig) @ rest.T + e2[None, :]
        kk[j0] += e1
        qq = (rng.standard_normal((N, dh - 2)) * sig) @ rest.T
        vv = rng.standard_normal((N, dh))
        for n, p in enumerate(spec):
            t, x = kind, par
            if kind == "mix38":
                t, x = ("upP", 44.8) if n % 2 == 0 else ("loF", -30.5)
            if kind == "vB":
                t, x = "upA", par[1]
            if t == "normal":
                continue
            if t == "upP":
                qq[p] = (cprime + x) / scale * e1
            elif t == "upA":
                qq[p] = (cprime + x) / scale * e2
            elif t == "loF":
                qq[p] = (x + cprime - lnn) / scale * e2
            elif t == "loP":
                qq[p] = 20.0 / scale * e1 + (x + cprime - 20.0) / scale * e2
            types[p] = f"{t}{x}"
        if kind == "vB":
            vv[:, :8] = par[0]
        if n_valid < N:          # 키 마스크 계약: 채운 토큰의 k·v는 0
            kk[n_valid:] = 0
            vv[n_valid:] = 0
        q[g], k[g], v[g] = qq, kk, vv
    return (q.astype(BF16), k.astype(BF16), v.astype(BF16)), spec, types


def ref_rows(q, k, v, rows, n_valid, scale, cprime):
    """고른 행의 fp64 기준, BF16 모사, 호스트가 계산한 초과(scale·최대 점수 - C')와 log 분모."""
    G = q.shape[0]
    refs, emus, overs, logdens, overs_pad = [], [], [], [], []
    for g in range(G):
        qq = q[g, rows].astype(np.float64)
        kk = k[g, :n_valid].astype(np.float64)
        vv = v[g, :n_valid].astype(np.float64)
        s = qq @ kk.T * scale
        m = s.max(-1, keepdims=True)
        p = np.exp(s - m)
        refs.append((p @ vv) / p.sum(-1, keepdims=True))
        lse = m[:, 0] + np.log(p.sum(-1))
        overs.append(m[:, 0] - cprime)
        overs_pad.append(np.maximum(m[:, 0], 0.0 if n_valid < q.shape[1] else -np.inf) - cprime)
        logdens.append(lse - cprime)
        q32, k32, v32 = (x.astype(np.float32) for x in (q[g, rows], k[g, :n_valid], v[g, :n_valid]))
        s32 = (q32 @ k32.T) * np.float32(scale)
        e = np.exp(s32 - s32.max(-1, keepdims=True))
        den = e.sum(-1, keepdims=True, dtype=np.float32)
        emu = (e.astype(BF16).astype(np.float32) @ v32) / den
        emus.append(emu.astype(BF16).astype(np.float32))
    return (np.stack(refs), np.stack(emus), np.stack(overs), np.stack(logdens), np.stack(overs_pad))


def rel_l2(a, b):
    return float(np.linalg.norm((a - b).ravel()) / max(np.linalg.norm(b.ravel()), 1e-30))


def to_kernel(q, k, v):
    G, N, dh = q.shape
    return (np.ascontiguousarray(q.transpose(0, 2, 1).reshape(G * dh, N)),
            np.ascontiguousarray(k.transpose(0, 2, 1).reshape(G * dh, N)),
            np.ascontiguousarray(v.transpose(1, 0, 2).reshape(N, G * dh)))


def variant_kw(variant, G, cprime, mask, tail):
    kw = dict(heads=G)
    if variant == "lo20":
        kw["score_max"] = cprime - 20.0
    elif variant == "hi40":
        kw["score_max"] = cprime + 40.0
    else:
        kw["score_max"] = cprime
    if variant == "check":
        kw.update(check=True, check_over=True)
    if mask is not None:
        kw.update(key_mask=mask, mask_tail=tail)
    return kw


_MODELS = {}


def run_neff_multi(neff, arrays):
    """출력이 여럿일 수 있는 NEFF 실행: {출력 이름: NumPy 배열}. 적재한 모델은 NEFF마다 한 번만 만든다."""
    from nrtpy import NrtpyModel, NrtpyTensor
    if neff not in _MODELS:
        _MODELS[neff] = NrtpyModel.load_from_neff(neff)
    model = _MODELS[neff]
    info = model.input_tensors_info
    ins = {}
    for n in info:
        a = np.ascontiguousarray(arrays[n])
        ins[n] = NrtpyTensor.from_numpy(a.reshape(tuple(info[n].shape)), name=n)
    outs = model(inputs=ins)
    res = {}
    for n, t in outs.items():
        x = np.asarray(t.numpy())
        if x.dtype.kind == "V":            # nrtpy가 bf16·fp32를 바이트로 돌려준다
            x = x.view(np.uint8).view(BF16 if x.dtype.itemsize == 2 else np.float32)
        res[n] = x
    return model, res


def predicted_break(kind, par, n_valid):
    """계산한 한계(넘침·밑넘침이 시작될 초과 X 또는 log 분모 L). ln(bf16·fp32 최대) = 88.72, bf16 최소 정규수 e^-87.34."""
    lnmax, lnmin = a2mod.A2_LN_FP32_MAX, math.log(2.0 ** -126)
    lnn = math.log(n_valid)
    return {"upA": lnmax - lnn, "upP": lnmax, "loF": lnmin + lnn, "loP": lnmin,
            "vB": lnmax - lnn - math.log(par[0]) if kind == "vB" else None}.get(kind)


def summary(path):
    rows = [json.loads(line) for line in open(path)]
    for shape in sorted({r["shape"] for r in rows}):
        rs = [r for r in rows if r["shape"] == shape]
        n_valid = rs[0]["n_valid"]
        print(f"== {shape}: C' {rs[0]['cprime']}, N {rs[0]['N']}, valid {n_valid}, GpSimd 특수 위치 "
              f"{rs[0]['gp_special']}")
        for var in ("base", "check", "lo20", "hi40"):
            vs = [r for r in rs if r["variant"] == var]
            if not vs:
                continue
            ok = sum(1 for r in vs if r["accurate"])
            print(f"  [{var}] accurate {ok}/{len(vs)}; 틀린 입력:",
                  ", ".join(f"{r['input']}({'nonfinite ' + str(r['n_nonfinite']) if not r['finite'] else 'x' + str(r['ratio_spec'])})"
                            for r in vs if not r["accurate"]) or "-")
            if var == "check":
                eq = [r.get("bytes_equal_base") for r in vs]
                good = [r for r in vs if r["accurate"]]
                print(f"    check 출력 = base 바이트 동일 {sum(1 for x in eq if x)}/{len(eq)}; 맞는 입력 {len(good)}개에서 "
                      f"over 오차 최대 {max([r.get('over_abs_err') or 0 for r in good] or [0])}, log 분모 오차 최대 "
                      f"{max([r.get('logden_abs_err') for r in good if r.get('logden_abs_err') is not None] or [0])}, "
                      f"감시 판정 실패(비유한 포함) {sum(1 for r in good if r.get('monitor_ok') is False)}")
            if any("pass" in r for r in vs):
                gf = [r for r in vs if not r.get("pass", True)]
                print(f"    게이트 통과 {len(vs) - len(gf)}/{len(vs)}" +
                      ("; 실패: " + ", ".join(f"{r['input']}{r['gate_fail']}" for r in gf) if gf else ""))
        # 깨지는 지점: base 변형에서 입력 계열마다 처음 accurate가 아닌 값과 계산 한계
        base = {r["input"]: r for r in rs if r["variant"] == "base"}
        for fam, vals in (("upP", UP_PEAK), ("upA", UP_ALL), ("loF", LO_FLAT), ("loP", LO_PEAK)):
            seq = [(x, base.get(f"{fam}{x}")) for x in vals]
            seq = [(x, r) for x, r in seq if r]
            if not seq:
                continue
            last_ok = [x for x, r in seq if r["accurate"]]
            first_bad = [x for x, r in seq if not r["accurate"]]
            meas = [f"{x}:{'ok' if r['accurate'] else ('inf' if not r['finite'] else 'x' + str(r['ratio_spec']))}"
                    f"(host {'over' if fam.startswith('up') else 'logden'} "
                    f"{r['host_over_max'] if fam.startswith('up') else r['host_logden_min']})" for x, r in seq]
            print(f"  {fam}: 계산 한계 {predicted_break(fam, None, n_valid):.2f}, 마지막 정상 "
                  f"{last_ok[-1] if fam.startswith('up') and last_ok else (last_ok[-1] if last_ok else None)}, 처음 실패 "
                  f"{first_bad[0] if first_bad else None}; " + " ".join(meas))
        for v_, x in V_BIG:
            r = base.get(f"vB{v_}_{x}")
            if r:
                print(f"  vB V={v_} X={x}: 계산 한계 {predicted_break('vB', (v_, x), n_valid):.2f} -> "
                      f"{'ok' if r['accurate'] else ('inf' if not r['finite'] else 'x' + str(r['ratio_spec']))}")
        mix = base.get("mix38")
        if mix:
            print(f"  mix38: host over {mix['host_over_max']}, logden {mix['host_logden_min']}, accurate {mix['accurate']}"
                  f", ratio_sel {mix['ratio_sel']}, ratio_spec {mix['ratio_spec']}")
    return 0


def checkfn():
    """a2_check_window의 valid(유효 query 행) 확인: 채운 query 행에 극단 값(log 분모 -92, 초과 200)을 둔 합성 den·over로
    마스크를 주면 통과하고 주지 않으면 위반(ValueError)이어야 한다. 비유한 over도 위반이어야 한다."""
    G, Tq, n_valid, tk = 2, 1152, 1090, 1152
    rng = np.random.default_rng(0)
    den = np.exp(rng.uniform(-30.0, 4.0, size=(G, Tq)))
    over = rng.uniform(-10.0, 30.0, size=(G, Tq))
    den[:, n_valid:] = 1e-40
    over[:, n_valid:] = 200.0
    valid = np.arange(Tq) < n_valid
    out = {}
    try:
        res = a2mod.a2_check_window(den, over, tk=tk, valid=valid)
        out["masked"] = dict(ok=True, logden_min=round(res["logden_min"], 3), over_max=round(res["over_max"], 3),
                             U=round(res["U"], 3), n_rows=res["n_rows"])
    except ValueError as e:
        out["masked"] = dict(ok=False, err=str(e)[:200])
    try:
        a2mod.a2_check_window(den, over, tk=tk)
        out["unmasked"] = dict(ok=True)
    except ValueError as e:
        out["unmasked"] = dict(ok=False, err=str(e)[:160])
    o2 = over.copy()
    o2[0, 5] = float("nan")
    try:
        a2mod.a2_check_window(den, o2, tk=tk, valid=valid)
        out["nonfinite_over"] = dict(ok=True)
    except ValueError as e:
        out["nonfinite_over"] = dict(ok=False, err=str(e)[:120])
    expected = out["masked"]["ok"] and not out["unmasked"]["ok"] and not out["nonfinite_over"]["ok"]
    out["as_expected"] = bool(expected)
    print(json.dumps(out), flush=True)
    return 0 if expected else 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["sim", "compile", "device", "summary", "checkfn"], required=True,
                   help="summary: --out의 JSONL을 꼴·입력·변형별 표와 깨지는 지점으로 요약한다. checkfn: 호스트 도우미 "
                        "a2_check_window의 유효 행 마스크를 합성 입력으로 확인한다(칩·시뮬레이터 없음)")
    p.add_argument("--shape", default="n4224")
    p.add_argument("--variants", default="base,check,lo20,hi40")
    p.add_argument("--inputs", default=",".join(DEFAULT_INPUTS))
    p.add_argument("--cprime", type=float, default=42 * LN2)
    p.add_argument("--art", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-normal", type=int, default=48, help="판정에 넣을 보통 query 수(head마다 같은 위치)")
    a = p.parse_args()
    if a.mode == "summary":
        return summary(os.path.expanduser(a.out))
    if a.mode == "checkfn":
        return checkfn()
    G, N, tail, valid_txt = SHAPES[a.shape]
    n_valid = N if tail is None else N - tail + valid_txt
    mask = None
    if tail is not None:
        mask = np.ones((1, N), np.float32)
        mask[0, n_valid:] = 0.0
    dh = 128
    scale = 1.0 / math.sqrt(dh)
    cprime = a2mod.a2_round_score_max(a.cprime)
    variants = [x for x in a.variants.split(",") if x]
    inputs = [x for x in a.inputs.split(",") if x]
    gp_cols = gp_columns(N)

    if a.mode == "compile":
        from a2_ir_same import compile_only
        q, k, v = (x[:, :, :] for x in make_input("normal", G, N, n_valid, cprime, a.seed)[0])
        q_T, k_T, v_in = to_kernel(q, k, v)
        for var in variants:
            d = os.path.join(os.path.expanduser(a.art), a.shape, var)
            os.makedirs(d, exist_ok=True)
            os.environ["NKI_ARTIFACTS_DIR"] = d
            t0 = time.time()
            compile_only(a2mod.attention2_fm, q_T=q_T, k_T=k_T, v=v_in, **variant_kw(var, G, cprime, mask, tail))
            print(json.dumps({"compiled": var, "shape": a.shape, "s": round(time.time() - t0, 1)}), flush=True)
        return 0

    rng = np.random.default_rng(12345)
    out_f = open(os.path.expanduser(a.out), "a") if a.out else None
    n_gate_fail = 0
    for name in inputs:
        t0 = time.time()
        (q, k, v), spec, types = make_input(name, G, N, n_valid, cprime, a.seed)
        normal = sorted(set(rng.choice([i for i in range(n_valid) if i not in spec], a.n_normal, replace=False)))
        rows = spec + [int(i) for i in normal]
        ref, emu, h_over, h_logden, h_over_pad = ref_rows(q, k, v, rows, n_valid, scale, cprime)
        ns = len(spec)
        emu_sel = rel_l2(emu, ref)
        emu_spec = rel_l2(emu[:, :ns], ref[:, :ns])
        q_T, k_T, v_in = to_kernel(q, k, v)
        arrays = {"q_T": q_T, "k_T": k_T, "v": v_in}
        if mask is not None:
            arrays["key_mask"] = mask
        sp_over = h_over[:, :ns]
        sp_logden = h_logden[:, :ns]
        base = dict(shape=a.shape, input=name, mode=a.mode, cprime=round(cprime, 4), N=N, G=G, n_valid=n_valid,
                    special=spec, gp_special=[p_ for p_ in spec if p_ in gp_cols],
                    host_over_max=round(float(sp_over.max()), 3), host_logden_min=round(float(sp_logden.min()), 3),
                    host_logden_max=round(float(sp_logden.max()), 3), emu_sel=emu_sel, emu_spec=emu_spec,
                    v_absmax=float(np.abs(v.astype(np.float32)).max()),
                    U=round(a2mod.a2_window_limit(n_valid, float(np.abs(v.astype(np.float32)).max())), 3),
                    gen_s=round(time.time() - t0, 1))
        base_raw = None
        for var in variants:
            r = dict(base, variant=var)
            kw = variant_kw(var, G, cprime, mask, tail)
            t1 = time.time()
            if a.mode == "sim":
                res = nki.simulate(a2mod.attention2_fm)(q_T, k_T, v_in, **kw)
                res = res if isinstance(res, tuple) else (res,)
                outs = [np.asarray(x) for x in res]
            else:
                neff = os.path.join(os.path.expanduser(a.art), a.shape, var, "kernel.neff")
                _, od = run_neff_multi(neff, arrays)
                # 출력 이름으로 고른다(o_T bf16, den·over fp32). 이름에 단서가 없으면 크기와 순서로.
                # 이름이 output_<n>(반환 순서: o_T, den, over)이므로 번호 순으로 정렬한다
                names = sorted(od, key=lambda n: (int(n.rsplit("_", 1)[1]) if n.rsplit("_", 1)[-1].isdigit() else 0, n))
                r["out_names"] = names
                o_n = [n for n in names if od[n].dtype == BF16 or "o_T" in n]
                f_n = [n for n in names if n not in o_n]
                den_n = [n for n in f_n if "den" in n] or f_n[:1]
                ov_n = [n for n in f_n if "over" in n] or f_n[1:2]
                outs = [od[o_n[0]]] + [od[n] for n in den_n[:1] + ov_n[:1]]
                if outs[0].dtype != BF16:
                    outs[0] = outs[0].view(np.uint16).view(BF16)
            r["run_s"] = round(time.time() - t1, 2)
            o = np.asarray(outs[0]).astype(np.float32).reshape(G, dh, N).transpose(0, 2, 1)
            sel = o[:, rows]
            fin = bool(np.isfinite(o[:, :n_valid]).all())
            e_sel = rel_l2(sel, ref) if np.isfinite(sel).all() else float("inf")
            e_spec = rel_l2(sel[:, :ns], ref[:, :ns]) if np.isfinite(sel[:, :ns]).all() else float("inf")
            r.update(finite=fin, n_nonfinite=int((~np.isfinite(o[:, :n_valid])).sum()), rel_sel=e_sel, rel_spec=e_spec,
                     ratio_sel=round(e_sel / emu_sel, 4) if emu_sel > 0 else None,
                     ratio_spec=round(e_spec / max(emu_spec, 1e-30), 4))
            r["accurate"] = bool(fin and e_sel <= 1.5 * emu_sel and e_spec <= max(1.5 * emu_spec, 2.0 ** -8))
            raw = np.ascontiguousarray(np.asarray(outs[0])).view(np.uint16)
            if var == "base":
                base_raw = raw
            elif var == "check" and base_raw is not None:
                r["bytes_equal_base"] = bool(np.array_equal(raw, base_raw))
            if var == "check" and len(outs) >= 3:
                den = np.asarray(outs[1], dtype=np.float64).reshape(G, N)
                ov = np.asarray(outs[2], dtype=np.float64).reshape(G, N)
                with np.errstate(divide="ignore", invalid="ignore"):
                    k_logden = np.log(den[:, rows])
                k_over = ov[:, rows]
                ref_over = h_over_pad if mask is not None else h_over
                # 감시 출력 판정: 고른 행(모두 유효 query) 전부가 유한하고 호스트 계산과 한계 안에서 맞아야 한다
                mon_fin = bool(np.isfinite(k_over).all() and np.isfinite(k_logden).all())
                with np.errstate(invalid="ignore"):
                    over_err = float(np.max(np.abs(k_over - ref_over))) if mon_fin else float("inf")
                    ld_err = float(np.max(np.abs(k_logden - h_logden))) if mon_fin else float("inf")
                r.update(k_over_max=round(float(np.nanmax(k_over[:, :ns])), 3) if np.isfinite(k_over[:, :ns]).any() else None,
                         k_logden_min=round(float(np.nanmin(k_logden[:, :ns])), 3)
                         if np.isfinite(k_logden[:, :ns]).any() else None,
                         over_abs_err=round(over_err, 6) if mon_fin else None,
                         logden_abs_err=round(ld_err, 6) if mon_fin else None,
                         monitor_finite=mon_fin,
                         monitor_nonfinite=int((~np.isfinite(k_over)).sum() + (~np.isfinite(k_logden)).sum()),
                         monitor_ok=bool(mon_fin and over_err <= OVER_TOL and ld_err <= LOGDEN_TOL))
            # 게이트: 약속 안의 입력(log 분모 >= -60, 초과 <= U)은 출력이 맞아야 하고(base·check), check는 출력이 맞거나
            # 약속 안이면 감시 출력도 맞아야 하며 출력이 base와 바이트까지 같아야 한다. 약속 밖 입력의 출력과 틀린 변형
            # (lo20, hi40)은 기록만 한다(깨지는 지점을 재는 입력이다).
            r["in_promise"] = bool(r["host_logden_min"] >= a2mod.A2_LOGDEN_MIN and r["host_over_max"] <= r["U"])
            fails = []
            if var in ("base", "check") and r["in_promise"] and not r["accurate"]:
                fails.append("output")
            if var == "check":
                if (r["in_promise"] or r["accurate"]) and not r.get("monitor_ok", False):
                    fails.append("monitor")
                if r.get("bytes_equal_base") is False:
                    fails.append("check_bytes")
            r["gate_fail"] = fails
            r["pass"] = not fails
            n_gate_fail += bool(fails)
            print(json.dumps(r), flush=True)
            if out_f:
                out_f.write(json.dumps(r) + "\n")
                out_f.flush()
    if out_f:
        out_f.close()
    print(json.dumps({"gate_summary": True, "shape": a.shape, "n_gate_fail": n_gate_fail}), flush=True)
    return 1 if n_gate_fail else 0


if __name__ == "__main__":
    sys.exit(main())
