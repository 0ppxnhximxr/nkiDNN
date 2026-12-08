"""문제 하나 실행: 입력 -> 커널 -> 기준·모사 -> 판정 -> 기록 한 줄.

상태(status)
- ok: 커널이 출력을 냈다. verdict(PASS / FAIL)가 붙는다.
- assert: AssertionError가 커널 쪽(nkidnn/kernels, nkidnn/models, 또는 커널이 부른 nki)에서 났다. SBUF 계획
  assert, 호스트 도우미의 형상 assert 등. 기대한 assert인지는 게이트가 메시지로 본다.
- error: 그 밖의 예외. bench 코드(nkidnn/bench)에서 난 AssertionError도 error다(도구의 결함을 커널 assert로 세지 않는다).
게이트가 하위 프로세스로 부를 때는 timeout, crash(결과 줄 없이 끝남)가 더해진다.
"""

import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from nkidnn.bench import judge as J
from nkidnn.bench import results
from nkidnn.bench.problem import driver_module

PKG = Path(__file__).resolve().parent.parent          # .../nkidnn


def _rel(fn):
    try:
        return Path(fn).resolve().relative_to(PKG.parent).as_posix()
    except ValueError:
        return fn


def _in_pkg(fn):
    try:
        Path(fn).resolve().relative_to(PKG)
        return True
    except ValueError:
        return False


def _where(tb):
    """(가장 안쪽 nkidnn 프레임 'path:line', 가장 안쪽 프레임 'path:line')."""
    frames = traceback.extract_tb(tb)
    if not frames:
        return None, None
    inner = f"{_rel(frames[-1].filename)}:{frames[-1].lineno}"
    for fr in reversed(frames):
        if _in_pkg(fr.filename):
            return f"{_rel(fr.filename)}:{fr.lineno}", inner
    return None, inner


def _root_assert(exc):
    """예외 사슬(__cause__, __context__)에서 AssertionError를 찾는다. TorchNeuron eager 호출은 커널의 assert를
    RuntimeError("[NkiDispatch] ... lower_func failed")로 감싸 다시 낸다."""
    seen, e = set(), exc
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if isinstance(e, AssertionError):
            return e
        e = e.__cause__ or e.__context__
    return None


def _classify(exc, tb):
    """AssertionError는 assert 문이 bench 코드에 있으면 error(도구 결함), 아니면 assert(커널·호스트 도우미·nki).

    감싼 예외는 사슬에서 AssertionError를 찾아 그것으로 가른다(wrapped에 바깥 예외 이름). 사슬이 끊겨 있으면 바깥
    메시지에 'AssertionError'가 들어 있을 때 그 뒤의 문구를 assert 메시지로 쓴다(where는 모른다).
    """
    where, inner = _where(tb)
    rec = {"status": "error", "exc": type(exc).__name__, "msg": str(exc)[:600], "where": where, "where_inner": inner}
    a = _root_assert(exc)
    if a is not None:
        if a is not exc:
            where, inner = _where(a.__traceback__)
            rec.update(exc=type(a).__name__, msg=str(a)[:600], where=where, where_inner=inner,
                       wrapped=type(exc).__name__, wrapper_msg=str(exc)[:300])
        if not (inner or "").startswith("nkidnn/bench/"):
            rec["status"] = "assert"
        return rec
    text = str(exc)
    k = text.find("AssertionError")
    if k >= 0:
        rec.update(status="assert", exc="AssertionError", msg=text[k + len("AssertionError"):].lstrip(": ")[:600],
                   wrapped=type(exc).__name__, wrapper_msg=text[:300], where=None)
    return rec


def output_hashes(outs):
    """커널 출력마다 (dtype, shape, 바이트의 sha256). golden 바이트 대조에 쓴다."""
    import hashlib
    res = []
    for o in outs:
        a = np.ascontiguousarray(np.asarray(o))
        res.append({"dtype": str(a.dtype), "shape": list(a.shape), "sha256": hashlib.sha256(a.view(np.uint8)).hexdigest()})
    return res


def neff_root(out_path=None):
    base = Path(out_path).parent if out_path else results.default_path().parent
    return base / "neff"


def _perf_run(p, m, x, rec, opts, out_path):
    """perf 모드: NEFF 준비(필요하면 nki.execute로 컴파일) -> nrtpy로 실제 입력 실행(정확성) -> device 시간."""
    from nkidnn.bench import perf
    from nkidnn.bench.drivers._common import apply_post, build_call
    call = build_call(m, p, x)
    meta, exec_outs = perf.prepare(p, call, neff_root(out_path), rec["code"], force=opts.get("force"))
    model = perf.load(meta["neff"])
    ins = perf.nrt_inputs(model, call)
    outs = perf.nrt_run(model, ins, meta, exec_outs)
    if exec_outs is not None:
        perf.save_meta(meta)
    pr = {"neff": meta["neff"], "reused": meta["reused"], "lock": perf.lock_state()}
    if exec_outs is not None:
        pr["nrt_equals_execute"] = all(np.array_equal(np.ascontiguousarray(a).view(np.uint8),
                                                      np.ascontiguousarray(b).view(np.uint8))
                                       for a, b in zip(outs, exec_outs))
    if not opts.get("prepare"):
        pr["chip_before"] = perf.chip_state()
        b = perf.benchmark(model, ins, opts.get("warmup", 5), opts.get("iters", 20), opts.get("rounds", 5))
        pr["chip_after"] = perf.chip_state()
        pr.update(b)
        g = m.gflop(p)
        pr["gflop"] = g
        pr["lnc"] = p.lnc
        pr["peak_tflops"] = perf.peak_tflops(p.lnc)
        r_med, r_min = perf.rates(g, b["median_ms"], p.lnc), perf.rates(g, b["min_ms"], p.lnc)
        pr.update(tflops_median=r_med["tflops"], pct_of_peak_median=r_med["pct_of_peak"],
                  pct_of_peak_min=r_min["pct_of_peak"])
        if opts.get("profile"):
            pr["profile"] = perf.profile(model, ins, meta["neff"])
    rec["perf"] = pr
    return apply_post(call, outs)


STAGES = ("prep", "run", "judge", "all")
_COPY = ("status", "exc", "msg", "where", "where_inner", "wrapped", "wrapper_msg")


def _neff_stage(p, m, x, rec, opts, out_path):
    """mode neff(staged.py). -> 판정할 출력 목록, 또는 None(이 걸음에서 끝: rec에 상태가 들어 있다)."""
    from nkidnn.bench import staged
    from nkidnn.bench.drivers._common import apply_post, build_call
    stage = opts.get("stage") or "all"
    call = build_call(m, p, x)
    info = rec.setdefault("neff", {"stage": stage})
    if stage in ("prep", "all"):
        ps = staged.prep(p, call, rec["code"], out_path, force=opts.get("force"))
        info["prep"] = {k: ps.get(k) for k in ("status", "neff_key", "reused", "sec_compile")}
        if stage == "prep" or ps.get("status") != "ok":
            rec.update({k: ps[k] for k in _COPY if k in ps})
            rec["verdict"] = None
            return None
    if stage in ("run", "all"):
        rs = staged.run(p, call, rec["code"], out_path)
        info["run"] = {k: rs.get(k) for k in ("status", "lock", "sec_load", "sec_exec", "sec_total", "msg")}
        if stage == "run" or rs.get("status") != "ok":
            rec.update({k: rs[k] for k in _COPY if k in rs})
            rec["verdict"] = None
            return None
    ps, rs, outs, stale = staged.load(p, call, rec["code"], out_path)
    info.update(prep_status=(ps or {}).get("status"), run_status=(rs or {}).get("status"),
                neff_key=(ps or {}).get("neff_key"), neff_key_now=staged.neff_key(p, call, rec["code"]),
                lock=(rs or {}).get("lock"), sec_compile=(ps or {}).get("sec_compile"),
                sec_exec=(rs or {}).get("sec_exec"))
    if ps is None:
        rec.update(status="error", msg="not prepared (stage prep)", verdict=None)
        return None
    if stale:                                       # 낡은 NEFF·출력을 지금 코드의 이름으로 판정하지 않는다
        rec.update(status="unjudged", msg=stale, verdict=None)
        return None
    if ps.get("status") != "ok":                    # 커널 assert 등: 준비 걸음의 상태를 그대로(expect_assert, todo 판정용)
        rec.update({k: ps[k] for k in _COPY if k in ps})
        rec["verdict"] = None
        return None
    if rs is None or rs.get("status") != "ok":
        rec.update(status="error", msg=f"not run on the chip (stage run): {(rs or {}).get('msg') or (rs or {}).get('status')}",
                   verdict=None)
        return None
    return apply_post(call, outs)


def run_problem(p, mode="sim", out_path=None, opts=None):
    """-> 기록(dict). 예외를 밖으로 내지 않는다.

    mode: sim(nki.simulate), chip(TorchNeuron eager 호출), perf(NEFF + nrtpy device 시간, perf.py),
          neff(컴파일·칩 실행·판정을 걸음으로 나눈 실행, staged.py. opts["stage"]: prep, run, judge, all).
    opts: torch_check(분모 대조를 함께, 인스턴스 CPU torch), prepare(perf: NEFF 준비·검증만), force(perf: NEFF 다시 만들기),
          warmup·iters·rounds·profile(perf).
    """
    opts = opts or {}
    m = driver_module(p.driver)
    rec = results.base_record(p, mode)
    rec["wrong"] = p.get("wrong")
    t0 = time.time()
    rng = np.random.default_rng(p.seed)
    try:
        x = m.make_inputs(p, rng)
        t1 = time.time()
        if mode == "perf":
            outs = _perf_run(p, m, x, rec, opts, out_path)
        elif mode == "neff":
            outs = _neff_stage(p, m, x, rec, opts, out_path)
            if outs is None:
                rec["sec_total"] = round(time.time() - t0, 2)
                return rec
        else:
            outs = m.run(p, x, mode)
        t2 = time.time()
    except Exception as e:  # noqa: BLE001
        rec.update(_classify(e, sys.exc_info()[2]))
        rec["verdict"] = None
        rec["sec_total"] = round(time.time() - t0, 2)
        return rec
    rec["outputs_sha256"] = output_hashes(outs)
    try:
        ref = m.ref_fp64(p, x)
        emu = m.ref_bf16_emul(p, x)
        jd = J.judge(m.items(p, x, outs, ref, emu))
        t3 = time.time()
        if opts.get("torch_check"):
            rec["denom_check"] = denom_check(p, x, ref, emu)
    except Exception as e:  # noqa: BLE001  기준·판정 쪽 예외는 도구 결함이다
        rec.update(_classify(e, sys.exc_info()[2]))
        rec["status"] = "error"
        rec["verdict"] = None
        rec["sec_total"] = round(time.time() - t0, 2)
        return rec
    rec["status"] = "ok"
    rec["verdict"] = jd.pop("verdict")
    rec["judge"] = dict(jd, denom="emul", ratio_max=J.RATIO_MAX, tile_factor_max=J.TILE_FACTOR_MAX, tile=J.TILE)
    rec["sec_inputs"] = round(t1 - t0, 2)
    rec["sec_kernel"] = round(t2 - t1, 2)
    rec["sec_ref"] = round(t3 - t2, 2)
    rec["sec_total"] = round(time.time() - t0, 2)
    return rec


DENOM_TOL = 0.05        # 스펙 판정 5: |e_모사 / e_torch - 1| <= 0.05


def denom_check(p, x=None, ref=None, emu=None):
    """모사 분모와 실제 torch BF16(인스턴스 CPU)의 분모를 대조한다 -> dict.

    출력마다 e_emul = rel(모사, fp64 기준), e_torch = rel(torch BF16, fp64 기준), r = e_emul / e_torch.
    모든 출력에서 |r - 1| <= DENOM_TOL이면 ok. 커널은 부르지 않는다(칩이 필요 없다).
    """
    from nkidnn.bench import torchref
    m = driver_module(p.driver)
    t0 = time.time()
    if x is None:
        x = m.make_inputs(p, np.random.default_rng(p.seed))
    if ref is None:
        ref = m.ref_fp64(p, x)
    if emu is None:
        emu = m.ref_bf16_emul(p, x)
    t1 = time.time()
    tor = m.torch_bf16(p, x)
    t2 = time.time()
    outs, ok = {}, True
    for name, t in tor.items():
        e_emul = J.rel(emu[name], ref[name])
        e_torch = J.rel(t, ref[name])
        r = e_emul / e_torch if e_torch > 0 else float("inf")
        good = bool(abs(r - 1.0) <= DENOM_TOL)
        ok = ok and good
        outs[name] = {"e_emul": e_emul, "e_torch": e_torch, "emul_over_torch": r, "ok": good,
                      "emul_vs_torch_rel": J.rel(emu[name], t), "elements": int(np.asarray(t).size)}
    return {"ok": ok, "tol": DENOM_TOL, "outputs": outs, "torch": torchref.info(),
            "sec_ref": round(t1 - t0, 2), "sec_torch": round(t2 - t1, 2)}


def out_elements(p):
    """판정할 출력의 원소 수(대략. 분모 대조 대상 고르기용)."""
    d = p.params()
    if p.driver == "gemm":
        return d["O"] * d["T"]
    if p.driver == "attn":
        return d["G"] * d["dh"] * d["Tq"]
    if p.driver == "front":
        return d["F"] * d["B"] * d["L"]
    return d["D"] * d["B"] * d["L"]


def outcome(rec):
    """기록 -> 'pass' / 'fail' / 'assert' / 'error' / 'timeout' / 'crash' / 'skip' / 'unjudged' / 'stale'."""
    st = rec.get("status")
    if st == "ok":
        return "pass" if rec.get("verdict") == "PASS" else "fail"
    return st or "crash"


def summary_line(rec):
    """사람이 읽는 한 줄."""
    oc = outcome(rec)
    nf = rec.get("neff") or {}
    if nf.get("stage") in ("prep", "run") and rec.get("status") == "ok":
        s = f"{nf['stage'].upper():7s} {rec['problem']}"
        if nf.get("prep"):
            pr = nf["prep"]
            s += f"  | NEFF {pr.get('neff_key')} {'reused' if pr.get('reused') else 'built'} {pr.get('sec_compile')}s"
        if nf.get("run"):
            r = nf["run"]
            s += f"  | ran on the chip: load {r.get('sec_load')}s, exec {r.get('sec_exec')}s, lock {r.get('lock')}"
        return s + f"  {rec.get('sec_total', 0):.1f}s"
    s = f"{oc.upper():7s} {rec['problem']}"
    if rec.get("status") == "ok":
        j = rec["judge"]
        mr, tf = j.get("max_ratio"), j.get("max_tile_factor")
        s += f"  ratio {mr:.3f}" if mr is not None else "  ratio -"
        s += f"  tile {tf:.2f}" if tf is not None else "  tile -"
        ups = [o.get("upd_ratio") for o in j["outputs"].values() if o.get("upd_ratio") is not None]
        if ups:
            s += f"  upd(ref) {max(ups):.3f}"
        if j["reasons"]:
            s += "  | " + "; ".join(j["reasons"])
    elif rec.get("msg") is not None:
        s += f"  | {rec.get('exc')} at {rec.get('where')}: {rec['msg'][:160]}"
    pf = rec.get("perf")
    if pf and pf.get("median_ms") is not None:
        s += (f"  | {pf['median_ms']:.4f} ms median ({pf['pct_of_peak_median']:.1f}% of peak), "
              f"min {pf['min_ms']:.4f}, lock {pf['lock']}")
    elif pf:
        s += f"  | NEFF {'reused' if pf.get('reused') else 'built'}"
    dc = rec.get("denom_check")
    if dc:
        r = ", ".join(f"{k} {o['emul_over_torch']:.4f}" for k, o in dc["outputs"].items())
        s += f"  | denom emul/torch {r} {'OK' if dc['ok'] else 'OFF'}"
    s += f"  {rec.get('sec_total', 0):.1f}s"
    return s
