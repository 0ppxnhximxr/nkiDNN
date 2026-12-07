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


def _classify(exc, tb):
    """AssertionError는 assert 문이 bench 코드에 있으면 error(도구 결함), 아니면 assert(커널·호스트 도우미·nki)."""
    where, inner = _where(tb)
    status = "error"
    if isinstance(exc, AssertionError) and not (inner or "").startswith("nkidnn/bench/"):
        status = "assert"
    return {"status": status, "exc": type(exc).__name__, "msg": str(exc)[:600], "where": where, "where_inner": inner}


def art_dir_for(p, out_path=None):
    base = Path(out_path).parent if out_path else results.default_path().parent
    return base / "neff" / p.hash()


def run_problem(p, mode="sim", out_path=None):
    """-> 기록(dict). 예외를 밖으로 내지 않는다."""
    m = driver_module(p.driver)
    rec = results.base_record(p, mode)
    rec["wrong"] = p.get("wrong")
    t0 = time.time()
    rng = np.random.default_rng(p.seed)
    try:
        x = m.make_inputs(p, rng)
        t1 = time.time()
        art = art_dir_for(p, out_path) if mode == "chip" else None
        outs = m.run(p, x, mode, art)
        t2 = time.time()
        if art is not None:
            rec["neff_dir"] = str(art)
    except Exception as e:  # noqa: BLE001
        rec.update(_classify(e, sys.exc_info()[2]))
        rec["verdict"] = None
        rec["sec_total"] = round(time.time() - t0, 2)
        return rec
    try:
        ref = m.ref_fp64(p, x)
        emu = m.ref_bf16_emul(p, x)
        jd = J.judge(m.items(p, x, outs, ref, emu))
    except Exception as e:  # noqa: BLE001  기준·판정 쪽 예외는 도구 결함이다
        rec.update(_classify(e, sys.exc_info()[2]))
        rec["status"] = "error"
        rec["verdict"] = None
        rec["sec_total"] = round(time.time() - t0, 2)
        return rec
    t3 = time.time()
    rec["status"] = "ok"
    rec["verdict"] = jd.pop("verdict")
    rec["judge"] = dict(jd, denom="emul", ratio_max=J.RATIO_MAX, tile_factor_max=J.TILE_FACTOR_MAX, tile=J.TILE)
    rec["sec_inputs"] = round(t1 - t0, 2)
    rec["sec_kernel"] = round(t2 - t1, 2)
    rec["sec_ref"] = round(t3 - t2, 2)
    rec["sec_total"] = round(t3 - t0, 2)
    return rec


def outcome(rec):
    """기록 -> 'pass' / 'fail' / 'assert' / 'error' / 'timeout' / 'crash'."""
    st = rec.get("status")
    if st == "ok":
        return "pass" if rec.get("verdict") == "PASS" else "fail"
    return st or "crash"


def summary_line(rec):
    """사람이 읽는 한 줄."""
    oc = outcome(rec)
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
    s += f"  {rec.get('sec_total', 0):.1f}s"
    return s
