"""게이트: 묶음(suite) 하나를 돌려 기대와 맞는지 본다. 종료 코드가 판정이다(0 통과, 1 실패).

묶음 파일(nkidnn/bench/suites/<이름>.txt 또는 경로): 한 줄에 문제 하나, `#` 뒤는 주석.
    <문제>                              기대: PASS(커널이 돌고 판정 통과)
    <문제>  xfail <이유>                기대: 판정 FAIL(알려진 결함). PASS면 XPASS로 게이트 실패, assert·오류도 실패
    <문제>  expect_assert [<문구>]      기대: 커널 쪽 AssertionError(문구가 있으면 메시지에 들어 있어야 한다)
    <문제 + wrong=이름[:인자]>          틀린 변형. 기대: 변형은 판정 FAIL, 같은 문제의 변형 없는 판(base)은 PASS.
                                        base는 게이트가 자동으로 더 돌린다. 변형이 PASS면 MISSED, base가 PASS가
                                        아니면 BASEFAIL로 게이트 실패(base가 원래 틀려서 걸린 것을 변형이 걸렀다고
                                        세지 않는다).
문제마다 하위 프로세스(`python -m nkidnn.bench run ... --json --no-record`)를 띄운다. 그 환경에는 문제의 LNC를
NEURON_LOGICAL_NC_CONFIG로 두고, OMP/OPENBLAS/MKL 스레드가 정해져 있지 않으면 1로 둔다(병렬 시뮬레이터에서 BLAS
스레드가 겹치면 몇 배 느려진다). 기록은 부모 하나가 JSONL에 쓴다.
"""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from nkidnn.bench import core, results
from nkidnn.bench.problem import parse

SUITES = Path(__file__).resolve().parent / "suites"
GATE_FAIL = {"FAIL", "ERROR", "ASSERT", "TIMEOUT", "CRASH", "XPASS", "MISSED", "BASEFAIL", "BADXFAIL", "NOASSERT"}


@dataclass
class Entry:
    problem: object
    expect: str             # pass / fail / assert
    kind: str               # normal / xfail / assert / wrong / base(자동)
    note: str = ""
    lineno: int = 0


def suite_path(name):
    p = Path(name)
    if p.suffix == ".txt" and p.is_file():
        return p
    q = SUITES / f"{name}.txt"
    if q.is_file():
        return q
    raise FileNotFoundError(f"suite {name!r}: neither a file nor {q}")


def load_suite(name):
    path = suite_path(name)
    entries = []
    for i, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split(None, 1)
        try:
            p = parse(parts[0])
        except ValueError as e:
            raise ValueError(f"{path}:{i}: {e}") from None
        rest = parts[1].strip() if len(parts) > 1 else ""
        words = rest.split(None, 1)
        marker = words[0] if words else ""
        note = words[1].strip() if len(words) > 1 else ""
        if marker == "xfail":
            if not note:
                raise ValueError(f"{path}:{i}: xfail needs a reason")
            e = Entry(p, "fail", "xfail", note, i)
        elif marker == "expect_assert":
            e = Entry(p, "assert", "assert", note, i)
        elif rest:
            raise ValueError(f"{path}:{i}: unknown marker {rest!r} (xfail <reason> | expect_assert [<text>])")
        elif p.get("wrong") is not None:
            e = Entry(p, "fail", "wrong", "", i)
        else:
            e = Entry(p, "pass", "normal", "", i)
        if e.kind in ("xfail", "assert") and p.get("wrong") is not None:
            raise ValueError(f"{path}:{i}: a wrong variant cannot carry {e.kind}")
        entries.append(e)
    # 틀린 변형의 base를 더한다(같은 문제가 이미 기대 PASS로 있으면 그것을 쓴다)
    have = {e.problem.canon(): e for e in entries}
    for e in list(entries):
        if e.kind != "wrong":
            continue
        b = e.problem.base()
        prev = have.get(b.canon())
        if prev is None:
            be = Entry(b, "pass", "base", f"base of line {e.lineno}", e.lineno)
            entries.append(be)
            have[b.canon()] = be
        elif prev.expect != "pass":
            raise ValueError(f"{path}:{e.lineno}: base problem {b.canon()} is listed with expectation {prev.expect}")
    return path, entries


def _child_env(p):
    env = dict(os.environ)
    env["NEURON_LOGICAL_NC_CONFIG"] = str(p.lnc)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(k, "1")
    root = str(results.repo_root())
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env, root


def run_child(p, mode, timeout, out_path):
    """하위 프로세스로 문제 하나 -> 기록."""
    env, root = _child_env(p)
    cmd = [sys.executable, "-m", "nkidnn.bench", "run", p.canon(), "--mode", mode, "--json", "--no-record"]
    if out_path is not None:
        cmd += ["--out", str(out_path)]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        rec = results.base_record(p, mode)
        tail = (e.stdout or "")[-800:] if isinstance(e.stdout, str) else ""
        rec.update(status="timeout", verdict=None, msg=f"timeout after {timeout}s", tail=tail,
                   sec_total=round(time.time() - t0, 1))
        return rec
    line = None
    for ln in r.stdout.splitlines():
        if ln.startswith("RESULT "):
            line = ln[len("RESULT "):]
    if line is None:
        rec = results.base_record(p, mode)
        tail = "\n".join((r.stdout + "\n" + r.stderr).strip().splitlines()[-25:])
        rec.update(status="crash", verdict=None, rc=r.returncode, msg=tail[-600:], tail=tail,
                   sec_total=round(time.time() - t0, 1))
        return rec
    rec = json.loads(line)
    rec["sec_wall"] = round(time.time() - t0, 1)
    return rec


def label(e, rec, base_rec=None):
    """기대와 결과 -> 꼬리표. GATE_FAIL에 든 꼬리표면 게이트 실패."""
    oc = core.outcome(rec)
    if e.kind == "xfail":
        return {"fail": "XFAIL", "pass": "XPASS"}.get(oc, "BADXFAIL")
    if e.kind == "assert":
        if oc != "assert":
            return "NOASSERT"
        return "ASSERT_OK" if (not e.note or e.note in (rec.get("msg") or "")) else "NOASSERT"
    if e.kind == "wrong":
        if oc == "pass":
            return "MISSED"
        if oc != "fail":
            return oc.upper()
        if base_rec is None or core.outcome(base_rec) != "pass":
            return "BASEFAIL"
        return "CAUGHT"
    return {"pass": "PASS", "fail": "FAIL"}.get(oc, oc.upper())


def _cost(p):
    """긴 문제부터 내서 끝나는 시각을 줄인다(대략의 순서만)."""
    d = p.params()
    lnc = 2 if d.get("lnc", 2) == 1 else 1
    if p.driver == "attn":
        return lnc * d["G"] * d["Tq"] * d["Tk"] / 128.0
    if p.driver == "cross":
        return lnc * d["B"] * d["L"] * (d["N"] * 8 + d["D"] * 4)
    t = d.get("T") or d.get("B", 1) * d.get("L", 1)
    return lnc * t * d.get("D", 128) * (1 + d.get("H", 0) / max(d.get("D", 1), 1))


def gate(name, mode="sim", jobs=1, timeout=3600, out_path=None, filt=None, log=print):
    path, entries = load_suite(name)
    if filt:
        keep = [e for e in entries if filt in e.problem.canon()]
        # 틀린 변형의 base는 함께 남긴다
        bases = {e.problem.base().canon() for e in keep if e.kind == "wrong"}
        entries = [e for e in entries if e in keep or (e.kind == "base" and e.problem.canon() in bases)]
    probs, tags = {}, {}
    for e in entries:
        probs.setdefault(e.problem.canon(), e.problem)
        if e.kind != "normal":
            tags.setdefault(e.problem.canon(), []).append(
                {"xfail": "[xfail]", "assert": "[expect_assert]", "wrong": "[wrong: expect FAIL]",
                 "base": "[base of wrong]"}[e.kind])
    order = sorted(probs.values(), key=_cost, reverse=True)
    out_path = Path(out_path) if out_path else results.default_path()
    log(f"gate {name} ({path}), mode {mode}, {len(entries)} entries, {len(order)} problems, -j {jobs}")
    t0 = time.time()
    recs = {}
    labels = [None] * len(entries)
    done = [0]

    def settle():
        """결과가 다 모인 줄에 꼬리표를 달고 바로 기록한다(중간에 끊겨도 끝난 줄은 남는다)."""
        for i, e in enumerate(entries):
            if labels[i] is not None or e.problem.canon() not in recs:
                continue
            base_rec = None
            if e.kind == "wrong":
                base_rec = recs.get(e.problem.base().canon())
                if base_rec is None:
                    continue
            lb = label(e, recs[e.problem.canon()], base_rec)
            labels[i] = lb
            results.append(dict(recs[e.problem.canon()],
                                gate={"suite": str(name), "line": e.lineno, "expect": e.expect, "kind": e.kind,
                                      "note": e.note, "label": lb, "gate_fail": lb in GATE_FAIL}), out_path)

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        futs = {ex.submit(run_child, p, mode, timeout, out_path): p for p in order}
        for f in as_completed(futs):
            p = futs[f]
            rec = f.result()
            recs[p.canon()] = rec
            done[0] += 1
            tag = " ".join(tags.get(p.canon(), []))
            log(f"[{done[0]:3d}/{len(order)}] {core.summary_line(rec)}" + (f"  {tag}" if tag else ""))
            settle()
    wall = time.time() - t0
    rows, counts, failed = [], {}, []
    for e, lb in zip(entries, labels):
        rec = recs[e.problem.canon()]
        counts[lb] = counts.get(lb, 0) + 1
        rows.append((e, rec, lb))
        if lb in GATE_FAIL:
            failed.append((e, rec, lb))
    ok = not failed
    log("")
    log(f"gate {name}: {'PASSED' if ok else 'FAILED'}  entries {len(entries)}  wall {wall:.0f}s  -> {out_path}")
    log("  " + "  ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    by_drv = {}
    for e, rec, lb in rows:
        d = by_drv.setdefault(e.problem.driver, {})
        d[lb] = d.get(lb, 0) + 1
    for drv, d in sorted(by_drv.items()):
        log(f"  {drv:6s} " + "  ".join(f"{k} {v}" for k, v in sorted(d.items())))
    if failed:
        log("gate failures:")
        for e, rec, lb in failed:
            log(f"  {lb:8s} line {e.lineno}: {core.summary_line(rec)}")
            if lb in ("BASEFAIL",):
                log(f"           base: {core.summary_line(recs[e.problem.base().canon()])}")
    return ok, rows
