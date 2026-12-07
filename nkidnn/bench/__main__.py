"""python -m nkidnn.bench <명령>

    run "<문제>" [--mode sim|chip|perf] [--expect auto|pass|fail|assert] [--out 파일] [--no-record] [--json]
    gate <묶음 이름|파일> [--mode ...] [-j N] [--timeout 초] [--out 파일] [--filter 문자열]
    list <묶음 이름|파일>          묶음의 문제(정규형)와 기대를 출력한다(실행하지 않는다)
    show "<문제>"                  정규형, 해시, 이 문제에 걸 수 있는 틀린 변형

시뮬레이터(WSL):
    OMP_NUM_THREADS=1 bash scripts/sim.sh -m nkidnn.bench gate edges --mode sim -j 6
종료 코드: run은 결과가 기대와 맞으면 0, 아니면 1. gate는 통과 0, 실패 1. 사용법 오류 2.
"""

import argparse
import os
import sys

from nkidnn.bench.problem import parse


def _prepare_env(p):
    """nki를 import하기 전에 타깃과 LNC를 정한다. 다른 타깃(trn3 등)이 잡혀 있으면 멈춘다."""
    tgt = os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE")
    if tgt is None:
        os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"
    elif tgt != "trn2":
        raise SystemExit(f"NEURON_PLATFORM_TARGET_OVERRIDE={tgt!r}; this project targets trn2 only")
    want = str(p.lnc)
    have = os.environ.get("NEURON_LOGICAL_NC_CONFIG")
    if "nki" in sys.modules and have != want:
        raise SystemExit(f"nki already imported with NEURON_LOGICAL_NC_CONFIG={have}, problem needs {want}")
    os.environ["NEURON_LOGICAL_NC_CONFIG"] = want


def cmd_run(a):
    from nkidnn.bench import core, results
    try:
        p = parse(a.problem)
    except ValueError as e:
        print(f"bad problem: {e}", file=sys.stderr)
        return 2
    _prepare_env(p)
    rec = core.run_problem(p, a.mode, a.out)
    exp = a.expect
    if exp == "auto":
        exp = "fail" if p.get("wrong") is not None else "pass"
    oc = core.outcome(rec)
    rec["expect"] = exp
    if not a.no_record:
        path = results.append(rec, a.out)
        print(f"recorded -> {path}", file=sys.stderr)
    print(core.summary_line(rec), flush=True)
    if a.json:
        print("RESULT " + results.dumps(rec), flush=True)
    return 0 if oc == exp else 1


def cmd_gate(a):
    from nkidnn.bench.gate import gate
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    if os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] != "trn2":
        print("NEURON_PLATFORM_TARGET_OVERRIDE must be trn2", file=sys.stderr)
        return 2
    try:
        ok, _ = gate(a.suite, a.mode, a.jobs, a.timeout, a.out, a.filter, log=lambda s: print(s, flush=True))
    except (ValueError, FileNotFoundError) as e:
        print(f"bad suite: {e}", file=sys.stderr)
        return 2
    return 0 if ok else 1


def cmd_list(a):
    from nkidnn.bench.gate import load_suite
    try:
        path, entries = load_suite(a.suite)
    except (ValueError, FileNotFoundError) as e:
        print(f"bad suite: {e}", file=sys.stderr)
        return 2
    counts = {}
    for e in entries:
        tag = {"normal": "", "base": f"  (auto: {e.note})", "xfail": f"  xfail {e.note}",
               "assert": f"  expect_assert {e.note}", "wrong": "  (expect FAIL, base must PASS)"}[e.kind]
        print(f"{e.lineno:4d} {e.problem.canon()}{tag}")
        k = (e.problem.driver, e.kind)
        counts[k] = counts.get(k, 0) + 1
    print(f"# {path}: {len(entries)} entries, {len({e.problem.canon() for e in entries})} problems")
    for (drv, kind), n in sorted(counts.items()):
        print(f"#   {drv:6s} {kind:6s} {n}")
    return 0


def cmd_show(a):
    from nkidnn.bench.problem import driver_module
    try:
        p = parse(a.problem)
    except ValueError as e:
        print(f"bad problem: {e}", file=sys.stderr)
        return 2
    m = driver_module(p.driver)
    print(p.canon())
    print("hash", p.hash())
    ws = m.wrongs(p.base())
    for n in sorted(ws):
        w = m.WRONGS[n]
        print(f"wrong {n}: default {w.default!r} ({w.doc})")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m nkidnn.bench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("problem")
    r.add_argument("--mode", default="sim", choices=["sim", "chip", "perf"])
    r.add_argument("--expect", default="auto", choices=["auto", "pass", "fail", "assert"])
    r.add_argument("--out", default=None, help="결과 JSONL 파일(기본: results.default_path())")
    r.add_argument("--no-record", action="store_true")
    r.add_argument("--json", action="store_true", help="마지막 줄에 'RESULT <json>'")
    g = sub.add_parser("gate")
    g.add_argument("suite")
    g.add_argument("--mode", default="sim", choices=["sim", "chip", "perf"])
    g.add_argument("-j", "--jobs", type=int, default=1)
    g.add_argument("--timeout", type=int, default=3600, help="문제 하나의 제한 시간(초)")
    g.add_argument("--out", default=None)
    g.add_argument("--filter", default=None, help="정규형에 이 문자열이 든 문제만(틀린 변형의 base는 함께)")
    li = sub.add_parser("list")
    li.add_argument("suite")
    sh = sub.add_parser("show")
    sh.add_argument("problem")
    a = ap.parse_args(argv)
    return {"run": cmd_run, "gate": cmd_gate, "list": cmd_list, "show": cmd_show}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
