"""python -m nkidnn.bench <명령>

    run "<문제>" [--mode sim|chip|perf] [--expect auto|pass|fail|assert] [--out 파일] [--no-record] [--json]
        [--torch-check] [--prepare] [--force] [--warmup N] [--iters N] [--rounds N] [--profile]
    gate <묶음 이름|파일> [--mode ...] [-j N] [--timeout 초] [--out 파일] [--filter 문자열] [--part K/N]
        [--torch-check auto|none|first|all] [--prepare] [--force] [--warmup N] [--iters N] [--rounds N] [--profile]
    list <묶음 이름|파일> [--part K/N]   묶음의 문제(정규형)와 기대를 출력한다(실행하지 않는다)
    show "<문제>"                  정규형, 해시, 이 문제에 걸 수 있는 틀린 변형
    denom ["<문제>" ...] [--suite 묶음] [--out 파일]
                                   모사 분모와 실제 torch BF16 분모의 대조(커널 없이, 인스턴스 CPU)

시뮬레이터(WSL):
    OMP_NUM_THREADS=1 bash scripts/sim.sh -m nkidnn.bench gate edges --mode sim -j 6
인스턴스(scripts/remote/bench.py가 입구, 칩을 쓰는 명령은 잠금 래퍼 안에서):
    NKIDNN_SRC=~/nkidnn/bench/src bash ~/nkidnn/remote/corerun.sh 0 bash ~/nkidnn/remote/run.sh \\
        ~/nkidnn/bench/remote/bench.py gate edges --mode chip --part 1/4
  잠금 래퍼 규칙(스펙 판정 26과 2026-12-08 주 세션 공지):
  - 일반 `corerun.sh <코어>` 호출 하나는 10분 안에 끝나게 나눈다. 측정 창(매시 0~10분, 30~40분 UTC)에 --perf가 줄을
    서면 새 일반 작업은 시작하지 않고, 돌던 일반 작업이 끝나야 측정이 시작한다. 문제가 많은 묶음은 --part K/N으로
    나눠 K = 1..N을 따로 부른다(틀린 변형과 그 base는 같은 조각에 들어간다). 묶음의 게이트 판정은 모든 조각이 0으로
    끝났을 때 통과다. 2026-12-08 칩 측정으로 edges(LNC 2 사례)는 4조각, wrong은 1조각이면 조각마다 몇 분이다.
  - 성능 확정은 nkidnn/bench/perf.py의 순서대로: --prepare(NEFF 만들기·검증)를 일반 잠금으로, 시간만
    `corerun.sh --perf <코어>`로 한 번에. --perf는 다음 측정 창까지 기다리므로 `trn2.sh job`으로 걸어 둔다.
종료 코드: run은 결과가 기대와 맞으면 0, 아니면 1. gate는 통과 0, 실패 1. 사용법 오류 2.
"""

import argparse
import os
import sys

from nkidnn.bench.problem import parse


def _prepare_env(p, mode="sim"):
    """nki를 import하기 전에 타깃과 LNC를 정한다. 다른 타깃(trn3 등)이 잡혀 있으면 멈춘다.

    sim은 문제의 LNC로 환경을 맞춘다. chip·perf는 런타임이 칩의 LNC(run.sh가 정한 값)로 돌아야 하므로 바꾸지 않고,
    문제의 LNC가 다르면 멈춘다(종료 코드 2).
    """
    tgt = os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE")
    if tgt is None:
        os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"
    elif tgt != "trn2":
        raise SystemExit(f"NEURON_PLATFORM_TARGET_OVERRIDE={tgt!r}; this project targets trn2 only")
    want = str(p.lnc)
    have = os.environ.get("NEURON_LOGICAL_NC_CONFIG")
    if mode != "sim":
        if have is not None and have != want:
            print(f"problem lnc={want} but this chip process runs NEURON_LOGICAL_NC_CONFIG={have}", file=sys.stderr)
            raise SystemExit(2)
    if "nki" in sys.modules and have != want:
        raise SystemExit(f"nki already imported with NEURON_LOGICAL_NC_CONFIG={have}, problem needs {want}")
    os.environ["NEURON_LOGICAL_NC_CONFIG"] = want


def _opts(a, **extra):
    o = {k: getattr(a, k) for k in ("prepare", "force", "warmup", "iters", "rounds", "profile")}
    o.update(extra)
    return o


def _perf_args(sp):
    sp.add_argument("--prepare", action="store_true", help="perf: NEFF를 만들고 검증만(시간을 재지 않는다)")
    sp.add_argument("--force", action="store_true", help="perf: 맞는 NEFF가 있어도 다시 컴파일")
    sp.add_argument("--warmup", type=int, default=5)
    sp.add_argument("--iters", type=int, default=20)
    sp.add_argument("--rounds", type=int, default=5)
    sp.add_argument("--profile", action="store_true", help="perf: 트레이스를 떠서 neuron-explorer 요약을 남긴다")


def cmd_run(a):
    from nkidnn.bench import core, results
    try:
        p = parse(a.problem)
    except ValueError as e:
        print(f"bad problem: {e}", file=sys.stderr)
        return 2
    _prepare_env(p, a.mode)
    rec = core.run_problem(p, a.mode, a.out, _opts(a, torch_check=a.torch_check))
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
        ok, _ = gate(a.suite, a.mode, a.jobs, a.timeout, a.out, a.filter, log=lambda s: print(s, flush=True),
                     opts=_opts(a, torch_check=a.torch_check), part=a.part)
    except (ValueError, FileNotFoundError) as e:
        print(f"bad suite: {e}", file=sys.stderr)
        return 2
    return 0 if ok else 1


def cmd_list(a):
    from nkidnn.bench.gate import load_suite, parse_part, select_part
    try:
        path, entries = load_suite(a.suite)
        if a.part:
            entries = select_part(entries, *parse_part(a.part))
    except (ValueError, FileNotFoundError) as e:
        print(f"bad suite: {e}", file=sys.stderr)
        return 2
    counts = {}
    for e in entries:
        tag = {"normal": "", "base": f"  (auto: {e.note})", "xfail": f"  xfail {e.note}",
               "assert": f"  expect_assert {e.note}", "wrong": "  (expect FAIL, base must PASS)"}[e.kind]
        if e.expect_ms is not None:
            tag += f"  expect_ms {e.expect_ms} +-{100 * e.ms_tol:g}%"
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


def cmd_denom(a):
    """모사 분모와 실제 torch BF16 분모의 대조(커널 없이, 인스턴스 CPU). 모두 |r-1| <= 0.05면 0."""
    from nkidnn.bench import core, results
    try:
        probs = [parse(t) for t in a.problem]
        if a.suite:
            from nkidnn.bench.gate import load_suite
            probs += [e.problem for e in load_suite(a.suite)[1]]
    except (ValueError, FileNotFoundError) as e:
        print(f"bad problem or suite: {e}", file=sys.stderr)
        return 2
    # 입력과 기준은 wrong·lnc와 무관하다: 그 둘을 뺀 문제마다 한 번
    seen, uniq = set(), []
    for p in probs:
        b = p.base()
        key = b.canon().replace(f",lnc={b.lnc}", "")
        if key not in seen:
            seen.add(key)
            uniq.append(b)
    ok_all = True
    for p in uniq:
        d = core.denom_check(p)
        ok_all = ok_all and d["ok"]
        for name, o in d["outputs"].items():
            print(f"{'OK ' if o['ok'] else 'OFF'} {p.canon()} [{name}]  e_emul {o['e_emul']:.4e}  "
                  f"e_torch {o['e_torch']:.4e}  emul/torch {o['emul_over_torch']:.4f}  "
                  f"rel(emul, torch) {o['emul_vs_torch_rel']:.3e}  torch {d['sec_torch']:.1f}s", flush=True)
        if a.out:
            rec = results.base_record(p, "denom")
            rec["denom_check"] = d
            results.append(rec, a.out)
    return 0 if ok_all else 1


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
    r.add_argument("--torch-check", action="store_true", help="분모 대조(실제 torch BF16, 인스턴스 CPU)를 함께")
    _perf_args(r)
    g = sub.add_parser("gate")
    g.add_argument("suite")
    g.add_argument("--mode", default="sim", choices=["sim", "chip", "perf"])
    g.add_argument("-j", "--jobs", type=int, default=1, help="sim 모드의 병렬 수(chip·perf는 한 프로세스에서 차례로)")
    g.add_argument("--timeout", type=int, default=3600, help="sim 모드에서 문제 하나의 제한 시간(초)")
    g.add_argument("--out", default=None)
    g.add_argument("--filter", default=None, help="정규형에 이 문자열이 든 문제만(틀린 변형의 base는 함께)")
    g.add_argument("--part", default=None, help="K/N: 묶음의 K번째 조각만(칩 작업 하나를 10분 안에 끝내려고)")
    g.add_argument("--torch-check", default="auto", choices=["auto", "none", "first", "all"],
                   help="분모 대조: auto(chip이면 드라이버마다 첫 큰 문제, 아니면 안 함), first, all, none")
    _perf_args(g)
    li = sub.add_parser("list")
    li.add_argument("suite")
    li.add_argument("--part", default=None, help="K/N: 그 조각만 출력")
    sh = sub.add_parser("show")
    sh.add_argument("problem")
    de = sub.add_parser("denom")
    de.add_argument("problem", nargs="*")
    de.add_argument("--suite", default=None, help="묶음의 모든 문제(wrong·lnc를 뺀 base마다 한 번)")
    de.add_argument("--out", default=None, help="결과 JSONL 파일(주면 기록한다)")
    a = ap.parse_args(argv)
    return {"run": cmd_run, "gate": cmd_gate, "list": cmd_list, "show": cmd_show, "denom": cmd_denom}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
