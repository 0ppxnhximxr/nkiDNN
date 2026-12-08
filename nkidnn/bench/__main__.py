"""python -m nkidnn.bench <명령>

    run "<문제>" [--mode sim|chip|perf|neff] [--stage prep|run|judge|all] [--expect auto|pass|fail|assert] [--out 파일]
        [--no-record] [--json]
        [--torch-check] [--prepare] [--force] [--warmup N] [--iters N] [--rounds N] [--profile]
    gate <묶음 이름|파일> [--mode sim|chip|perf|neff] [--stage ...] [-j N] [--timeout 초] [--out 파일] [--filter 문자열]
        [--part K/N]
        [--torch-check auto|none|first|all] [--prepare] [--force] [--warmup N] [--iters N] [--rounds N] [--profile]
        [--golden-save [이름]] [--golden 이름] [--golden-overwrite] [--golden-mixed] [--skip-golden-only]
    list <묶음 이름|파일> [--part K/N]   묶음의 문제(정규형)와 기대를 출력한다(실행하지 않는다)
    show "<문제>"                  정규형, 해시, 이 문제에 걸 수 있는 틀린 변형
    denom ["<문제>" ...] [--suite 묶음] [--out 파일]
                                   모사 분모와 실제 torch BF16 분모의 대조(커널 없이, 인스턴스 CPU)
    compare --suite 묶음 [--mode ...] [--old 커밋] [--new 커밋] [--results 파일]
                                   같은 문제의 두 기록(판정, 비율, 출력 바이트, 시간) 대조
  golden(회귀 비교, nkidnn/bench/golden.py): 기준 커밋에서 `gate <묶음> --golden-save`로 출력 해시를 기록하고, 나중에
  `gate <묶음> --golden <이름>`으로 바이트 대조한다. fp32 잔차 구성의 회귀 기준은 수치 판정과 이 바이트 대조 둘이다.
  fp32 잔차의 bf16 반올림(xround: 잔차 입력, outround: 출력)은 수치 판정이 거른다: 잔차를 다시 쓰는 커널(ffn, back,
  cross)은 res=fp32의 기본 inp=big에서, front는 토큰별 공통 이동이 큰 inp=shift에서(golden이 없는 MOSS에서도).
  기준은 조용히 바뀌지 않는다: 이름을 주지 않았는데 커밋을 모르거나 작업 트리가 더러우면 저장을 거부하고, 이미 기록된
  문제를 다른 코드로 덮어쓰려면 --golden-overwrite가 있어야 한다(golden.py). golden_only 줄은 --golden 없이는 돌지
  않고 종료 코드 3이다(--skip-golden-only로 명시적으로 뺄 때만 0).

시뮬레이터(WSL):
    OMP_NUM_THREADS=1 bash scripts/sim.sh -m nkidnn.bench gate edges --mode sim -j 6
인스턴스(scripts/remote/bench.py가 입구, 칩을 쓰는 명령은 잠금 래퍼 안에서):
    NKIDNN_SRC=~/nkidnn/bench/src bash ~/nkidnn/remote/corerun.sh 0 bash ~/nkidnn/remote/run.sh \\
        ~/nkidnn/bench/remote/bench.py gate edges --mode chip --part 1/4
  잠금 래퍼 규칙(스펙 판정 26과 2026-12-08 주 세션 공지):
  - 일반 `corerun.sh <코어>` 호출 하나는 10분 안에 끝나게 나눈다. 측정 창(매시 0~10분, 30~40분 UTC)에 --perf가 줄을
    서면 새 일반 작업은 시작하지 않고, 돌던 일반 작업이 끝나야 측정이 시작한다. 문제가 많은 묶음은 --part K/N으로
    나눠 K = 1..N을 따로 부른다(틀린 변형과 그 base는 같은 조각에 들어간다). 묶음의 게이트 판정은 아래 "종료 코드"의
    조각 규칙을 따른다. 2026-12-08 칩 측정으로 edges(LNC 2 사례)는 4조각이면 조각마다 몇 분이다.
  - 성능 확정은 nkidnn/bench/perf.py의 순서대로: --prepare(NEFF 만들기·검증)를 일반 잠금으로, 시간만
    `corerun.sh --perf <코어>`로 한 번에. --perf는 다음 측정 창까지 기다리므로 `trn2.sh job`으로 걸어 둔다.
  - 큰 문제(호출 하나가 잠금 안에서 10분을 넘는 것)는 --mode neff로 걸음을 나눈다(nkidnn/bench/staged.py). 잠금을 쥐는
    것은 칩 실행 걸음뿐이다(세 걸음에 같은 --out을 쓴다. scripts/remote/bench_staged.sh가 차례로 부른다):
        bash ~/nkidnn/remote/run.sh ~/nkidnn/bench/remote/bench.py gate moss --mode neff --stage prep      # 잠금 없이
        NKIDNN_SRC=... bash ~/nkidnn/remote/corerun.sh 0 bash ~/nkidnn/remote/run.sh \\
            ~/nkidnn/bench/remote/bench.py gate moss --mode neff --stage run                             # 잠금 안
        bash ~/nkidnn/remote/run.sh ~/nkidnn/bench/remote/bench.py gate moss --mode neff --stage judge     # 잠금 없이
    prep·run 걸음의 종료 코드는 0(모두 준비·실행, 커널 assert 포함), 1(오류), 3(문제 없음)이고 게이트 판정은 judge다.
종료 코드: run은 결과가 기대와 맞으면 0, 아니면 1, 사용법 오류 2.
  gate(자세한 조건은 nkidnn/bench/gate.py의 "종료 코드"):
    0 통과(SKIP이 아닌 줄이 하나 이상이고 실패 없음)   1 실패(GATE_FAIL 꼬리표, UNJUDGED 포함)   2 사용법 오류
    3 판정한 것이 없음(고른 줄 없음, 모든 줄 SKIP, 또는 틀린 변형이 SKIP)
    4 시간 미확정(perf 모드에서 expect_ms 줄을 --perf 잠금 밖에서 쟀다, PERF_INFO)
    5 빈 조각(--part K/N이 고른 줄이 없다. 묶음의 무리 수가 N보다 적을 때)
  --part로 나눠 부른 묶음은 모든 조각이 0 또는 5로 끝나고 0이 하나 이상일 때 통과다. 3, 4는 통과가 아니다.

이 도구가 원리상 잡지 못하는 것(2026-12-08 적대 리뷰에서 확인한 누락 포함). 판정은 출력의 상대 L2 비율(분모는 PyTorch
BF16 모사의 오차)과 128토큰 타일의 최악값이다. 그래서 아래는 통과할 수 있다.
- res=bf16이고 잔차가 클 때(inp=big): bf16 출력의 오차를 잔차의 반올림이 좌우해 갱신항의 오류가 묻힌다. 리뷰에서 통과한
  변형: 특징 하나의 갱신 빠짐, 마지막 부분 타일의 갱신 x 1.25, gate x 1.1, cross의 gate x 1.5, shift 빠짐, 샘플 사이의
  변조 뒤바뀜. 갱신항의 오류는 res=bf16이면 inp=bal(기본)로, 실제 크기의 잔차는 res=fp32(기본 inp=big)로 본다. res=fp32
  출력은 잔차 반올림이 없어 같은 종류의 오류(gate x 1.05, 특징 하나의 갱신 빠짐, 마지막 타일 x 1.02)와 bf16 반올림(잔차
  입력 xround, 출력 outround)이 수치로 걸린다(suites/wrong.txt).
- front(res=fp32)가 잔차를 bf16으로 읽는 오류는 입력 분포에 따라 보이거나 묻힌다. 원인은 출력 dtype이 아니라 입력의
  토큰별 공통 이동이다: LayerNorm은 공통 이동을 fp32에서 정확히 지우지만 bf16 반올림은 이동의 크기만큼 정밀도를 잃는다.
  inp=big(공통 이동 약 50)에서는 묻히고(시뮬레이터, D 256, L 4173, B 2: 비율 q 0.66 -> 0.75, v 0.87 -> 0.99), inp=shift
  (공통 이동 8192)에서는 걸린다(q 15.3, v 20.2. 정상 커널은 0.869 그대로). 그래서 front의 xround는 inp=shift로 본다.
  공통 이동이 작은 실제 입력에서 생긴 같은 종류의 오류는 수치로 보이지 않을 수 있다.
- 128토큰 타일 안의 원소 몇 개의 손상: 상대 L2가 타일의 원소 수로 희석된다(리뷰: 원소 1개는 통과, 8개부터 걸렸다). 원소
  단위의 최대 오차 판정은 없다.
- 정규화 eps의 오류: 단위 크기 입력에서는 분산(약 1)이 eps(1e-6)보다 훨씬 커서 보이지 않는다(리뷰: LayerNorm eps 1e-6 ->
  1e-2가 통과). eps는 inp=tiny(잔차와 q·k 가중치 x 2^-10. 분산과 q·k 제곱 평균이 eps 근처)에서 본다(wrong 묶음의 eps,
  normeps).
- 타일 판정의 분모는 커널 자신의 전체 오차다(최악 타일 <= 2 x 전체 오차). 커널의 전체 오차가 크면 국소 오류도 그만큼
  커야 걸리고, 전체에 퍼진 오류는 타일 판정이 아니라 비율 판정만 본다.
- res=bf16, out=fp32(검증용 fp32 출력)는 판정을 엄하게 만들지 않는다. 출력은 같은 상대 L2로 보고 갱신항 비율은
  참고값(upd_judged False)이다. 갱신항을 판정에 넣으려면 res=fp32를 쓴다.
- 틀린 변형은 판정이 그 오류를 거르는지 보는 음성 대조다. 커널 안의 다른 종류의 오류를 대신 보증하지 않는다.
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
    for k in ("golden_save", "golden"):
        if getattr(a, k, None) is not None:
            o[k] = getattr(a, k)
    if getattr(a, "stage", None):
        o["stage"] = a.stage
    for k in ("golden_overwrite", "golden_mixed", "skip_golden_only"):
        if getattr(a, k, False):
            o[k] = True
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
        code, _ = gate(a.suite, a.mode, a.jobs, a.timeout, a.out, a.filter, log=lambda s: print(s, flush=True),
                       opts=_opts(a, torch_check=a.torch_check), part=a.part)
    except (ValueError, FileNotFoundError) as e:
        print(f"bad suite: {e}", file=sys.stderr)
        return 2
    return code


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
               "assert": f"  expect_assert {e.note}", "wrong": "  (expect FAIL, base must PASS)",
               "todo": f"  todo {e.note}", "record": f"  record {e.note}"}[e.kind]
        if e.golden_only:
            tag += "  golden_only"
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


def cmd_compare(a):
    from nkidnn.bench.compare import compare
    from nkidnn.bench.gate import load_suite
    try:
        _, entries = load_suite(a.suite)
    except (ValueError, FileNotFoundError) as e:
        print(f"bad suite: {e}", file=sys.stderr)
        return 2
    seen, probs = set(), []
    for e in entries:
        if e.problem.get("wrong") is None and e.problem.canon() not in seen:
            seen.add(e.problem.canon())
            probs.append(e.problem)
    compare(probs, a.mode, a.results, a.old, a.new, log=lambda s: print(s, flush=True))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m nkidnn.bench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("problem")
    r.add_argument("--mode", default="sim", choices=["sim", "chip", "perf", "neff"])
    r.add_argument("--expect", default="auto", choices=["auto", "pass", "fail", "assert"])
    r.add_argument("--out", default=None, help="결과 JSONL 파일(기본: results.default_path())")
    r.add_argument("--no-record", action="store_true")
    r.add_argument("--json", action="store_true", help="마지막 줄에 'RESULT <json>'")
    r.add_argument("--torch-check", action="store_true", help="분모 대조(실제 torch BF16, 인스턴스 CPU)를 함께")
    _perf_args(r)
    r.add_argument("--stage", default=None, choices=["prep", "run", "judge", "all"],
                   help="neff 모드의 걸음(nkidnn/bench/staged.py). 기본 all")
    g = sub.add_parser("gate")
    g.add_argument("suite")
    g.add_argument("--mode", default="sim", choices=["sim", "chip", "perf", "neff"])
    g.add_argument("-j", "--jobs", type=int, default=1, help="sim 모드의 병렬 수(chip·perf는 한 프로세스에서 차례로)")
    g.add_argument("--timeout", type=int, default=3600, help="sim 모드에서 문제 하나의 제한 시간(초)")
    g.add_argument("--out", default=None)
    g.add_argument("--filter", default=None,
                   help="정규형에 이 문자열이 든 줄만(남는 틀린 변형의 base는 보통 줄이든 자동 base든 함께)")
    g.add_argument("--part", default=None, help="K/N: 묶음의 K번째 조각만(칩 작업 하나를 10분 안에 끝내려고)")
    g.add_argument("--golden-save", nargs="?", const=True, default=None, metavar="NAME",
                   help="출력 해시를 golden/<NAME>에 기록(이름을 빼면 커밋 앞 12자리)")
    g.add_argument("--golden", default=None, metavar="NAME", help="golden/<NAME>과 출력 바이트를 대조")
    g.add_argument("--golden-overwrite", action="store_true",
                   help="--golden-save가 이미 기록된 문제(다른 코드, 다른 바이트)를 새 값으로 바꾸게 한다(명시적으로만)")
    g.add_argument("--golden-mixed", action="store_true",
                   help="--golden-save가 다른 코드 판의 기록이 있는 이름에 쓰게 한다(명시적으로만. 기본은 거부)")
    g.add_argument("--skip-golden-only", action="store_true",
                   help="--golden 없이 돌 때 golden_only 줄을 명시적으로 뺀다(없으면 그 줄 때문에 종료 코드 3)")
    g.add_argument("--torch-check", default="auto", choices=["auto", "none", "first", "all"],
                   help="분모 대조: auto(chip이면 드라이버마다 첫 큰 문제, 아니면 안 함), first, all, none")
    _perf_args(g)
    g.add_argument("--stage", default=None, choices=["prep", "run", "judge", "all"],
                   help="neff 모드의 걸음: prep(컴파일, 잠금 없이), run(칩 실행, 잠금 안), judge(판정, 잠금 없이), all")
    li = sub.add_parser("list")
    li.add_argument("suite")
    li.add_argument("--part", default=None, help="K/N: 그 조각만 출력")
    sh = sub.add_parser("show")
    sh.add_argument("problem")
    de = sub.add_parser("denom")
    de.add_argument("problem", nargs="*")
    de.add_argument("--suite", default=None, help="묶음의 모든 문제(wrong·lnc를 뺀 base마다 한 번)")
    de.add_argument("--out", default=None, help="결과 JSONL 파일(주면 기록한다)")
    co = sub.add_parser("compare")
    co.add_argument("--suite", required=True)
    co.add_argument("--mode", default="chip", choices=["sim", "chip", "perf", "neff"])
    co.add_argument("--old", default=None, help="old 기록의 커밋 앞자리(없으면 커널 소스가 다른 직전 기록)")
    co.add_argument("--new", default=None, help="new 기록의 커밋 앞자리(없으면 가장 최근)")
    co.add_argument("--results", default=None, help="결과 JSONL 파일(기본: results.default_path())")
    a = ap.parse_args(argv)
    return {"run": cmd_run, "gate": cmd_gate, "list": cmd_list, "show": cmd_show, "denom": cmd_denom,
            "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
