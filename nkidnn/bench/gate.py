"""게이트: 묶음(suite) 하나를 돌려 기대와 맞는지 본다. 종료 코드가 판정이다(EXIT_*, 아래 "종료 코드").

묶음 파일(nkidnn/bench/suites/<이름>.txt 또는 경로): 한 줄에 문제 하나, `#` 뒤는 주석.
    <문제>                              기대: PASS(커널이 돌고 판정 통과)
    <문제>  xfail <이유>                기대: 판정 FAIL(알려진 결함). PASS면 XPASS로 게이트 실패, assert·오류도 실패
    <문제>  expect_assert [<문구>]      기대: 커널 쪽 AssertionError(문구가 있으면 메시지에 들어 있어야 한다)
    <문제>  expect_ms <ms> [<허용 비율>] 기대: PASS, 그리고 perf 모드에서 --perf 잠금 안이면 디바이스 시간 중앙값이
                                        기대값의 +-허용 비율(기본 0.02) 안(PERF_OK, 벗어나면 PERF_OFF로 게이트 실패).
                                        잠금 밖에서 잰 시간은 PERF_INFO(참고값). 실패 꼬리표는 아니지만 게이트는
                                        종료 코드 4(시간 미확정)로 끝난다
    <문제>  todo <태스크>               아직 없는 기능(커널 인자가 없음 등). PASS가 아니면 TODO(게이트 실패 아님),
                                        PASS면 TODO_PASS로 게이트 실패(기능이 들어왔으니 todo를 지우라는 뜻)
    <문제>  record [<메모>]             판정과 무관하게 기록만 한다(RECORD, 게이트 실패 아님. 틀린 변형이어도 base를
                                        돌리지 않는다). 오차가 얼마나 느는지 남기는 용도(ffn_glu의 s1p16)
    <문제 + wrong=이름[:인자]>          틀린 변형. 기대: 변형은 판정 FAIL, 같은 문제의 변형 없는 판(base)은 PASS.
                                        base는 게이트가 자동으로 더 돌린다. 변형이 PASS면 MISSED, base가 PASS가
                                        아니면 BASEFAIL로 게이트 실패(base가 원래 틀려서 걸린 것을 변형이 걸렀다고
                                        세지 않는다). --golden이 있으면 base 기록과 바이트가 달라도 걸러진 것이다.
    <문제 + wrong=...>  golden_only     --golden이 있을 때만 판정할 수 있는 틀린 변형(수치 판정으로 가를 수 없는
                                        틀림, golden.py). --golden 없이 고르면 돌리지 않고 종료 코드 3(판정한 것
                                        없음)이다. --skip-golden-only를 주면 그 줄을 명시적으로 빼고 판정한다.
golden(회귀 비교, golden.py): --golden-save [이름]은 상태 ok인 문제의 출력 해시를 기록하고, --golden 이름은 같은 모드의
기록과 바이트 대조한다. 다르면 GOLDEN_DIFF, 기록이 없으면 NOGOLDEN으로 게이트 실패. 저장은 기준을 조용히 바꾸지
않는다: 이름을 정할 수 없으면(커밋 모름, 더러운 작업 트리) 거부, 이름에 다른 코드의 기록이 있으면 실행 전에 거부
(--golden-mixed만 허용), 기록된 문제를 바꾸려면 --golden-overwrite, 같은 코드인데 바이트가 다르면 쓰지 않고
GOLDEN_CONFLICT로 게이트 실패. neff 모드의 낡은 NEFF(걸음 사이에 코드가 바뀜)는 UNJUDGED라 저장되지 않는다.
실행 방식
- sim: 문제마다 하위 프로세스(`python -m nkidnn.bench run ... --json --no-record`)를 -j개까지 함께 띄운다. 그 환경에는
  문제의 LNC를 NEURON_LOGICAL_NC_CONFIG로 두고, OMP/OPENBLAS/MKL 스레드가 정해져 있지 않으면 1로 둔다(병렬
  시뮬레이터에서 BLAS 스레드가 겹치면 몇 배 느려진다).
- chip, perf: 한 프로세스에서 차례로 돈다(잠금 래퍼가 준 논리 코어 하나를 쓰고, eager 호출의 캐시를 프로세스 안에서
  같이 쓴다). 런타임의 LNC(run.sh가 정한 NEURON_LOGICAL_NC_CONFIG)와 다른 문제는 SKIP으로 남긴다(게이트 실패가
  아니다). -j와 --timeout은 쓰지 않는다.
- neff: 같은 한 프로세스 실행이지만 문제마다 걸음을 나눈다(--stage prep|run|judge|all, staged.py). prep·run 걸음은
  판정하지 않고 상태만 출력한다(_gate_stage). judge(또는 all) 걸음이 chip과 같은 꼬리표와 기록을 낸다.
- 분모 대조(chip 모드와 neff의 judge 걸음 기본): 드라이버마다 묶음 순서로 첫 문제(기대 PASS, 출력 원소 10^6개 이상, LNC가 맞는 것)에서
  실제 torch BF16(인스턴스 CPU)을 같이 돌려 모사 분모와 대조한다. |e_모사/e_torch - 1| > 0.05면 그 줄이 DENOM으로
  게이트 실패(스펙 판정 5).
기록은 부모 하나가 JSONL에 쓴다. 줄의 결과가 다 모이는 대로 바로 쓴다(중간에 끊겨도 끝난 줄은 남는다).

고르기
- --filter 문자열: 정규형에 그 문자열이 든 줄만. 남는 틀린 변형의 base는 묶음에 보통 줄로 적혀 있든 게이트가 자동으로
  더했든 함께 남긴다(base 없이 변형만 돌면 변형을 걸렀다고 셀 수 없다).
- --part K/N: select_part.
- 꼬리표를 달지 못한 줄(결과나 base 결과가 없음)은 UNJUDGED로 게이트 실패다. 틀린 변형이 잡히지 않은 채 0으로 끝나는
  길은 없다: 변형이 PASS면 MISSED, base가 PASS가 아니면 BASEFAIL, base가 없으면 UNJUDGED, 변형이 SKIP이거나
  golden_only라 돌지 않았으면 종료 코드 3(--skip-golden-only로 명시적으로 뺀 경우만 예외).

종료 코드(먼저 맞는 것)
    1 FAILED              GATE_FAIL 꼬리표가 하나라도 있다.
    5 EMPTY PART          --part K/N이 고른 줄이 없다(묶음의 무리 수가 N보다 적다). 다른 조각이 돌았으면 정상이다.
    3 NOTHING JUDGED      고른 줄이 없거나(--filter가 아무것도 안 고름, 빈 묶음), 모든 줄이 SKIP이거나, 틀린 변형이
                          하나라도 SKIP이거나, --golden 없이 고른 golden_only 줄이 있다(돌지 않은 변형은 거른 것이
                          아니다). 통과가 아니다.
    4 TIMING UNCONFIRMED  perf 모드에서 expect_ms 줄의 시간을 --perf 잠금 밖에서 쟀다(PERF_INFO). 정확성은 통과했어도
                          시간 판정을 하지 않았으므로 통과가 아니다. --prepare면 시간을 재지 않으므로 해당하지 않는다.
    0 PASSED              위에 해당하지 않고, SKIP이 아닌 줄이 하나 이상이다.
    2                     사용법 오류(__main__).
묶음을 --part로 나눠 부를 때, 묶음의 통과는 모든 조각이 0 또는 5로 끝나고 0이 하나 이상일 때다.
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
GATE_FAIL = {"FAIL", "ERROR", "ASSERT", "TIMEOUT", "CRASH", "XPASS", "MISSED", "BASEFAIL", "BADXFAIL", "NOASSERT",
             "DENOM", "PERF_OFF", "UNJUDGED", "GOLDEN_DIFF", "NOGOLDEN", "TODO_PASS", "GOLDEN_CONFLICT"}
EXIT_PASS, EXIT_FAIL, EXIT_USAGE, EXIT_NOTHING, EXIT_UNCONFIRMED, EXIT_EMPTY_PART = 0, 1, 2, 3, 4, 5
VERDICT = {EXIT_PASS: "PASSED", EXIT_FAIL: "FAILED", EXIT_NOTHING: "NOTHING JUDGED",
           EXIT_UNCONFIRMED: "TIMING UNCONFIRMED", EXIT_EMPTY_PART: "EMPTY PART"}
DENOM_MIN_ELEMENTS = 10 ** 6


@dataclass
class Entry:
    problem: object
    expect: str             # pass / fail / assert / todo / record
    kind: str               # normal / xfail / assert / todo / record / wrong / base(자동)
    note: str = ""
    lineno: int = 0
    expect_ms: float = None
    ms_tol: float = 0.02
    golden_only: bool = False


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
        elif marker == "todo":
            if not note:
                raise ValueError(f"{path}:{i}: todo needs a task name")
            e = Entry(p, "todo", "todo", note, i)
        elif marker == "record":
            e = Entry(p, "record", "record", note, i)
        elif marker == "golden_only":
            if p.get("wrong") is None or note:
                raise ValueError(f"{path}:{i}: golden_only is for a wrong variant and takes no argument")
            e = Entry(p, "fail", "wrong", "", i, golden_only=True)
        elif marker == "expect_ms":
            vals = note.split()
            try:
                ms = float(vals[0])
                tol = float(vals[1]) if len(vals) > 1 else 0.02
                if len(vals) > 2 or ms <= 0 or tol <= 0:
                    raise ValueError
            except (ValueError, IndexError):
                raise ValueError(f"{path}:{i}: expect_ms needs <ms> [<tolerance>]") from None
            e = Entry(p, "pass", "normal", "", i, ms, tol)
        elif rest:
            raise ValueError(f"{path}:{i}: unknown marker {rest!r} (xfail <reason> | expect_assert [<text>] | "
                             f"expect_ms <ms> [<tol>] | todo <task> | record [<note>] | golden_only)")
        elif p.get("wrong") is not None:
            e = Entry(p, "fail", "wrong", "", i)
        else:
            e = Entry(p, "pass", "normal", "", i)
        if e.kind in ("xfail", "assert", "todo") and p.get("wrong") is not None:
            raise ValueError(f"{path}:{i}: a wrong variant cannot carry {e.kind}")
        if e.expect_ms is not None and p.get("wrong") is not None:
            raise ValueError(f"{path}:{i}: a wrong variant cannot carry expect_ms")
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


# ----------------------------------------------------------------------------- 실행

def _child_env(p):
    env = dict(os.environ)
    env["NEURON_LOGICAL_NC_CONFIG"] = str(p.lnc)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(k, "1")
    root = str(results.repo_root())
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env, root


def run_child(p, mode, timeout, out_path):
    """하위 프로세스로 문제 하나 -> 기록(sim 모드)."""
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


def run_inproc(p, mode, out_path, opts):
    """이 프로세스에서 문제 하나 -> 기록(chip, perf 모드). 런타임의 LNC와 다른 문제는 skip."""
    have = os.environ.get("NEURON_LOGICAL_NC_CONFIG")
    if have is not None and have != str(p.lnc):
        rec = results.base_record(p, mode)
        rec.update(status="skip", verdict=None, msg=f"problem lnc={p.lnc}, runtime NEURON_LOGICAL_NC_CONFIG={have}",
                   sec_total=0.0)
        return rec
    t0 = time.time()
    rec = core.run_problem(p, mode, out_path, opts)
    rec["sec_wall"] = round(time.time() - t0, 1)
    return rec


def denom_targets(entries, mode):
    """분모 대조를 할 문제: 드라이버마다 묶음 순서로 첫 문제(기대 PASS, 출력 원소 10^6개 이상, LNC가 맞는 것)."""
    have = os.environ.get("NEURON_LOGICAL_NC_CONFIG")
    pick = {}
    for e in entries:
        p = e.problem
        if e.kind not in ("normal", "base") or p.driver in pick:
            continue
        if mode != "sim" and have is not None and str(p.lnc) != have:
            continue
        if core.out_elements(p) >= DENOM_MIN_ELEMENTS:
            pick[p.driver] = p.canon()
    return pick


def label(e, rec, base_rec=None, mode="sim", prepare=False, gold=None):
    """기대와 결과 -> 꼬리표. GATE_FAIL에 든 꼬리표면 게이트 실패.

    gold: --golden이 있으면 gold(problem, rec) -> golden.compare(...)의 결과를 내는 함수, 없으면 None.
    """
    oc = core.outcome(rec)
    if oc == "skip":
        return "SKIP"
    if oc == "unjudged":                # 판정할 수 없는 기록(neff의 낡은 NEFF 등): 줄의 종류와 무관하게 게이트 실패
        return "UNJUDGED"
    if e.kind == "todo":
        return "TODO_PASS" if oc == "pass" else "TODO"
    if e.kind == "record":
        return "RECORD"
    if e.kind == "xfail":
        return {"fail": "XFAIL", "pass": "XPASS"}.get(oc, "BADXFAIL")
    if e.kind == "assert":
        if oc != "assert":
            return "NOASSERT"
        return "ASSERT_OK" if (not e.note or e.note in (rec.get("msg") or "")) else "NOASSERT"
    if e.kind == "wrong":
        if oc not in ("pass", "fail"):
            return oc.upper()
        if base_rec is None or core.outcome(base_rec) != "pass":
            return "BASEFAIL"
        if oc == "fail":
            return "CAUGHT"
        if gold is not None:                       # 수치 판정은 통과: base 기록과 바이트가 다르면 걸러진 것
            c = gold(e.problem, rec)
            if not c["found"]:
                return "NOGOLDEN"
            if c["equal"] is False:
                return "CAUGHT_GOLDEN"
        return "MISSED"
    lb = {"pass": "PASS", "fail": "FAIL"}.get(oc, oc.upper())
    if lb != "PASS":
        return lb
    dc = rec.get("denom_check")
    if dc is not None and not dc["ok"]:
        return "DENOM"
    if gold is not None:
        c = gold(e.problem, rec)
        if not c["found"]:
            return "NOGOLDEN"
        if c["equal"] is False:
            return "GOLDEN_DIFF"
    if e.expect_ms is not None and mode == "perf" and not prepare:
        pf = rec.get("perf") or {}
        med = pf.get("median_ms")
        if med is None:
            return "ERROR"
        if pf.get("lock") != "exclusive":
            return "PERF_INFO"
        return "PERF_OK" if abs(med / e.expect_ms - 1.0) <= e.ms_tol else "PERF_OFF"
    return lb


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


def apply_filter(entries, filt):
    """정규형에 filt가 든 줄만 남긴다. 남는 틀린 변형의 base는 종류(보통 줄, 자동 base)와 무관하게 함께 남긴다."""
    keep = [filt in e.problem.canon() for e in entries]
    bases = {e.problem.base().canon() for e, k in zip(entries, keep) if k and e.kind == "wrong"}
    return [e for e, k in zip(entries, keep)
            if k or (e.kind in ("normal", "base") and e.expect == "pass" and e.problem.canon() in bases)]


def missing_bases(entries):
    """base가 고른 줄에 없는 틀린 변형 줄(있으면 도구 결함)."""
    have = {e.problem.canon() for e in entries if e.kind in ("normal", "base") and e.expect == "pass"}
    return [e for e in entries if e.kind == "wrong" and e.problem.base().canon() not in have]


def exit_code(entries, labels, selected_before_part, held=0):
    """꼬리표 -> 종료 코드(모듈 설명 "종료 코드"). held: 돌리지 않은 golden_only 줄 수(명시적으로 뺀 것은 0)."""
    if any(lb in GATE_FAIL for lb in labels):
        return EXIT_FAIL
    if not entries:
        return EXIT_EMPTY_PART if selected_before_part else EXIT_NOTHING
    if held or all(lb == "SKIP" for lb in labels) or \
            any(e.kind == "wrong" and lb == "SKIP" for e, lb in zip(entries, labels)):
        return EXIT_NOTHING
    if any(lb == "PERF_INFO" for lb in labels):
        return EXIT_UNCONFIRMED
    return EXIT_PASS


def parse_part(text):
    """'K/N' -> (K, N), 1 <= K <= N."""
    try:
        k, n = (int(v) for v in text.split("/"))
    except ValueError:
        raise ValueError(f"--part must look like K/N, got {text!r}") from None
    if not 1 <= k <= n:
        raise ValueError(f"--part {text}: need 1 <= K <= N")
    return k, n


def select_part(entries, k, n):
    """묶음을 N조각으로 나눠 K번째만 남긴다. 틀린 변형과 그 base는 같은 조각에 둔다(같은 base를 쓰는 줄끼리 한 무리).

    무리를 묶음 순서로 번호 매겨 번호 % N == K-1인 것을 고른다(드라이버와 크기가 조각마다 고루 섞인다).
    """
    groups = []
    index = {}
    for e in entries:
        key = e.problem.base().canon()
        if key not in index:
            index[key] = len(groups)
            groups.append([])
        groups[index[key]].append(e)
    return [e for i, g in enumerate(groups) if i % n == k - 1 for e in g]


def _gate_stage(name, part, path, entries, probs, stage, out_path, opts, log):
    """mode neff의 prep·run 걸음: 문제마다 컴파일 또는 칩 실행만 하고 판정하지 않는다(판정은 judge 걸음).

    결과 기록(JSONL)에는 쓰지 않는다(걸음의 상태는 staged.py의 폴더에 남는다). 종료 코드: 0(모든 문제가 ok, 커널
    assert, 또는 run에서 준비 실패로 건너뜀. todo 줄만 있는 문제는 오류여도 된다), 1(그 밖의 오류), 3(고른 문제 없음)."""
    from nkidnn.bench import staged
    log(f"gate {name}{f' part {part}' if part else ''} ({path}), mode neff, stage {stage}, {len(probs)} problems "
        f"-> {staged.root(out_path)}")
    t0 = time.time()
    counts, bad = {}, []
    todo_only = {c for c in probs if all(e.kind == "todo" for e in entries if e.problem.canon() == c)}
    for i, (c, p) in enumerate(probs.items(), 1):
        rec = run_inproc(p, "neff", out_path, dict(opts, stage=stage, torch_check=False))
        st = rec.get("status") or "crash"
        counts[st] = counts.get(st, 0) + 1
        log(f"[{i:3d}/{len(probs)}] {core.summary_line(rec)}" + ("  [todo]" if c in todo_only else ""))
        if st == "stale" or (st not in ("ok", "assert", "skip") and c not in todo_only):
            bad.append(rec)                 # todo 줄은 아직 없는 기능이라 오류도 되지만, 낡은 준비(stale)는 늘 실패
    code = EXIT_NOTHING if not probs else (EXIT_FAIL if bad else EXIT_PASS)
    log("")
    log(f"gate {name}{f' part {part}' if part else ''} stage {stage}: "
        f"{'DONE' if code == EXIT_PASS else VERDICT[code]}  problems {len(probs)}  wall {time.time() - t0:.0f}s")
    log("  " + ("  ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "(no problems)"))
    for r in bad:
        log(f"  failed: {core.summary_line(r)}")
    return code, []


def gate(name, mode="sim", jobs=1, timeout=3600, out_path=None, filt=None, log=print, opts=None, part=None):
    """-> (종료 코드 EXIT_*, 줄 목록 [(Entry, 기록, 꼬리표)]).

    opts: torch_check("auto" chip 기본, "none", "all"), prepare·force·warmup·iters·rounds·profile(perf).
    part: 'K/N'이면 묶음의 K번째 조각만(select_part). 칩 작업 하나를 10분 안에 끝내려고 나눈다."""
    opts = dict(opts or {})
    path, entries = load_suite(name)
    from nkidnn.bench import golden
    gsave, gref = opts.pop("golden_save", None), opts.pop("golden", None)
    goverwrite = opts.pop("golden_overwrite", False)
    gmixed = opts.pop("golden_mixed", False)
    skip_go = opts.pop("skip_golden_only", False)
    if (goverwrite or gmixed) and not gsave:
        raise ValueError("--golden-overwrite and --golden-mixed need --golden-save")
    if gsave is True:
        gsave = golden.default_label()              # 이름을 정할 수 없으면 ValueError(사용법 오류)
    elif gsave:
        golden.check_name(gsave)
    if gsave and gref and gsave == gref:
        raise ValueError(f"--golden-save and --golden name the same record {gsave!r}")
    gold_index = golden.load(gref, out_path) if gref else None
    if gold_index is not None:
        def gold(p, rec):
            return golden.compare(gold_index, p, mode, rec)
    else:
        gold = None
    if filt:
        entries = apply_filter(entries, filt)
    selected_before_part = len(entries)
    if part:
        entries = select_part(entries, *parse_part(part))
    # golden_only 줄은 --golden이 있을 때만 판정할 수 있다. 없으면 돌리지 않고(그 base는 남는다) 종료 코드 3이다.
    # --skip-golden-only면 명시적으로 뺀 것이라 종료 코드에 넣지 않는다.
    held = [e for e in entries if e.golden_only and gold is None]
    entries = [e for e in entries if not (e.golden_only and gold is None)]
    orphans = missing_bases(entries)
    probs, tags = {}, {}
    for e in entries:
        probs.setdefault(e.problem.canon(), e.problem)
        if e.kind != "normal":
            tags.setdefault(e.problem.canon(), []).append(
                {"xfail": "[xfail]", "assert": "[expect_assert]", "wrong": "[wrong: expect FAIL]",
                 "base": "[base of wrong]", "todo": f"[todo {e.note}]", "record": "[record]"}[e.kind])
        if e.expect_ms is not None:
            tags.setdefault(e.problem.canon(), []).append(f"[expect {e.expect_ms} ms +-{100 * e.ms_tol:g}%]")
    stage = opts.get("stage") or ("all" if mode == "neff" else None)
    if stage is not None and mode != "neff":
        raise ValueError("--stage is for --mode neff")
    tc = opts.pop("torch_check", "auto")
    if tc == "auto":
        tc = "first" if mode == "chip" or (mode == "neff" and stage in ("judge", "all")) else "none"
    if mode == "neff" and stage in ("prep", "run"):
        tc = "none"
    targets = {}
    if tc == "first":
        targets = {c: d for d, c in denom_targets(entries, mode).items()}
    elif tc == "all":
        targets = {c: probs[c].driver for c in probs}
    out_path = Path(out_path) if out_path else results.default_path()
    inproc = mode in ("chip", "perf", "neff")
    if mode == "neff" and stage in ("prep", "run"):
        return _gate_stage(name, part, path, entries, probs, stage, out_path, opts, log)
    gold_have = None
    if gsave:                                           # 다른 코드의 기록을 덮어쓰려 하면 실행 전에 거부
        keys = {golden.key(e.problem, mode) for e in entries if e.kind != "wrong"}
        gold_have = golden.check_save(gsave, keys, results.code_hashes(), out_path, goverwrite, gmixed)
    log(f"gate {name}{f' part {part}' if part else ''} ({path}), mode {mode}, {len(entries)} entries, "
        f"{len(probs)} problems, "
        + ("in-process" if inproc else f"-j {jobs}")
        + (f", denominator check on {len(targets)} problem(s)" if targets else "")
        + (f", golden save -> {gsave}" if gsave else "") + (f", golden compare <- {gref}" if gref else ""))
    if held:
        log(f"  {len(held)} golden_only line(s) not run: they can be judged only with --golden"
            + (" (left out by --skip-golden-only)" if skip_go else " -> exit 3 unless --skip-golden-only")
            + ": lines " + ", ".join(str(e.lineno) for e in held))
    for e in orphans:
        log(f"  tool defect: wrong variant on line {e.lineno} has no base among the selected lines (-> UNJUDGED)")
    t0 = time.time()
    recs = {}
    labels = [None] * len(entries)
    done = [0]
    gstat = {"saved": 0, "same": 0, "conflict": 0}
    conflicts = set()

    def settle():
        """결과가 다 모인 줄에 꼬리표를 달고 바로 기록한다(중간에 끊겨도 끝난 줄은 남는다)."""
        for i, e in enumerate(entries):
            if labels[i] is not None:
                continue
            if e.problem.canon() not in recs:
                continue
            base_rec = None
            if e.kind == "wrong":
                base_rec = recs.get(e.problem.base().canon())
                if base_rec is None:
                    continue
            rec = recs[e.problem.canon()]
            lb = label(e, rec, base_rec, mode, opts.get("prepare", False),
                       gold if e.kind in ("normal", "base", "wrong") else None)
            if e.problem.canon() in conflicts and lb not in GATE_FAIL:
                lb = "GOLDEN_CONFLICT"                  # 같은 코드인데 기록과 바이트가 다르다(쓰지 않았다)
            labels[i] = lb
            g = {"suite": str(name), "part": part, "line": e.lineno, "expect": e.expect, "kind": e.kind,
                 "note": e.note, "label": lb, "gate_fail": lb in GATE_FAIL}
            if e.expect_ms is not None:
                g.update(expect_ms=e.expect_ms, ms_tol=e.ms_tol)
            if gold is not None and e.kind in ("normal", "base", "wrong"):
                g["golden"] = dict(gold(e.problem, rec), ref=gref)
            results.append(dict(rec, gate=g), out_path)

    def finish(p, rec):
        recs[p.canon()] = rec
        done[0] += 1
        if gsave:
            st = golden.save(gsave, p, mode, rec, gold_have, out_path, goverwrite)
            if st is not None:
                gstat[st] += 1
            if st == "conflict":
                conflicts.add(p.canon())
        tag = " ".join(tags.get(p.canon(), []))
        log(f"[{done[0]:3d}/{len(probs)}] {core.summary_line(rec)}" + (f"  {tag}" if tag else ""))
        settle()

    if inproc:
        for c, p in probs.items():                      # 묶음 순서
            o = dict(opts, torch_check=c in targets)
            finish(p, run_inproc(p, mode, out_path, o))
    else:
        if targets:
            raise ValueError("the denominator check runs in chip mode or with `denom` (needs torch)")
        order = sorted(probs.values(), key=_cost, reverse=True)
        with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
            futs = {ex.submit(run_child, p, mode, timeout, out_path): p for p in order}
            for f in as_completed(futs):
                finish(futs[f], f.result())
    wall = time.time() - t0
    settle()
    # 꼬리표를 달지 못한 줄(결과나 base 결과가 없다)은 UNJUDGED: 도구 결함이고 게이트 실패다
    for i, e in enumerate(entries):
        if labels[i] is not None:
            continue
        c = e.problem.canon()
        if c not in recs:
            r = results.base_record(e.problem, mode)
            r.update(status="unjudged", verdict=None, msg="no result for this line", sec_total=0.0)
            recs[c] = r
        labels[i] = "UNJUDGED"
        why = "its base was not run" if e.kind == "wrong" else "no result"
        g = {"suite": str(name), "part": part, "line": e.lineno, "expect": e.expect, "kind": e.kind,
             "note": e.note, "label": "UNJUDGED", "gate_fail": True, "why": why}
        results.append(dict(recs[c], gate=g), out_path)
    rows, counts, failed = [], {}, []
    for e, lb in zip(entries, labels):
        rec = recs.get(e.problem.canon(), {"problem": e.problem.canon(), "status": "skip"})
        counts[lb] = counts.get(lb, 0) + 1
        rows.append((e, rec, lb))
        if lb in GATE_FAIL:
            failed.append((e, rec, lb))
    code = exit_code(entries, labels, selected_before_part, 0 if skip_go else len(held))
    log("")
    log(f"gate {name}{f' part {part}' if part else ''}: {VERDICT[code]}  entries {len(entries)}  "
        f"wall {wall:.0f}s  -> {out_path}")
    log("  " + ("  ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "(no lines)"))
    by_drv = {}
    for e, rec, lb in rows:
        d = by_drv.setdefault(e.problem.driver, {})
        d[lb] = d.get(lb, 0) + 1
    for drv, d in sorted(by_drv.items()):
        log(f"  {drv:6s} " + "  ".join(f"{k} {v}" for k, v in sorted(d.items())))
    if gsave:
        log(f"golden: saved {gstat['saved']}, already recorded with the same bytes {gstat['same']}, "
            f"conflicting (not written) {gstat['conflict']} -> {golden.root(out_path) / gsave}"
            + (" (--golden-overwrite)" if goverwrite else ""))
    if gold is not None:
        n_eq = sum(1 for e, rec, lb in rows if e.kind in ("normal", "base") and rec.get("outputs_sha256")
                   and gold(e.problem, rec).get("equal") is True)
        log(f"golden: {n_eq} problem(s) byte-identical to {gref}")
    if tc == "first":
        drivers = sorted({e.problem.driver for e in entries})
        picked = {d: c for c, d in targets.items()}
        log("denominator check (emulation vs torch BF16 on the host CPU):")
        for drv in drivers:
            c = picked.get(drv)
            dc = recs.get(c, {}).get("denom_check") if c else None
            if dc is None:
                log(f"  {drv:6s} none ({'no problem with >= 1e6 output elements' if c is None else 'not run'})")
                continue
            r = ", ".join(f"{k} e_emul {o['e_emul']:.4e} e_torch {o['e_torch']:.4e} ratio {o['emul_over_torch']:.4f}"
                          for k, o in dc["outputs"].items())
            log(f"  {drv:6s} {'OK ' if dc['ok'] else 'OFF'} {c}: {r}")
    if failed:
        log("gate failures:")
        for e, rec, lb in failed:
            log(f"  {lb:8s} line {e.lineno}: {core.summary_line(rec)}")
            if lb == "BASEFAIL":
                log(f"           base: {core.summary_line(recs[e.problem.base().canon()])}")
            if lb == "GOLDEN_DIFF" and gold is not None:
                log(f"           golden: {gold(e.problem, rec)}")
            if lb == "GOLDEN_CONFLICT":
                log(f"           golden {gsave!r} already records other bytes for this problem from the same code "
                    f"(not overwritten; nondeterministic output?)")
            if lb == "UNJUDGED" and e.kind == "wrong":
                log("           the base of this wrong variant was not run (tool defect)")
    if code == EXIT_EMPTY_PART:
        log(f"part {part} selected no line ({selected_before_part} lines before splitting): exit {code}")
    elif code == EXIT_NOTHING:
        if not entries:
            log(f"no line selected{f' by --filter {filt!r}' if filt else ''}: nothing judged, exit {code}")
        else:
            why = []
            if all(lb == "SKIP" for lb in labels):
                why.append("every line was SKIP")
            sk = sum(1 for e, lb in zip(entries, labels) if lb == "SKIP" and e.kind == "wrong")
            if sk:
                why.append(f"{sk} wrong variant(s) SKIP (not run, so not caught)")
            if held and not skip_go:
                why.append(f"{len(held)} golden_only wrong variant(s) not run (no --golden)")
            log(f"nothing judged: {'; '.join(why)}, exit {code}")
    elif code == EXIT_UNCONFIRMED:
        n = sum(lb == "PERF_INFO" for lb in labels)
        log(f"{n} expect_ms line(s) timed outside the exclusive lock (PERF_INFO): timing unconfirmed, exit {code}")
    return code, rows
