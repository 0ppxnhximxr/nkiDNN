"""커널을 추적만 해서 NKI IR(MLIR)을 뽑고, 두 소스 트리의 IR이 같은지 본다. 칩도 컴파일러도 쓰지 않는다.

IR은 nki.compiler.frontend.source_to_mlir(추적 프런트엔드)의 출력에서 위치 정보(loc)를 뺀 글이다. 명령의 종류·
순서·피연산자·할당 순서가 모두 들어 있으므로, 두 트리의 IR이 같으면 같은 커널이다(컴파일과 칩 실행이 같다).
리팩터가 커널을 바꾸지 않았다는 증거로 쓴다(K1 트랙: 예산 상수, 계획 함수, 정규화 조각 이동).

    # 시뮬레이터 환경(WSL). 트리마다 한 번씩 뽑고 비교한다.
    NKIDNN_SRC=<트리> bash scripts/sim.sh scripts/remote/k1_ir.py dump anima suite:edges suite:wrong --out a.jsonl -j 6
    bash scripts/sim.sh scripts/remote/k1_ir.py diff base.jsonl new.jsonl

구성 이름과 목록은 k1_cases.py. 커널이 assert로 멈추면 그 메시지를 기록한다(같은 assert여야 같다고 본다).
--save <폴더>를 주면 IR 글을 구성마다 파일로 남긴다(다를 때 diff로 본다).
"""

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))


def _src():
    src = os.environ.get("NKIDNN_SRC")
    if not src:
        raise SystemExit("set NKIDNN_SRC to the source tree (the folder that holds nkidnn/)")
    return os.path.abspath(os.path.expanduser(src))


def _setup_path():
    src = _src()
    if src not in sys.path:
        sys.path.insert(0, src)
    if HERE not in sys.path:
        sys.path.insert(1, HERE)
    return src


def _safe(name):
    return "".join(c if c.isalnum() or c in "-_.=" else "_" for c in name)[:180]


def cmd_one(a):
    _setup_path()
    import k1_cases
    rec = {"case": a.name, "src": _src()}
    t0 = time.time()
    try:
        kern, args, kw, lnc = k1_cases.build(a.name)
        from nki.compiler.frontend import FrontendKind, source_to_mlir
        res = source_to_mlir(kern, *args, target="trn2", lnc=lnc, frontend=FrontendKind.TRACER, **kw)
        buf = io.StringIO()
        res.module.operation.print(file=buf, enable_debug_info=False, use_local_scope=True)
        txt = buf.getvalue()
        rec.update(status="ok", sha=hashlib.sha256(txt.encode()).hexdigest(), chars=len(txt),
                   ops=txt.count(" = nisa."))
        if a.save:
            os.makedirs(a.save, exist_ok=True)
            with open(os.path.join(a.save, _safe(a.name) + ".mlir"), "w") as f:
                f.write(txt)
    except AssertionError as e:
        rec.update(status="assert", msg=str(e)[:400])
    except Exception as e:  # noqa: BLE001
        rec.update(status="error", exc=type(e).__name__, msg=str(e)[:400])
    rec["sec"] = round(time.time() - t0, 2)
    print("K1IR " + json.dumps(rec, ensure_ascii=False), flush=True)
    return 0


def _run_child(name, lnc, save, timeout):
    env = dict(os.environ)
    env["NEURON_LOGICAL_NC_CONFIG"] = str(lnc)
    env.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    env.setdefault("OMP_NUM_THREADS", "1")
    cmd = [sys.executable, os.path.abspath(__file__), "one", name] + (["--save", save] if save else [])
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"case": name, "status": "timeout"}
    for line in p.stdout.splitlines():
        if line.startswith("K1IR "):
            return json.loads(line[5:])
    return {"case": name, "status": "crash", "rc": p.returncode, "tail": (p.stderr or p.stdout)[-600:]}


def cmd_dump(a):
    _setup_path()
    import k1_cases
    todo = []
    for w in a.which:
        for n in k1_cases.names(w, _src()):
            if n not in todo:
                todo.append(n)
    if a.filter:
        todo = [n for n in todo if a.filter in n]
    lncs = {n: k1_cases.lnc_of(n) for n in todo}
    t0 = time.time()
    out = []
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        futs = [ex.submit(_run_child, n, lncs[n], a.save, a.timeout) for n in todo]
        for i, f in enumerate(futs):
            r = f.result()
            out.append(r)
            tag = r.get("sha", "")[:12] if r.get("status") == "ok" else r.get("msg", r.get("tail", ""))[:100]
            print(f"[{i + 1}/{len(todo)}] {r['status']:6s} {r['case']}  {tag}", flush=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    bad = [r for r in out if r["status"] not in ("ok", "assert")]
    print(f"done {len(out)} cases in {time.time() - t0:.0f}s, {len(bad)} error/timeout/crash -> {a.out}")
    return 1 if bad else 0


def _load(path):
    with open(path, encoding="utf-8") as f:
        return {r["case"]: r for r in (json.loads(x) for x in f if x.strip())}


def _key(r):
    if r is None:
        return None
    if r["status"] == "ok":
        return ("ok", r["sha"])
    return (r["status"], r.get("msg"))


def cmd_diff(a):
    A, B = _load(a.a), _load(a.b)
    same = diff = 0
    for n in A:
        if n not in B:
            continue
        if _key(A[n]) == _key(B[n]):
            same += 1
            if a.verbose:
                print(f"SAME  {n}  {_key(A[n])[0]}")
        else:
            diff += 1
            print(f"DIFF  {n}\n      a: {_key(A[n])}\n      b: {_key(B[n])}")
    only = sorted(set(A) ^ set(B))
    for n in only:
        print(f"ONLY  {n}  ({'a' if n in A else 'b'})")
    print(f"same {same}, diff {diff}, only-one-side {len(only)}")
    return 0 if diff == 0 and not only else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("one")
    p1.add_argument("name")
    p1.add_argument("--save")
    p2 = sub.add_parser("dump")
    p2.add_argument("which", nargs="+", help="anima | chip | suite:<이름> | 구성 이름")
    p2.add_argument("--out", required=True)
    p2.add_argument("-j", "--jobs", type=int, default=4)
    p2.add_argument("--timeout", type=int, default=900)
    p2.add_argument("--filter")
    p2.add_argument("--save")
    p3 = sub.add_parser("diff")
    p3.add_argument("a")
    p3.add_argument("b")
    p3.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    return {"one": cmd_one, "dump": cmd_dump, "diff": cmd_diff}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
