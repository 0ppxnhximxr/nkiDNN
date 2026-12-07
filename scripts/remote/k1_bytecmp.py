"""칩에서 커널을 돌려 출력 바이트의 sha256을 기록하고, 두 소스 트리의 기록을 비교한다(K1 트랙의 바이트 대조).

    # 인스턴스. 트리마다 한 번씩(잠금 래퍼로 논리 코어를 잡는다)
    NKIDNN_SRC=~/nkidnn/k1-common/base/src bash ~/nkidnn/remote/corerun.sh 0 bash ~/nkidnn/remote/run.sh \
        ~/nkidnn/k1-common/remote/k1_bytecmp.py run chip --tag base --dir ~/nkidnn/out/k1-common/bytecmp
    python k1_bytecmp.py diff <dir>/base.jsonl <dir>/<tag>.jsonl

구성 목록과 입력은 k1_cases.py(seed 고정, 같은 이름은 같은 입력). 커널은 nki.execute로 컴파일하고 실행한다.
--sim이면 칩 대신 시뮬레이터(nki.simulate)로 돌린다(WSL, LNC는 NEURON_LOGICAL_NC_CONFIG). NEFF는 <dir>/<tag>/<구성>/kernel.neff에 남긴다(k1_time.py가 고치기 전·뒤를 번갈아 잰다). 큰 중간 파일
(module.mlir, ir_dumps, *.colz)은 지운다. 출력 배열은 --save일 때만 .npy로 남긴다.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def _setup_path():
    src = os.environ.get("NKIDNN_SRC")
    if not src:
        raise SystemExit("set NKIDNN_SRC to the source tree (the folder that holds nkidnn/)")
    src = os.path.abspath(os.path.expanduser(src))
    sys.path.insert(0, src)
    sys.path.insert(1, HERE)
    return src


def _safe(name):
    return "".join(c if c.isalnum() or c in "-_.=" else "_" for c in name)[:180]


def _clean(art):
    for n in os.listdir(art):
        p = os.path.join(art, n)
        if n in ("module.mlir", "ir_dumps") or n.endswith(".colz") or n in ("nc00", "nc01", "sg00"):
            if os.path.isdir(p):
                shutil.rmtree(p, ignore_errors=True)
            else:
                os.remove(p)


def cmd_run(a):
    src = _setup_path()
    import numpy as np
    import k1_cases
    todo = []
    for w in a.which:
        for n in k1_cases.names(w, src):
            if n not in todo and (not a.filter or a.filter in n):
                todo.append(n)
    os.makedirs(a.dir, exist_ok=True)
    out_path = os.path.join(a.dir, f"{a.tag}.jsonl")
    import nki
    for i, name in enumerate(todo):
        rec = {"case": name, "tag": a.tag, "src": src, "cores": os.environ.get("NEURON_RT_VISIBLE_CORES")}
        art = os.path.join(a.dir, a.tag, _safe(name))
        os.makedirs(art, exist_ok=True)
        os.environ["NKI_ARTIFACTS_DIR"] = art
        t0 = time.time()
        try:
            kern, args, kw, lnc = k1_cases.build(name)
            assert str(lnc) == os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"), "case LNC differs from the process LNC"
            r = nki.simulate(kern)(*args, **kw) if a.sim else nki.execute(kern, *args, **kw)
            outs = r if isinstance(r, (tuple, list)) else (r,)
            rec["outputs"] = []
            for j, o in enumerate(outs):
                o = np.asarray(o)
                b = o.tobytes()
                f = o.astype(np.float64)
                rec["outputs"].append({"sha": hashlib.sha256(b).hexdigest(), "dtype": str(o.dtype),
                                       "shape": list(o.shape), "nonfinite": int((~np.isfinite(f)).sum()),
                                       "absmean": float(np.abs(f[np.isfinite(f)]).mean()) if f.size else 0.0})
                if a.save:
                    np.save(os.path.join(art, f"out{j}.npy"), o)
            rec["status"] = "ok"
        except AssertionError as e:
            rec.update(status="assert", msg=str(e)[:400])
        except Exception as e:  # noqa: BLE001
            rec.update(status="error", exc=type(e).__name__, msg=str(e)[:600])
        rec["sec"] = round(time.time() - t0, 1)
        if os.path.isdir(art):
            _clean(art)
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        sha = ",".join(o["sha"][:12] for o in rec.get("outputs", []))
        print(f"[{i + 1}/{len(todo)}] {rec['status']:6s} {name}  {sha} {rec.get('msg', '')[:120]}  {rec['sec']}s",
              flush=True)
    return 0


def cmd_list(a):
    src = _setup_path()
    import k1_cases
    seen = []
    for w in a.which:
        for n in k1_cases.names(w, src):
            if n not in seen:
                seen.append(n)
                print(n)
    return 0


def _load(path):
    recs = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                recs[r["case"]] = r          # 같은 구성을 다시 돌렸으면 마지막 것
    return recs


def _key(r):
    if r["status"] == "ok":
        return ("ok", tuple((o["sha"], o["dtype"], tuple(o["shape"])) for o in r["outputs"]))
    return (r["status"], r.get("msg"))


def cmd_diff(a):
    A, B = _load(a.a), _load(a.b)
    same = diff = 0
    for n, ra in A.items():
        if n not in B:
            print(f"MISSING {n} (only in a)")
            continue
        rb = B[n]
        ok = _key(ra) == _key(rb)
        same += ok
        diff += not ok
        tag = "SAME" if ok else "DIFF"
        nf = [o["nonfinite"] for o in rb.get("outputs", [])]
        print(f"{tag:4s} {n}  {ra['status']}/{rb['status']}  nonfinite={nf}")
        if not ok:
            print(f"     a: {_key(ra)}\n     b: {_key(rb)}")
    print(f"same {same}, diff {diff}, cases {len(A)}")
    return 0 if diff == 0 else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("run")
    p1.add_argument("which", nargs="+")
    p1.add_argument("--tag", required=True)
    p1.add_argument("--dir", required=True)
    p1.add_argument("--filter")
    p1.add_argument("--save", action="store_true")
    p1.add_argument("--sim", action="store_true", help="칩 대신 nki.simulate(WSL에서도 돈다)")
    p0 = sub.add_parser("list")
    p0.add_argument("which", nargs="+")
    p2 = sub.add_parser("diff")
    p2.add_argument("a")
    p2.add_argument("b")
    a = ap.parse_args()
    return {"run": cmd_run, "diff": cmd_diff, "list": cmd_list}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
