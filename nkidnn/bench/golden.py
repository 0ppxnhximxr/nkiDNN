"""golden: 기준 커밋의 커널 출력을 기록하고 나중 실행과 바이트 단위로 대조한다(회귀 비교).

기록은 출력의 바이트 sha256이다(출력 자체는 크므로 저장하지 않는다. 차이를 들여다보려면 기준 커밋으로 다시 돌린다).
    <결과 폴더>/golden/<이름>/index.jsonl     한 줄에 (모드, 문제) 하나: problem(틀린 변형을 뺀 정규형), mode, commit,
                                              code(커널·bench 소스 해시), outputs([{dtype, shape, sha256}])
<이름>은 기본으로 그 실행의 커밋 앞 12자리다(`gate ... --golden-save [이름]`). 대조는 `gate ... --golden <이름>`.
- 같은 모드끼리만 대조한다(시뮬레이터와 칩은 출력 비트가 다를 수 있다).
- 틀린 변형은 같은 입력의 base 기록과 대조한다. 수치 판정이 FAIL이거나 바이트가 다르면 걸러진 것이다. 묶음에서
  `golden_only`로 표시한 변형(출력이 bf16인 front에서 fp32 잔차를 bf16로 한 번 반올림하는 xround처럼 수치 판정으로는
  가를 수 없는 것)은 --golden이 있을 때만 고른다(없으면 돌리지 않고 그 수를 알린다).
- 같은 (모드, 문제)를 다시 저장하면 마지막 줄이 쓰인다.
"""

import json
from pathlib import Path

from nkidnn.bench import results


def root(out_path=None):
    base = Path(out_path).parent if out_path else results.default_path().parent
    return base / "golden"


def default_label(commit=None):
    c = commit if commit is not None else results.git_info().get("commit")
    return (c or "nocommit")[:12]


def _index(label, out_path=None):
    return root(out_path) / label / "index.jsonl"


def key(p, mode):
    return f"{mode}|{p.base().canon()}"


def save(label, p, mode, rec, out_path=None):
    """기록 하나를 golden에 더한다(상태 ok이고 틀린 변형이 아닌 문제만)."""
    if rec.get("status") != "ok" or p.get("wrong") is not None or not rec.get("outputs_sha256"):
        return False
    path = _index(label, out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = {"key": key(p, mode), "problem": p.base().canon(), "mode": mode, "commit": rec.get("commit"),
            "code": rec.get("code"), "verdict": rec.get("verdict"), "outputs": rec["outputs_sha256"],
            "time": rec.get("time")}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
    return True


def load(label, out_path=None):
    """-> {key: 기록}. 없으면 FileNotFoundError."""
    path = _index(label, out_path)
    if not path.is_file():
        raise FileNotFoundError(f"golden {label!r}: {path} not found")
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            g = json.loads(line)
            out[g["key"]] = g
    return out


def compare(gold, p, mode, rec):
    """-> {"ref": 있음/없음, "equal": bool 또는 None, "diff": [출력 번호]}. 출력이 없는 기록(assert 등)은 None."""
    g = gold.get(key(p, mode))
    if g is None:
        return {"found": False, "equal": None}
    have = rec.get("outputs_sha256")
    if not have:
        return {"found": True, "equal": None}
    want = g["outputs"]
    diff = [i for i in range(max(len(have), len(want)))
            if i >= len(have) or i >= len(want) or have[i] != want[i]]
    return {"found": True, "equal": not diff, "diff": diff, "ref_commit": g.get("commit"), "ref_code": g.get("code")}
