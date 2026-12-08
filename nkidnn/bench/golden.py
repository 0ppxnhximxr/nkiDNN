"""golden: 기준 커밋의 커널 출력을 기록하고 나중 실행과 바이트 단위로 대조한다(회귀 비교).

기록은 출력의 바이트 sha256이다(출력 자체는 크므로 저장하지 않는다. 차이를 들여다보려면 기준 커밋으로 다시 돌린다).
    <결과 폴더>/golden/<이름>/index.jsonl     한 줄에 (모드, 문제) 하나: problem(틀린 변형을 뺀 정규형), mode, commit,
                                              code(커널·bench·드라이버 소스 해시), outputs([{dtype, shape, sha256}])
대조는 `gate ... --golden <이름>`, 저장은 `gate ... --golden-save [이름]`.
- 같은 모드끼리만 대조한다(시뮬레이터와 칩은 출력 비트가 다를 수 있다).
- 틀린 변형은 같은 입력의 base 기록과 대조한다. 수치 판정이 FAIL이거나 바이트가 다르면 걸러진 것이다. 묶음에서
  `golden_only`로 표시한 변형은 --golden이 있을 때만 판정할 수 있다(없으면 게이트는 종료 코드 3. gate.py).

회귀 기준이 사람이 모르게 바뀌는 경로를 막는다.
- 이름: 이름을 주지 않으면 커밋 앞 12자리다. 커밋을 모르거나(git도 NKIDNN_COMMIT도 없음) 작업 트리가 더럽거나
  더러운지 알 수 없으면(git으로 확인하지 못함) 기본 이름을 만들지 않고 거부한다(이름을 직접 준다). NKIDNN_COMMIT은
  사용자가 밝힌 값이므로 받는다. 이름은 영문자, 숫자, `._+-`만(폴더 밖으로 나가지 않게).
- 한 이름에는 한 코드 판의 기록만 둔다: 이름에 출력 코드(OUTPUT_CODE: 커널, 드라이버)의 해시가 지금과 다른 기록이
  하나라도 있으면 실행 전에 저장을 거부한다(check_save. 새 문제를 더하는 것도). --golden-mixed가 있을 때만 섞는다.
- 덮어쓰기: 이미 기록된 (모드, 문제)는 다시 쓰지 않는다. 코드 해시가 기록과 다르면 실행 전에 거부하고, 같은 코드인데
  출력 바이트가 다르면 쓰지 않고 그 줄을 GOLDEN_CONFLICT로 게이트 실패시킨다(비결정성). 같은 바이트면 그대로 둔다.
  --golden-overwrite가 있을 때만 새 줄을 쓰고(overwrite 표시), 읽을 때는 마지막 줄이 쓰인다(다른 코드의 기록을
  바꾸려면 --golden-mixed도 있어야 한다).
- 읽기: 같은 키에 바이트가 다른 줄이 overwrite 표시 없이 둘 이상이면(옛 형식이나 손으로 고친 파일) 어느 쪽이 기준인지
  모르므로 거부한다.
"""

import json
import re
from pathlib import Path

from nkidnn.bench import results

OUTPUT_CODE = ("kernels", "drivers")       # 출력 바이트를 정하는 코드의 해시(results.code_hashes)
_NAME = re.compile(r"^[A-Za-z0-9+_-][A-Za-z0-9._+-]*$")


def root(out_path=None):
    base = Path(out_path).parent if out_path else results.default_path().parent
    return base / "golden"


def check_name(label):
    if not isinstance(label, str) or not _NAME.match(label):
        raise ValueError(f"golden name {label!r}: use letters, digits and ._+- only")
    return label


def default_label(info=None):
    """-> 커밋 앞 12자리. 이름을 정할 수 없으면 ValueError(모듈 설명 "이름")."""
    info = info if info is not None else results.git_info()
    c, src, dirty = info.get("commit"), info.get("commit_source"), info.get("dirty")
    if not c:
        raise ValueError("cannot name the golden record: the commit is unknown (no git, no NKIDNN_COMMIT). "
                         "Give a name: --golden-save <name>")
    if src != "env" and dirty is not False:
        raise ValueError(f"cannot name the golden record from commit {c[:12]}: the work tree is "
                         f"{'dirty' if dirty else 'of unknown state'}. Commit first, set NKIDNN_COMMIT, or give a "
                         f"name: --golden-save <name>")
    return check_name(c[:12])


def _index(label, out_path=None):
    return root(out_path) / check_name(label) / "index.jsonl"


def key(p, mode):
    return f"{mode}|{p.base().canon()}"


def _code(c):
    c = c or {}
    return {k: c.get(k) for k in OUTPUT_CODE}


def _read(label, out_path=None):
    """-> {key: 마지막 줄}. 같은 키에 바이트가 다른 줄이 overwrite 표시 없이 있으면 ValueError."""
    path = _index(label, out_path)
    if not path.is_file():
        return None
    out = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        g = json.loads(line)
        prev = out.get(g["key"])
        if prev is not None and prev["outputs"] != g["outputs"] and not g.get("overwrite"):
            raise ValueError(f"golden {label!r}: {path}:{n} records different bytes for {g['key']} without an "
                             f"overwrite mark; the reference is ambiguous")
        out[g["key"]] = g
    return out


def load(label, out_path=None):
    """-> {key: 기록}. 없으면 FileNotFoundError."""
    out = _read(label, out_path)
    if out is None:
        raise FileNotFoundError(f"golden {label!r}: {_index(label, out_path)} not found")
    return out


def check_save(label, keys, code, out_path=None, overwrite=False, mixed=False):
    """저장 전에: 이름에 다른 출력 코드의 기록이 있으면 ValueError(mixed면 통과). 저장할 키 중 이미 기록된 것의 출력
    코드 해시가 지금과 다르면 ValueError(overwrite면 통과). -> 이미 있는 기록 {key: 줄}(없으면 {})."""
    have = _read(label, out_path) or {}
    now = _code(code)
    other = sorted(k for k, g in have.items() if _code(g.get("code")) != now)
    if other and not mixed:
        raise ValueError(f"golden {label!r} holds {len(other)} record(s) from other code (e.g. {other[0]}: "
                         f"{_code(have[other[0]].get('code'))}, now {now}). One name keeps one code version: use a "
                         f"new name, or --golden-mixed to mix versions")
    if overwrite:
        return have
    stale = sorted(k for k in keys if k in have and _code(have[k].get("code")) != now)
    if stale:
        old = _code(have[stale[0]].get("code"))
        raise ValueError(f"golden {label!r} already records {len(stale)} of these problems from other code "
                         f"(e.g. {stale[0]}: {old}, now {now}). Use a new name, or --golden-overwrite to replace them")
    return have


def save(label, p, mode, rec, have, out_path=None, overwrite=False):
    """기록 하나를 golden에 더한다(상태 ok이고 틀린 변형이 아닌 문제만).

    have: check_save가 돌려준 기존 기록(저장하면 갱신한다). -> "saved" / "same"(같은 바이트가 이미 있음) /
    "conflict"(같은 코드인데 바이트가 다름, 쓰지 않음) / None(저장 대상이 아님)."""
    if rec.get("status") != "ok" or p.get("wrong") is not None or not rec.get("outputs_sha256"):
        return None
    k = key(p, mode)
    prev = have.get(k)
    if prev is not None and not overwrite:
        return "same" if prev["outputs"] == rec["outputs_sha256"] else "conflict"
    path = _index(label, out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = {"key": k, "problem": p.base().canon(), "mode": mode, "commit": rec.get("commit"),
            "code": rec.get("code"), "verdict": rec.get("verdict"), "outputs": rec["outputs_sha256"],
            "time": rec.get("time")}
    if prev is not None:
        line["overwrite"] = True
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
    have[k] = line
    return "saved"


def compare(gold, p, mode, rec):
    """-> {"found", "equal": bool 또는 None, "diff": [출력 번호]}. 출력이 없는 기록(assert 등)은 None."""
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
