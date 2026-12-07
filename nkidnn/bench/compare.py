"""compare: 같은 문제의 두 기록을 대조한다(회귀 비교). 결과 JSONL만 읽는다(칩이 필요 없다).

    python -m nkidnn.bench compare --suite anima --mode perf [--old <커밋 앞자리>] [--new <커밋 앞자리>]

문제마다(묶음의 문제, 틀린 변형 제외) 결과 파일에서 모드가 같은 기록을 고른다.
- new: --new 커밋의 마지막 기록, 없으면 가장 최근 기록.
- old: --old 커밋의 마지막 기록, 없으면 new보다 앞선 기록 중 커널 소스 해시(code.kernels)가 다른 가장 최근 것, 그것도
  없으면 new 바로 앞의 기록.
출력: 판정(old -> new), 최대 비율, 출력 바이트가 같은지(outputs_sha256), 시간(perf 모드의 중앙값)의 차이(%).
"""

import json
from pathlib import Path

from nkidnn.bench import results


def _load(path):
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def _pick(rs, commit=None):
    if commit:
        rs = [r for r in rs if (r.get("commit") or "").startswith(commit)]
    return rs[-1] if rs else None


def _old(rs, new, commit=None):
    if commit:
        return _pick(rs, commit)
    before = rs[:rs.index(new)] if new in rs else rs[:-1]
    kh = (new.get("code") or {}).get("kernels")
    diff = [r for r in before if (r.get("code") or {}).get("kernels") != kh]
    if diff:
        return diff[-1]
    return before[-1] if before else None


def _ms(r):
    return ((r or {}).get("perf") or {}).get("median_ms")


def _ratio(r):
    return ((r or {}).get("judge") or {}).get("max_ratio")


def compare(problems, mode, path=None, old=None, new=None, log=print):
    path = Path(path or results.default_path())
    recs = [r for r in _load(path) if r.get("mode") == mode]
    by = {}
    for r in recs:
        by.setdefault(r["problem"], []).append(r)
    rows = []
    log(f"compare mode {mode}, {path}")
    log(f"{'problem':80s} {'old':>12s} {'new':>12s}  verdict       ratio(old->new)     bytes  ms(old->new, %)")
    for p in problems:
        rs = by.get(p.canon(), [])
        n = _pick(rs, new)
        o = _old(rs, n, old) if n is not None else None
        if n is None:
            log(f"{p.canon()[:80]:80s} {'-':>12s} {'-':>12s}  no record")
            continue
        same = None
        if o is not None and o.get("outputs_sha256") and n.get("outputs_sha256"):
            same = o["outputs_sha256"] == n["outputs_sha256"]
        mo, mn = _ms(o), _ms(n)
        dms = (100.0 * (mn / mo - 1.0)) if (mo and mn) else None
        ro, rn = _ratio(o), _ratio(n)
        row = {"problem": p.canon(), "old_commit": (o or {}).get("commit"), "new_commit": n.get("commit"),
               "old_verdict": (o or {}).get("verdict"), "new_verdict": n.get("verdict"), "old_ratio": ro,
               "new_ratio": rn, "bytes_equal": same, "old_ms": mo, "new_ms": mn, "ms_change_pct": dms}
        rows.append(row)
        fmt = lambda v, f: "-" if v is None else format(v, f)  # noqa: E731
        log(f"{p.canon()[:80]:80s} {(row['old_commit'] or '-')[:12]:>12s} {(row['new_commit'] or '-')[:12]:>12s}  "
            f"{str(row['old_verdict']):>5s}->{str(row['new_verdict']):5s}  {fmt(ro, '.3f'):>7s}->{fmt(rn, '.3f'):7s}  "
            f"{'-' if same is None else ('same' if same else 'DIFF'):>5s}  {fmt(mo, '.4f')}->{fmt(mn, '.4f')}"
            + (f" ({dms:+.2f}%)" if dms is not None else ""))
    return rows
