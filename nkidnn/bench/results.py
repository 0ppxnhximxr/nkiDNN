"""결과 기록: 문제마다 JSONL 한 줄.

필드: problem(정규형), hash, driver, mode, status(ok / assert / error / timeout / crash), verdict(PASS / FAIL),
judge(출력별 오차·비율, 분모 출처 `denom: "emul"`), 시간(sec_*), commit, dirty, code(커널·bench 소스 해시), src
(import한 nkidnn 위치), nkidnn_src(NKIDNN_SRC), env(타깃, LNC), versions, host, time(UTC).
게이트에서 부른 기록에는 gate(묶음 이름, 기대, 판정 꼬리표)가 더 붙는다.

기본 파일: $NKIDNN_BENCH_OUT/results.jsonl, 없으면 <저장소 뿌리>/out/bench/results.jsonl(`out/`은 커밋되지 않는다).
커밋은 `git rev-parse HEAD`, 안 되면 .git을 직접 읽고(WSL에서 Windows 작업 트리의 `gitdir: D:/...`를 /mnt/d로
바꿔 읽는다), 그래도 없으면 NKIDNN_COMMIT 환경 변수다. 커밋과 별개로 커널·bench 소스 내용의 해시를 남긴다(커밋하지
않은 수정이 있어도 무엇을 돌렸는지 가린다).
"""

import datetime
import hashlib
import json
import math
import os
import platform
import re
import subprocess
from pathlib import Path


def repo_root():
    """import한 nkidnn 패키지의 부모 폴더(저장소 뿌리 또는 NKIDNN_SRC)."""
    import nkidnn
    return Path(nkidnn.__file__).resolve().parent.parent


def default_path():
    d = os.environ.get("NKIDNN_BENCH_OUT")
    base = Path(d).expanduser() if d else repo_root() / "out" / "bench"
    return base / "results.jsonl"


def _win_to_wsl(p):
    m = re.match(r"^([A-Za-z]):[/\\](.*)$", p)
    if m and os.name != "nt":
        return "/mnt/" + m.group(1).lower() + "/" + m.group(2).replace("\\", "/")
    return p


def _read_git_head(root):
    g = root / ".git"
    if g.is_file():
        txt = g.read_text().strip()
        if not txt.startswith("gitdir:"):
            return None
        g = Path(_win_to_wsl(txt[len("gitdir:"):].strip()))
        if not g.is_absolute():
            g = (root / g).resolve()
    if not g.is_dir():
        return None
    head = (g / "HEAD").read_text().strip()
    if not head.startswith("ref:"):
        return head if re.fullmatch(r"[0-9a-f]{40}", head) else None
    ref = head[4:].strip()
    common = g
    cd = g / "commondir"
    if cd.is_file():
        common = Path(_win_to_wsl(cd.read_text().strip()))
        if not common.is_absolute():
            common = (g / common).resolve()
    for base in (g, common):
        f = base / ref
        if f.is_file():
            return f.read_text().strip()
    pk = common / "packed-refs"
    if pk.is_file():
        for line in pk.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1] == ref:
                return parts[0]
    return None


def git_info(root=None):
    """-> {"commit", "commit_source", "dirty"}. dirty는 git이 될 때만(nkidnn/ 아래 수정되거나 추적되지 않은 파일이
    있는지. 무시 목록의 파일은 빼고). git이 안 되면 None(모름)."""
    root = Path(root or repo_root())
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10)
        if r.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", r.stdout.strip()):
            d = subprocess.run(["git", "status", "--porcelain", "--untracked-files=normal", "--", "nkidnn"], cwd=root,
                               capture_output=True, text=True, timeout=10)
            return {"commit": r.stdout.strip(), "commit_source": "git",
                    "dirty": bool(d.stdout.strip()) if d.returncode == 0 else None}
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        c = _read_git_head(root)
    except OSError:
        c = None
    if c:
        return {"commit": c, "commit_source": "gitdir", "dirty": None}
    env = os.environ.get("NKIDNN_COMMIT")
    return {"commit": env, "commit_source": "env" if env else None, "dirty": None}


# 이름 -> 해시할 경로(폴더면 그 아래 .py, .txt 전부). drivers는 커널 호출을 만드는 코드다(perf의 NEFF 재사용 키).
CODE_SETS = (("kernels", ("nkidnn/kernels",)), ("bench", ("nkidnn/bench",)),
             ("drivers", ("nkidnn/bench/drivers", "nkidnn/bench/refs.py")))


def code_hashes(root=None):
    """커널·bench·드라이버 소스(.py, .txt)의 내용 해시(앞 12자리)."""
    root = Path(root or repo_root())
    out = {}
    for name, subs in CODE_SETS:
        h = hashlib.sha256()
        files = []
        for sub in subs:
            base = root / sub
            if base.is_file():
                files.append(base)
            else:
                files += [p for p in base.rglob("*") if p.suffix in (".py", ".txt") and "__pycache__" not in p.parts]
        for p in sorted(files):
            h.update(p.relative_to(root).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
        out[name] = h.hexdigest()[:12]
    return out


def versions():
    from importlib import metadata
    v = {"python": platform.python_version()}
    for pkg in ("nki", "numpy", "ml_dtypes"):
        try:
            v[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            v[pkg] = None
    return v


def base_record(p, mode):
    root = repo_root()
    rec = {"problem": p.canon(), "hash": p.hash(), "driver": p.driver, "mode": mode,
           "time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "host": platform.node()}
    rec.update(git_info(root))
    rec["code"] = code_hashes(root)
    rec["src"] = str(root)
    rec["nkidnn_src"] = os.environ.get("NKIDNN_SRC")
    rec["env"] = {k: os.environ.get(k) for k in ("NEURON_PLATFORM_TARGET_OVERRIDE", "NEURON_LOGICAL_NC_CONFIG",
                                                 "NEURON_RT_VISIBLE_CORES", "OMP_NUM_THREADS")}
    rec["versions"] = versions()
    return rec


def _clean(o):
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def dumps(rec):
    return json.dumps(_clean(rec), ensure_ascii=False, allow_nan=False)


def append(rec, path=None):
    path = Path(path or default_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(dumps(rec) + "\n")
    return path
