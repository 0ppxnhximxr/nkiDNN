"""성능 모드: NEFF를 nrtpy device 모드로 반복해 디바이스 시간을 잰다. 인스턴스에서만 쓴다.

NEFF는 `scripts/remote/kbench.py`와 같은 방식으로 만든다: NKI_ARTIFACTS_DIR=<폴더>로 `nki.execute`를 한 번 부르면
<폴더>/*.neff가 남는다. 폴더는 <결과 폴더>/neff/<문제 해시>/이고, meta.json에 문제 정규형, 커널 소스 해시, 드라이버
소스 해시(nkidnn/bench/drivers와 refs.py. 커널 호출을 만드는 코드), 호출 서명(커널 이름, 배열 인자의 shape·dtype,
배열이 아닌 인자의 값), nki 버전, 출력 순서를 적어 둔다. 이것이 모두 같을 때만 다시 컴파일하지 않고 그 NEFF를 쓴다
(nki.execute는 캐시를 쓰지 않아 부를 때마다 추적·컴파일한다). 틀린 변형의 출력 바꾸기(Call.post)는 NEFF 출력에 건다.

시간: 문제의 실제 입력을 NEFF 입력 이름에 맞춰 싣고 `NrtpyModel.benchmark(mode="device")`를 rounds번(라운드마다
warmup + iters) 부른다. 모든 반복의 시간(durations_ms)에서 중앙값, 최소, 평균, 90% 값을 낸다. 피크 대비는 물리 코어당
BF16 78.6 TFLOPS x LNC(논리 코어 하나 = 157.2 TFLOPS, CLAUDE.md)로 계산한다.
정확성: 시간을 잰 그 NEFF의 출력(실제 입력)을 같은 판정으로 본다.

잠금(스펙 판정 26): 성능 확정 수치는 `corerun.sh --perf <코어> <명령>` 안에서 잰 값이다. 이 도구는 래퍼를 직접 부르지
않는다. 사용자가 래퍼로 감싸 부르고, 도구는 칩 잠금(chip.lock)이 독점 상태인지 비차단 공유 잠금을 걸어 보아 확인해
기록한다(lock: exclusive면 --perf 안). 독점이 아니면 시간은 참고값이다(expect_ms 줄은 PERF_INFO, 게이트는 종료 코드
4 = 시간 미확정으로 끝난다).
권하는 순서: (1) `--mode perf --prepare`를 보통 잠금(corerun.sh <코어>)으로 돌려 NEFF를 만들고 검증한다(컴파일이
칩 독점 시간을 쓰지 않게). (2) 같은 명령에서 --prepare를 빼고 `corerun.sh --perf <코어>`로 감싸 시간만 잰다.
--perf는 측정 창(매시 0~10분, 30~40분 UTC)에서만 시작하고 창 밖에서는 다음 창까지 기다린다(2026-12-08 래퍼 변경).
그래서 `trn2.sh job`으로 걸어 두고 결과를 나중에 읽는다. 확정 측정은 --perf 호출 하나에 모은다(묶음 하나를 한 번에).
보통 잠금으로 부르는 일(--prepare, chip 게이트)은 호출 하나가 10분 안에 끝나게 `gate --part K/N`으로 나눈다.
칩 상태(온도, die 전력 사용률, 물리 코어별 스로틀 값, 칩 일련번호 해시)를 재기 전후로 기록한다(sysfs, CLAUDE.md
"전력 예산과 코어 배치").
"""

import glob
import hashlib
import json
import os
import shutil
import statistics
import subprocess
from pathlib import Path

import numpy as np

PEAK_TFLOPS_PER_CORE = 78.6
SYSFS = "/sys/devices/virtual/neuron_device/neuron0"


# ----------------------------------------------------------------------------- 칩 상태와 잠금

def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def chip_state():
    """온도, die 전력 사용률, 물리 코어별 스로틀(0..255, 쉴 때 128), 칩 일련번호 해시. 읽을 수 없는 값은 None.

    온도 파일은 호스트에 따라 "No data available"로 읽히지 않는다(2026-12-08 용량 블록 호스트). 스로틀 파일의
    "entries=N mean=a/255 max=b/255 min=c/255 ..."에서 mean·max·min을 꺼낸다.
    """
    import re
    d = {}
    t = _read(f"{SYSFS}/stats/hardware/temperature")
    temps = [int(v) for v in t.split() if v.lstrip("-").isdigit()] if t else []
    d["temperature"] = temps or None
    d["power_util"] = _read(f"{SYSFS}/stats/hardware/power/utilization")
    thr = {}
    for path in glob.glob(f"{SYSFS}/neuron_core*/stats/hardware/ham_throttle/throttle"):
        core = int(path.split("neuron_core")[1].split("/")[0])
        v = _read(path) or ""
        m = {k: int(x) for k, x in re.findall(r"\b(mean|max|min)=(\d+)/255", v)}
        thr[core] = m or None
    d["throttle"] = {k: thr[k] for k in sorted(thr)} or None
    s = _read(f"{SYSFS}/info/serial_number")
    d["chip"] = hashlib.sha256(s.encode()).hexdigest()[:8] if s else None
    return d


def lock_state():
    """corerun.sh --perf 안인지. 'exclusive'(칩 독점, --perf 안), 'shared'(보통 잠금 또는 잠금 없음), 'nolock'."""
    import fcntl
    path = Path(os.environ.get("NKIDNN_LOCK_DIR", os.path.expanduser("~/nkidnn/locks"))) / "chip.lock"
    if not path.exists():
        return "nolock"
    fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return "exclusive"
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)
        return "shared"
    finally:
        os.close(fd)


# ----------------------------------------------------------------------------- NEFF

def _nki_version():
    from importlib import metadata
    try:
        return metadata.version("nki")
    except metadata.PackageNotFoundError:
        return None


def call_signature(call):
    """NEFF를 정하는 호출의 모양: 커널 이름, 위치·키워드 인자마다 배열이면 shape·dtype, 아니면 값(repr) -> 해시 12자리."""
    f = getattr(call.kernel, "func", call.kernel)           # @nki.jit -> nki Kernel(func=...)
    parts = [f"{getattr(f, '__module__', '?')}.{getattr(f, '__qualname__', type(f).__name__)}"]
    for kind, d in (("arg", call.args), ("kw", call.kw)):
        for n, v in d.items():
            if isinstance(v, np.ndarray):
                parts.append(f"{kind}:{n}:{v.dtype}:{list(v.shape)}")
            else:
                parts.append(f"{kind}:{n}:{v!r}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:12]


REUSE_KEYS = ("problem", "kernels", "drivers", "call", "nki")


def prepare(p, call, neff_root, code, force=False):
    """-> (meta, exec_outs). 맞는 NEFF가 있으면 exec_outs는 None(다시 컴파일하지 않음).

    code: results.code_hashes()(kernels, drivers). 재사용 조건은 REUSE_KEYS가 모두 같고 NEFF 파일이 있을 때다.
    exec_outs는 Call.post를 걸기 전의 출력이다(NEFF 출력과 바이트로 맞춰 출력 순서를 정한다).
    """
    from nkidnn.bench.drivers._common import run_call
    d = Path(neff_root) / p.hash()
    meta_path = d / "meta.json"
    want = {"problem": p.canon(), "kernels": code.get("kernels"), "drivers": code.get("drivers"),
            "call": call_signature(call), "nki": _nki_version()}
    if not force and meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        if all(meta.get(k) == want[k] for k in REUSE_KEYS) and os.path.isfile(meta.get("neff", "")):
            meta["reused"] = True
            return meta, None
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    outs = run_call(call, "execute", art_dir=d, post=False)
    neffs = sorted(glob.glob(str(d / "**" / "*.neff"), recursive=True))
    if not neffs:
        raise RuntimeError(f"nki.execute left no NEFF in {d}")
    neff = next((n for n in neffs if os.path.basename(n) == "kernel.neff"), neffs[0])
    meta = dict(want, neff=neff, dir=str(d), out_dtypes=[str(np.asarray(o).dtype) for o in outs],
                out_shapes=[list(np.shape(o)) for o in outs], out_order=None)
    meta_path.write_text(json.dumps(meta, indent=1))
    meta["reused"] = False
    return meta, outs


def save_meta(meta):
    """출력 순서를 정한 뒤 meta.json을 다시 쓴다."""
    m = {k: v for k, v in meta.items() if k != "reused"}
    (Path(m["dir"]) / "meta.json").write_text(json.dumps(m, indent=1))


def _dtype(name):
    from nkidnn.bench.refs import BF16
    return BF16 if name == "bfloat16" else np.dtype(name)


def load(neff):
    from nrtpy import NrtpyModel
    return NrtpyModel.load_from_neff(neff)


def nrt_inputs(model, call):
    """NEFF 입력 이름 -> 호출의 배열 인자(이름이 같거나 그 이름으로 끝나는 가장 긴 인자 이름)."""
    from nrtpy import NrtpyTensor
    amap = {k: v for k, v in list(call.args.items()) + list(call.kw.items()) if isinstance(v, np.ndarray)}
    ins = {}
    for name in model.input_tensors_info:
        key = next((k for k in sorted(amap, key=len, reverse=True) if name == k or name.endswith(k)), None)
        if key is None:
            raise RuntimeError(f"cannot map NEFF input {name!r} to a kernel argument ({sorted(amap)})")
        ins[name] = NrtpyTensor.from_numpy(np.ascontiguousarray(amap[key]), name=name)
    return ins


def nrt_run(model, ins, meta, exec_outs=None):
    """한 번 실행 -> 커널 출력 순서의 NumPy 목록. 순서는 meta, 없으면 nki.execute 출력과 바이트로 맞춰 정한다."""
    res = model(inputs=ins)
    raw = [np.ascontiguousarray(v.numpy()) for v in res.values()]
    dts = [_dtype(t) for t in meta["out_dtypes"]]
    shapes = [tuple(s) for s in meta["out_shapes"]]

    def as_out(j, i):
        return raw[j].view(np.uint8).view(dts[i]).reshape(shapes[i])

    order = meta.get("out_order")
    if order is None:
        order = []
        for i in range(len(dts)):
            cands = [j for j in range(len(raw)) if j not in order and raw[j].nbytes == np.empty(shapes[i], dts[i]).nbytes]
            if exec_outs is not None:
                ref = np.ascontiguousarray(exec_outs[i]).view(np.uint8).ravel()
                cands = [j for j in cands if np.array_equal(raw[j].view(np.uint8).ravel(), ref)] or cands[:0]
            if not cands:
                raise RuntimeError(f"cannot match NEFF output for kernel output {i}")
            order.append(cands[0])
        meta["out_order"] = order
    return [as_out(order[i], i) for i in range(len(dts))]


def benchmark(model, ins, warmup=5, iters=20, rounds=5):
    """device 모드 시간(ms). rounds번 benchmark를 불러 모든 사건(nc_exec_running)의 시간을 모은다.

    LNC 2에서는 실행 한 번에 사건이 물리 코어마다 하나씩 둘 나온다(nrtpy가 "2 events per iteration"이라고 알린다).
    통계는 kbench.py와 같이 사건 전체에서 낸다(events_per_iter로 그 수를 기록한다).
    """
    durs, per_round = [], []
    for r in range(rounds):
        res = model.benchmark(inputs=ins, warmup_iter=warmup, benchmark_iter=iters, mode="device")
        d = [float(v) for v in res.durations_ms]
        durs += d
        per_round.append(statistics.median(d))
    s = sorted(durs)
    return {"median_ms": statistics.median(s), "min_ms": s[0], "mean_ms": statistics.fmean(s),
            "p90_ms": s[min(len(s) - 1, int(0.9 * len(s)))], "max_ms": s[-1], "n": len(s),
            "events_per_iter": len(s) / (iters * rounds), "round_medians_ms": per_round, "warmup": warmup,
            "iters": iters, "rounds": rounds}


def peak_tflops(lnc):
    return PEAK_TFLOPS_PER_CORE * lnc


def rates(gflop, ms, lnc):
    t = gflop / ms                          # GFLOP/ms == TFLOP/s
    return {"tflops": t, "pct_of_peak": 100.0 * t / peak_tflops(lnc)}


# ----------------------------------------------------------------------------- 프로파일(kbench.py와 같은 요약)

_WANTED = ("mfu", "hfu", "mbu", "hbu", "util", "active", "busy", "idle", "total_time", "latency", "flops", "throttl",
           "dma", "spill", "transpose", "instruction_count")


def pick_metrics(summary):
    out = {}

    def walk(node, prefix):
        if isinstance(node, dict):
            for key, value in node.items():
                walk(value, f"{prefix}.{key}" if prefix else key)
        elif isinstance(node, list):
            for i, value in enumerate(node[:4]):
                walk(value, f"{prefix}[{i}]")
        elif isinstance(node, (int, float, str)):
            if any(w in prefix.lower() for w in _WANTED):
                out[prefix] = node

    walk(summary, "")
    return out


def profile(model, ins, neff):
    """트레이스(ntff)를 뜨고 neuron-explorer 요약에서 활용률·스로틀 항목을 고른다."""
    ntff = os.path.join(os.path.dirname(neff), "profile.ntff")
    if os.path.exists(ntff):
        os.remove(ntff)
    model(inputs=ins, save_trace=True, ntff_name=ntff)
    if not os.path.exists(ntff):
        return {"error": "ntff not written"}
    proc = subprocess.run(["neuron-explorer", "view", "--output-format", "summary-json", "-n", neff, "-s", ntff],
                          capture_output=True, text=True)
    text = proc.stdout
    start = text.find("{")
    try:
        summary = json.loads(text[start:]) if start >= 0 else None
    except json.JSONDecodeError:
        summary = None
    if summary is None:
        return {"error": (proc.stderr or text)[-800:]}
    return {"ntff": ntff, "metrics": pick_metrics(summary)}
