"""두 단계(세 걸음) 칩 실행: 컴파일과 기준 계산을 칩 잠금 밖으로 뺀다(모드 neff). 인스턴스에서만 쓴다.

큰 문제(MOSS의 head 24, 8192^2 이상 어텐션)는 잠금 안에서 컴파일과 fp64 기준·BF16 모사·torch 분모를 다 하면 10분을
넘는다(2026-12-08: 8192^2 fast가 570초 상한에 걸렸다. 호스트 기준과 모사는 40초뿐이고 나머지는 부하가 높은 호스트의
컴파일). 그래서 한 문제를 세 걸음으로 나눈다. 같은 결과 폴더를 쓰면 걸음마다 다른 프로세스로 불러도 된다.

    prep   (잠금 없이)  입력을 만들고 커널 호출을 nki.execute와 같은 경로로 NEFF까지 컴파일한다. 장치를 쓰지 않는다:
                        StandaloneKernel의 executor를 아무것도 하지 않는 함수로 바꿔 컴파일 뒤 실행을 건너뛴다(NKI
                        0.8.0의 내부 필드 `_executor`. 버전은 고정이다). NEFF는 호출 서명(커널, 배열 shape·dtype, 정적
                        인자), LNC, 커널·드라이버 소스 해시, nki 버전이 같으면 다시 쓴다(값만 다른 틀린 변형은 base의
                        NEFF를 같이 쓴다). 커널 쪽 assert(SBUF 계획 등)도 여기서 나며 그 결과를 문제 폴더에 남긴다.
    run    (칩 잠금 안) NEFF를 nrtpy로 싣고 문제의 실제 입력으로 한 번 실행해 출력을 .npy로 남긴다. 판정하지 않는다.
                        잠금을 쥐는 시간은 NEFF 적재와 입력 전송, 실행뿐이다.
    judge  (잠금 없이)  남긴 출력(틀린 변형이면 Call.post를 건다)을 fp64 기준·BF16 모사와 판정하고 torch 분모를
                        대조한다. 기록(mode neff)과 게이트 꼬리표는 이 걸음에서 나온다.

폴더(<결과 폴더>/staged/):
    neff/<NEFF 키>/      kernel.neff, meta.json(재사용 키, 출력 이름·dtype·shape, 컴파일 시간). 컴파일 중간 산출물
                         (build/, 큰 어텐션은 수백 MB)은 NEFF를 옮긴 뒤 지운다.
    prob/<문제 해시>/    prep.json(상태, NEFF 키, assert 메시지), run.json(실행 시각, 잠금 상태, 시간), out_<i>.npy
출력 이름은 컴파일된 커널의 output_specs 순서(커널이 돌려주는 순서)이고 nrtpy 결과에서 이름으로 찾는다.
걸음 사이에 코드가 바뀌면(커널·드라이버 소스, 호출 서명, nki 버전) 낡은 NEFF와 출력을 새 코드의 이름으로 판정하지
않는다: run과 judge는 지금 코드로 NEFF 키를 다시 계산해 prep.json의 키(judge는 run.json의 키도)와 대조하고, 다르면
run은 실행하지 않고(상태 stale), judge는 판정하지 않는다(상태 unjudged, 게이트 실패, golden에 저장되지 않는다).
mode neff의 출력 비트는 chip(TorchNeuron eager) 모드와 다를 수 있다(컴파일 경로가 다르다). golden 키도 모드별이다.

2026-12-08 칩(논리 코어 0, 호스트 부하 20~40)에서 moss 묶음 25문제: prep 2020초(잠금 없이, 큰 어텐션 컴파일은 하나에
수 분, neuronx-cc 최대 RSS 44 GB), run 잠금 74초(16문제 실행, 나머지는 준비 단계의 assert·todo), judge 2436초(잠금
없이, head 24 어텐션 12377^2의 기준·모사가 1271초). 작은 묶음 9문제는 잠금 25초였다.
"""

import datetime
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from nkidnn.bench import perf, results


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def root(out_path=None):
    base = Path(out_path).parent if out_path else results.default_path().parent
    return base / "staged"


def _prob_dir(p, out_path):
    return root(out_path) / "prob" / p.hash()


def neff_key(p, call, code):
    parts = [perf.call_signature(call), f"lnc={p.lnc}", f"kernels={code.get('kernels')}",
             f"drivers={code.get('drivers')}", f"nki={perf._nki_version()}"]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(results._clean(obj), indent=1, ensure_ascii=False))
    tmp.replace(path)


def _read(path):
    return json.loads(path.read_text()) if path.is_file() else None


def compile_only(call, art_dir):
    """nki.execute의 컴파일 경로로 NEFF만 만든다(장치 실행 없음) -> (neff 경로, 출력 이름 목록, dtype, shape)."""
    import nki
    from nki.framework import Kernel

    from nkidnn.bench.drivers._common import check_signature
    check_signature(call)
    from nki.framework.compiled import StandaloneKernel
    art_dir = Path(art_dir)
    if art_dir.exists():
        shutil.rmtree(art_dir)                  # neuronx-cc는 깨끗한 폴더를 요구한다
    art_dir.mkdir(parents=True)
    seen = {}

    def no_run(compiled, inputs, outputs):
        seen["compiled"] = compiled

    k = call.kernel if isinstance(call.kernel, Kernel) else Kernel(call.kernel)
    sk = k._to_subclass(StandaloneKernel, _executor=no_run, artifacts_dir=str(art_dir))
    old = os.environ.get("NKI_ARTIFACTS_DIR")
    os.environ["NKI_ARTIFACTS_DIR"] = str(art_dir)
    try:
        r = nki.execute(sk, *call.args.values(), **call.kw)
    finally:
        if old is None:
            os.environ.pop("NKI_ARTIFACTS_DIR", None)
        else:
            os.environ["NKI_ARTIFACTS_DIR"] = old
    c = seen.get("compiled")
    if c is None:
        raise RuntimeError("compile-only: the executor was not called (no CompiledKernel)")
    outs = r if isinstance(r, (tuple, list)) else (r,)
    outs = [o for o in outs if o is not None]
    names = [s.name for s in c.output_specs if s is not None]
    if len(names) != len(outs):
        raise RuntimeError(f"compile-only: {len(names)} output specs but {len(outs)} outputs")
    return (c.neff_path, names, [str(np.asarray(o).dtype) for o in outs], [list(np.shape(o)) for o in outs])


def prep(p, call, code, out_path=None, force=False):
    """NEFF 준비(잠금 없이) -> prep.json 내용. 커널 쪽 예외는 상태로 남기고 밖으로 내지 않는다."""
    from nkidnn.bench.core import _classify
    pd = _prob_dir(p, out_path)
    key = neff_key(p, call, code)
    nd = root(out_path) / "neff" / key
    meta = _read(nd / "meta.json")
    t0 = time.time()
    st = {"problem": p.canon(), "neff_key": key, "code": {k: code.get(k) for k in ("kernels", "drivers")},
          "commit": results.git_info().get("commit"), "time": _now()}
    if meta is not None and not force and os.path.isfile(meta.get("neff", "")):
        st.update(status="ok", reused=True, sec_compile=0.0)
    else:
        try:
            neff, names, dts, shapes = compile_only(call, nd / "build")
            final = nd / "kernel.neff"                 # 중간 산출물(문제 하나에 수백 MB)은 지우고 NEFF만 남긴다
            shutil.move(neff, final)
            shutil.rmtree(nd / "build", ignore_errors=True)
            neff = str(final)
            meta = {"neff_key": key, "neff": neff, "out_names": names, "out_dtypes": dts, "out_shapes": shapes,
                    "call": perf.call_signature(call), "lnc": p.lnc, "code": st["code"], "nki": perf._nki_version(),
                    "sec_compile": round(time.time() - t0, 1)}
            _write(nd / "meta.json", meta)
            st.update(status="ok", reused=False, sec_compile=meta["sec_compile"])
        except Exception as e:  # noqa: BLE001
            st.update(_classify(e, sys.exc_info()[2]))
            st["sec_compile"] = round(time.time() - t0, 1)
            st["traceback"] = traceback.format_exc()[-3000:]
    for f in ("run.json",):                    # 다시 준비하면 예전 실행 결과는 버린다
        if (pd / f).exists():
            (pd / f).unlink()
    for f in pd.glob("out_*.npy") if pd.exists() else []:
        f.unlink()
    _write(pd / "prep.json", st)
    return st


def stale_reason(p, call, code, ps, rs=None):
    """지금 코드의 NEFF 키가 prep.json(과 run.json)의 키와 다르면 그 이유, 같으면 None."""
    now = neff_key(p, call, code)
    if ps.get("neff_key") != now:
        return (f"stale: the code changed after the prep stage (NEFF key {ps.get('neff_key')} at prep, {now} now: "
                f"kernels {ps.get('code', {}).get('kernels')} -> {code.get('kernels')}, drivers "
                f"{ps.get('code', {}).get('drivers')} -> {code.get('drivers')}); run the prep stage again")
    if rs is not None and rs.get("neff_key") != now:
        return f"stale: the run stage used NEFF key {rs.get('neff_key')}, the code now gives {now}; run again"
    return None


def run(p, call, code, out_path=None):
    """칩 실행(잠금 안) -> run.json 내용. 준비가 안 됐거나 실패했거나 낡은(코드가 바뀐) 문제는 돌리지 않는다."""
    pd = _prob_dir(p, out_path)
    ps = _read(pd / "prep.json")
    if ps is None:
        return {"status": "error", "msg": "not prepared (run the prep stage first)"}
    why = stale_reason(p, call, code, ps)
    if why:
        return {"status": "stale", "msg": why}
    if ps.get("status") != "ok":
        return {"status": "skip", "msg": f"prep status {ps.get('status')}"}
    meta = _read(root(out_path) / "neff" / ps["neff_key"] / "meta.json")
    if meta is None or not os.path.isfile(meta.get("neff", "")):
        return {"status": "error", "msg": "NEFF missing (run the prep stage again)"}
    t0 = time.time()
    rs = {"problem": p.canon(), "neff_key": ps["neff_key"], "lock": perf.lock_state(),
          "time": _now(), "env": {k: os.environ.get(k) for k in
                                                                ("NEURON_RT_VISIBLE_CORES", "NEURON_LOGICAL_NC_CONFIG")}}
    try:
        model = perf.load(meta["neff"])
        t1 = time.time()
        ins = perf.nrt_inputs(model, call)
        res = model(inputs=ins)
        t2 = time.time()
        keys = list(res.keys())
        outs = []
        for i, (n, dt, sh) in enumerate(zip(meta["out_names"], meta["out_dtypes"], meta["out_shapes"])):
            k = n if n in res else next((k for k in keys if k.endswith(n) or n.endswith(k)), None)
            if k is None:
                raise RuntimeError(f"NEFF result has no output named {n!r} (have {keys})")
            raw = np.ascontiguousarray(res[k].numpy())
            outs.append(raw.view(np.uint8).view(perf._dtype(dt)).reshape(sh))
        for i, o in enumerate(outs):
            np.save(pd / f"out_{i}.npy", np.ascontiguousarray(o).view(np.uint8))      # 바이트 그대로(bf16 포함)
        rs.update(status="ok", n_out=len(outs), sec_load=round(t1 - t0, 2), sec_exec=round(t2 - t1, 2),
                  sec_total=round(time.time() - t0, 2), chip=perf.chip_state())
    except Exception as e:  # noqa: BLE001
        from nkidnn.bench.core import _classify
        rs.update(_classify(e, sys.exc_info()[2]))
        rs["sec_total"] = round(time.time() - t0, 2)
    _write(pd / "run.json", rs)
    return rs


def load(p, call, code, out_path=None):
    """judge 걸음: -> (prep 상태, run 상태, 출력 목록 또는 None, 낡음의 이유 또는 None).
    지금 코드의 키가 prep·run의 키와 다르면 출력을 읽지 않는다(stale_reason)."""
    pd = _prob_dir(p, out_path)
    ps, rs = _read(pd / "prep.json"), _read(pd / "run.json")
    if ps is None:
        return ps, rs, None, None
    why = stale_reason(p, call, code, ps, rs if (rs is not None and ps.get("status") == "ok") else None)
    if why:
        return ps, rs, None, why
    if ps.get("status") != "ok" or rs is None or rs.get("status") != "ok":
        return ps, rs, None, None
    meta = _read(root(out_path) / "neff" / ps["neff_key"] / "meta.json")
    outs = []
    for i, (dt, sh) in enumerate(zip(meta["out_dtypes"], meta["out_shapes"])):
        a = np.load(pd / f"out_{i}.npy")
        outs.append(np.ascontiguousarray(a).view(perf._dtype(dt)).reshape(sh))
    return ps, rs, outs, None
