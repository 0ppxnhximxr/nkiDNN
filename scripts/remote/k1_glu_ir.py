"""K1-T7 확인: ffn_glu_fm(K3)의 IR sha를 K3 묶음(sim, chip, PERF)의 모든 문제에서 기록한다(추적만, 칩 없음).

    NKIDNN_SRC=<트리> bash scripts/sim.sh scripts/remote/k1_glu_ir.py <out.jsonl> [문자열 ...]

트리에는 nkidnn/kernels/ffn_glu.py와 scripts/remote/ffn_glu_check.py, ffn_glu_driver.py(K3 브랜치)가 있어야 한다.
문자열을 주면 그 문자열이 든 문제만(모두 ffn_glu:로 시작하면 그 문제들을 직접). _norm_phases를 norm.PhaseNorm으로 바꾼 사본과 원본을 각각 돌려 줄마다 sha를 비교한다.
"""
import hashlib
import io
import json
import os
import sys
import time

src = os.path.abspath(os.environ["NKIDNN_SRC"])
sys.path.insert(0, src)
sys.path.insert(0, os.path.join(src, "scripts", "remote"))
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
import numpy as np  # noqa: E402
import ffn_glu_check as chk  # noqa: E402

drv = chk.setup()
from nkidnn.bench.drivers._common import build_call  # noqa: E402
from nkidnn.bench.problem import parse  # noqa: E402
from nki.compiler.frontend import FrontendKind, source_to_mlir  # noqa: E402

lines = []
for name in ("sim", "chip"):
    for _, s in chk.parse_suite(name):
        if s not in lines:
            lines.append(s)
for s in chk.PERF.values():
    if s not in lines:
        lines.append(s)
only = sys.argv[2:]
if only and all(o.startswith("ffn_glu:") for o in only):
    lines = list(only)                      # 묶음 밖의 문제를 직접 준다
elif only:
    lines = [s for s in lines if any(o in s for o in only)]
out = sys.argv[1]
for s in lines:
    t0 = time.time()
    p = parse(s)
    os.environ["NEURON_LOGICAL_NC_CONFIG"] = str(p.lnc)
    rec = {"case": s}
    try:
        x = drv.make_inputs(p, np.random.default_rng(p.seed))
        call = build_call(drv, p, x)
        r = source_to_mlir(call.kernel, *list(call.args.values()), target="trn2", lnc=p.lnc,
                           frontend=FrontendKind.TRACER, **call.kw)
        buf = io.StringIO()
        r.module.operation.print(file=buf, enable_debug_info=False, use_local_scope=True)
        txt = buf.getvalue()
        rec.update(status="ok", sha=hashlib.sha256(txt.encode()).hexdigest(), ops=txt.count(" = nisa."))
    except AssertionError as e:
        rec.update(status="assert", msg=str(e)[:200])
    except Exception as e:  # noqa: BLE001
        rec.update(status="error", exc=type(e).__name__, msg=str(e)[:300])
    rec["sec"] = round(time.time() - t0, 1)
    print(json.dumps(rec), flush=True)
    with open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
