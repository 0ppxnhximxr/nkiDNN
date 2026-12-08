"""K1-T9 탐침: 블록 커널을 추적만 해서(컴파일 없이) NKI IR까지 가는 비용과, 그 IR 글이 프로세스를 바꿔도 같은지 본다.

장벽 검사 기록의 키를 "추적한 IR의 sha256"으로 바꾸기 전에 잰다. 추적은 장벽 검사(barrier_check)가 컴파일에 넘기는 것과
같은 길이다: 텐서를 0으로 채운 numpy로 바꾸고, StandaloneKernel + 검사기 켬, frontend.compile(추적 프런트엔드)까지.
IR 글은 위치 정보(loc)를 뺀 출력이다.

    # 인스턴스(코어를 쓰지 않는다. 호스트 CPU만)
    NKIDNN_SRC=<트리> bash ~/nkidnn/remote/run.sh k1_ir_key_probe.py run anima:1:bf16 moss:4224 moss:8192 --reps 2

구성: anima:<B>:<res>(Anima 1024² 블록, 계획기 default 칸과 같은 simple_plan(barriers="split")),
      moss:<L>(MOSS 결합 블록 꼴 fp32 잔차, key_mask, 텍스트 버킷 128 = mask_tail 128, 빠른 경로).
child 하나가 구성 하나를 추적한다. 시간은 추적만(입력 만들기 제외), 메모리는 추적 직전에 최대 RSS를 되돌리고
(/proc/self/clear_refs 5) 추적 뒤 VmHWM을 읽는다(IR 글을 출력하는 메모리 포함).
--save <폴더>는 IR 글을 남긴다(구성 하나에 34~153 MB). 루트 디스크가 아니라 /mnt/scratch/k1-common/ 아래에 둔다.

2026-12-08 인스턴스 실측(호스트 부하 평균 약 30, 두 프로세스 모두 같은 IR sha256):
    anima:1:bf16  추적 18 s, 최대 RSS 330 MB, IR 34 MB      moss:4224  35 s, 385 MB, 65 MB
    moss:8192     79~80 s, 756 MB, 153 MB
"""

import argparse
import gc
import hashlib
import io
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.expanduser(os.environ.get("NKIDNN_SRC", os.path.join(HERE, "..", ".."))))


def _status_kb(field):
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1])
    return -1


def build(case):
    sys.path.insert(0, SRC)
    sys.path.insert(1, HERE)
    os.environ["NKIDNN_SRC"] = SRC
    import spec_block_check as sbc
    from nkidnn.kernels.block_gen import block_gen_fm
    kind, *rest = case.split(":")
    if kind == "anima":
        B, res = int(rest[0]), rest[1]
        spec = sbc.make_spec("anima", res)
        inp = sbc.make_inputs("anima", B, res)
        args = sbc.gen_args(inp, spec)
        plan = sbc.plan_for(spec, inp, "split")
    elif kind == "moss":
        L = int(rest[0])
        tail = int(rest[1]) if len(rest) > 1 else 128
        spec = sbc.moss_like_spec(True)
        mi = sbc.mask_inputs(L - 128, 128, 50)
        args = sbc.mask_gen_args(mi, False)
        plan = sbc.mask_plan(spec, mi, L, tail, "fast", int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2")))
    else:
        raise SystemExit(f"unknown case {case}")
    return block_gen_fm, {**args, "spec": spec, "plan": plan}


def zeros_like_args(kwargs):
    import numpy as np

    def z(t):
        if not hasattr(t, "shape") or not hasattr(t, "dtype"):
            return t
        dt = str(t.dtype).replace("torch.", "")
        if dt == "bfloat16":
            import ml_dtypes
            return np.zeros(tuple(t.shape), ml_dtypes.bfloat16)
        return np.zeros(tuple(t.shape), np.dtype(dt))
    return {k: z(v) for k, v in kwargs.items()}


def trace_text(kernel, allkw):
    """barrier_check의 컴파일 앞부분(compile_kernel_to_nir -> compile_to_bir의 추적)과 같은 길로 MLIR만 만든다."""
    from nki._backends.context import nki_ir_context
    from nki._standalone.execute import _resolve_framework_and_get_kernel_frontend
    kern, frontend = _resolve_framework_and_get_kernel_frontend(kernel, sys._getframe(0), **allkw)
    kern = kern.enable_core_barrier_checker()
    inputs = kern._bind_args((), allkw)
    opts = kern._compile_opts()
    with nki_ir_context(pipeline_options=opts.nki_opt_pipeline_options) as context:
        res = frontend.compile(context, kern, inputs=inputs, target=opts.target, lnc=opts.lnc,
                               artifacts_dir=opts.artifacts_dir, output_names=None,
                               enable_device_dump=opts.enable_device_dump, debug=opts.debug,
                               lower_dma_transpose=opts.lower_dma_transpose)
        buf = io.StringIO()
        res.module.operation.print(file=buf, enable_debug_info=False, use_local_scope=True)
    return buf.getvalue(), opts


def cmd_one(a):
    t0 = time.time()
    kernel, kw = build(a.case)
    allkw = zeros_like_args(kw)
    del kw
    gc.collect()
    build_s = time.time() - t0
    rss0 = _status_kb("VmRSS")
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        hwm_reset = True
    except OSError:
        hwm_reset = False
    t1 = time.time()
    txt, opts = trace_text(kernel, allkw)
    trace_s = time.time() - t1
    rec = {"case": a.case, "pid": os.getpid(), "hashseed": os.environ.get("PYTHONHASHSEED"),
           "lnc": opts.lnc, "target": opts.target, "sha": hashlib.sha256(txt.encode()).hexdigest(),
           "chars": len(txt), "ops": txt.count(" = nisa."), "trace_s": round(trace_s, 2), "build_s": round(build_s, 2),
           "rss_before_mb": round(rss0 / 1024, 1), "hwm_mb": round(_status_kb("VmHWM") / 1024, 1),
           "hwm_reset": hwm_reset}
    if a.save:
        os.makedirs(a.save, exist_ok=True)
        with open(os.path.join(a.save, a.case.replace(":", "_") + f"_{os.getpid()}.mlir"), "w") as f:
            f.write(txt)
    print("IRP " + json.dumps(rec), flush=True)
    return 0


def cmd_run(a):
    rows = []
    for case in a.cases:
        shas = []
        for r in range(a.reps):
            env = dict(os.environ)
            env["PYTHONHASHSEED"] = str(1000 + r)     # 프로세스마다 다른 해시 씨앗(집합 순서가 IR에 새는지)
            env.setdefault("OMP_NUM_THREADS", "1")
            cmd = [sys.executable, os.path.abspath(__file__), "one", case] + (["--save", a.save] if a.save else [])
            p = subprocess.run(cmd, env=env, capture_output=True, text=True)
            rec = None
            for line in p.stdout.splitlines():
                if line.startswith("IRP "):
                    rec = json.loads(line[4:])
            if rec is None:
                rec = {"case": case, "error": (p.stderr or p.stdout)[-800:]}
            rec["rep"] = r
            rows.append(rec)
            shas.append(rec.get("sha"))
            print(json.dumps(rec), flush=True)
        print(json.dumps({"case": case, "deterministic": len(set(shas)) == 1 and shas[0] is not None}), flush=True)
    if a.out:
        with open(a.out, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("one")
    p1.add_argument("case")
    p1.add_argument("--save")
    p2 = sub.add_parser("run")
    p2.add_argument("cases", nargs="+")
    p2.add_argument("--reps", type=int, default=2)
    p2.add_argument("--save")
    p2.add_argument("--out")
    a = ap.parse_args()
    return {"one": cmd_one, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
