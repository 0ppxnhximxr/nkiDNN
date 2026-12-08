"""K1-T9 검증: 장벽 검사 기록의 키가 커널 프로그램(추적한 IR)이고, 그 키가 건전한지(틀린 커널이 기록에 적중하지 않는지).

명령(구성 하나 = 하위 프로세스 하나. 소스 트리는 NKIDNN_SRC, 기록 폴더는 NKIDNN_BARRIER_CHECK_DIR):
  irsha <구성>...   추적만 해서 IR 글(위치 정보 뺌)의 sha256을 찍는다. 이 스크립트 안의 추적 함수를 써서 트리에
                    nkidnn/spec/barrier.py가 없어도(main) 돈다. 두 트리의 블록 커널 IR이 같은지 볼 때 쓴다.
  key <구성>        barrier.trace_ir(추적만) -> IR 키, IR sha, 별칭 키, 추적 소스 파일 목록.
  ensure <구성>     barrier.ensure_barrier_checked -> via(compiled | ir | alias), IR 키, 시간. 실패면 오류 코드.
  keys              (나) 구성을 하나씩 바꾸면(attention 상수, 길이 640·1024, 배치, 마스크 꼬리, LNC, 명세 상수, 잔차
                    dtype) IR 키가 모두 달라야 하고, IR이 다른 모든 쌍은 별칭도 달라야 한다. 같은 구성을 두 프로세스에서
                    추적하면 같아야 한다. 추적 없는 별칭 검사(aliascheck)도 부른다. 컴파일러 없이 돈다.
  aliascheck        별칭만 바꿔 본다(추적 없음): 텐서 하나의 dtype만, 모양만, 계획(정적 인자)만, 커널 객체의 컴파일
                    옵션만(.disable_dead_code_elim()) 다르면 별칭이 달라야 하고, 같은 인자면 같아야 한다.
  scenario          (가)(다)(라): 새 기록 폴더 하나로 트리 A(지금), C1(kernels 파일에 주석·빈 줄만 더함),
                    C2(kernels 밖 blockspec.py에 주석만), M(block_gen.py의 장벽 하나를 뺀 변이)에서 ensure를 차례로
                    부르고 via와 키를 기대와 대조한다. 검사 컴파일을 하므로 neuronx-cc가 있는 인스턴스에서 돈다(코어는
                    쓰지 않는다).
  stale [--expect new|old] [--cases src,ext,aba]  (3) 디스크·메모리 어긋남: 첫 프로세스가 import한 코드와 디스크가
                    어긋난 채 ensure -> 다음 프로세스(디스크의 틀린 코드)가 같은 기록 폴더로 ensure.
                    src: import 뒤 block_gen.py가 장벽 하나를 뺀 판으로 바뀐다.
                    ext: block_gen.py가 읽는 kernels·spec 밖 nkidnn 모듈(nkidnn/k1t9ext/flag.py)이 import 뒤 바뀐다.
                    aba: 패키지 import 뒤 block_gen.py가 바뀌었다가(B) 그 판으로 import된 뒤 원래(A)로 돌아온다.
                    new(고친 판)는 첫 단계가 SourceChangedError, 둘째가 NCC_IXLB034여야 하고, old(고치기 전 트리)는
                    첫 단계가 통과, 둘째가 별칭으로 거짓 통과한다(src는 21973bd, ext·aba는 12fc653의 구멍).
  mutants           barrier.py·nkidnn/__init__.py에 리뷰 변이(X1 정적 인자, X2 텐서 꼴, X3 IR 키의 컴파일 조건, X5 별칭
                    길의 기록 확인, X8 실패 뒤 기록)와 X9(소스 대조 뺌), X10(스냅숏 범위를 kernels·spec으로), X11(pyc 대조
                    뺌)을 하나씩 심은 사본으로 keys·scenario·stale을 돌려 걸리는지 보고, 패치를 역적용해 원본과 sha256이
                    같은지 확인한다.
  real <구성>       실제 크기의 확인(Anima 배치 1, MOSS 4224): 새 기록 폴더에서 A ensure(검사 컴파일) -> A 다시(별칭)
                    -> C1(IR 적중, 추적만).

구성: small:B=1:res=bf16[:L=512][:dc=0][:eps=1e-6][:mask=0][:pad=50]  (Anima 꼴 작은 블록 D 256, head 2, 토큰 L,
          융합 크로스. dc: 셀프 어텐션 상수를 8 ln2 단위로 옮김. eps: FFN 절반의 norm_eps(명세 상수). mask: 셀프
          절반의 key_mask와 mask_tail(0이면 마스크 없음). pad: 샘플마다 끝에서 채운 토큰 수)
      anima:B=1:res=bf16  (Anima 1024² 블록, 계획 simple_plan(barriers="split") = 계획기 default 칸)
      moss:L=4224[:tail=128]  (MOSS 결합 블록 꼴, fp32 잔차, key_mask, 빠른 경로)

    # WSL(추적만): keys, irsha
    NKIDNN_SRC=<트리> NEURON_LOGICAL_NC_CONFIG=2 bash scripts/sim.sh scripts/remote/k1_barrier_key_check.py keys
    # 인스턴스(코어 없음): scenario, real
    NKIDNN_SRC=<트리> bash ~/nkidnn/remote/run.sh k1_barrier_key_check.py scenario --work <폴더>
"""

import argparse
import dataclasses
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.expanduser(os.environ.get("NKIDNN_SRC", os.path.join(HERE, "..", ".."))))
LN2 = math.log(2.0)


def _setup():
    if SRC not in sys.path:
        sys.path.insert(0, SRC)
    if HERE not in sys.path:
        sys.path.insert(1, HERE)
    os.environ["NKIDNN_SRC"] = SRC
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")


def parse_case(case):
    kind, *rest = case.split(":")
    o = {}
    for t in rest:
        k, v = t.split("=", 1)
        o[k] = v
    return kind, o


def build(case):
    """구성 -> (커널, kwargs). 텐서는 numpy(모양과 dtype만 쓰인다)."""
    _setup()
    import numpy as np
    import spec_block_check as sbc
    from nkidnn.kernels.block_gen import block_gen_fm, simple_plan
    lnc = int(os.environ["NEURON_LOGICAL_NC_CONFIG"])
    kind, o = parse_case(case)
    if kind == "small":
        B, res, L = int(o.get("B", 1)), o.get("res", "bf16"), int(o.get("L", 512))
        shape = "small" if L == 512 else f"small_L{L}"
        sbc.SHAPES.setdefault(shape, (256, 256, 128, 1024, L, 512))
        spec = sbc.make_spec(shape, res)
        tail = int(o.get("mask", 0))
        h0, h1, h2 = spec.halves
        if tail:
            h0 = dataclasses.replace(h0, key_mask=True)
        if "eps" in o:
            h2 = dataclasses.replace(h2, norm_eps=float(o["eps"]))
        spec = dataclasses.replace(spec, halves=(h0, h1, h2))
        inp = sbc.make_inputs(shape, B, res)
        args = sbc.gen_args(inp, spec)
        c0 = inp["c_self"]
        dc = int(o.get("dc", 0))
        if dc:
            c0 = (c0 if c0 is not None else 20.0) + dc * 8 * LN2
        plan = simple_plan(spec, score_max={0: c0, 1: inp["c_cross"]}, barriers="split", mask_tail=tail)
        if tail:
            pad = int(o.get("pad", 50))
            m = np.ones((B, L), np.float32)
            m[:, L - pad:] = 0.0
            args["key_mask"] = m
    elif kind == "anima":
        B, res = int(o.get("B", 1)), o.get("res", "bf16")
        spec = sbc.make_spec("anima", res)
        inp = sbc.make_inputs("anima", B, res)
        args = sbc.gen_args(inp, spec)
        plan = sbc.plan_for(spec, inp, "split")
    elif kind == "moss":
        L, tail = int(o.get("L", 4224)), int(o.get("tail", 128))
        spec = sbc.moss_like_spec(True)
        mi = sbc.mask_inputs(L - 128, 128, 50)
        args = sbc.mask_gen_args(mi, False)
        plan = sbc.mask_plan(spec, mi, L, tail, "fast", lnc)
    else:
        raise SystemExit(f"unknown case {case}")
    return block_gen_fm, {**args, "spec": spec, "plan": plan}


def local_irsha(kernel, kwargs):
    """barrier_check와 같은 길(StandaloneKernel + 검사기 켬 + frontend.compile)로 추적만 한 IR 글의 sha256. 트리의
    nkidnn.spec.barrier에 기대지 않는다(main 트리와 비교하려고)."""
    import numpy as np
    from nki._backends.context import nki_ir_context
    from nki._standalone.execute import _resolve_framework_and_get_kernel_frontend

    def z(t):
        if not hasattr(t, "shape") or not hasattr(t, "dtype"):
            return t
        dt = str(t.dtype).replace("torch.", "")
        if dt == "bfloat16":
            import ml_dtypes
            return np.zeros(tuple(t.shape), ml_dtypes.bfloat16)
        return np.zeros(tuple(t.shape), np.dtype(dt))
    allkw = {k: z(v) for k, v in kwargs.items()}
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
    text = buf.getvalue()
    return hashlib.sha256(text.encode()).hexdigest(), len(text)


def _emit(rec):
    print("K1T9 " + json.dumps(rec), flush=True)


def cmd_irsha(a):
    for case in a.cases:
        t0 = time.time()
        try:
            k, kw = build(case)
            sha, n = local_irsha(k, kw)
            _emit({"case": case, "src": SRC, "irsha": sha, "chars": n, "sec": round(time.time() - t0, 1)})
        except AssertionError as e:
            _emit({"case": case, "src": SRC, "assert": str(e)[:300]})
    return 0


def cmd_key(a):
    k, kw = build(a.case)
    from nkidnn.spec import barrier
    t0 = time.time()
    info = barrier.trace_ir(k, kw)
    lnc = int(os.environ["NEURON_LOGICAL_NC_CONFIG"])
    rec = {"case": a.case, "src": SRC, "lnc": lnc, "ir_key": info["ir_key"], "ir_sha": info["ir_sha"],
           "alias": barrier.alias_key(k, kw, lnc), "trace_s": round(time.time() - t0, 1)}
    if a.local:
        rec["local_irsha"] = local_irsha(k, kw)[0]
    if a.sources:
        rec["sources"] = barrier.trace_sources_hash(k)[1]
    _emit(rec)
    return 0


def cmd_ensure(a):
    k, kw = build(a.case)
    from nkidnn.spec import barrier
    t0 = time.time()
    try:
        r = barrier.ensure_barrier_checked(k, kw)
        rec = {"case": a.case, "src": SRC, "result": "OK", **{x: r.get(x) for x in
                                                               ("via", "key", "alias", "cached", "seconds",
                                                                "trace_seconds", "compile_seconds")}}
    except barrier.KernelCompileError as e:
        rec = {"case": a.case, "src": SRC, "result": "FAILED", "code": e.code, "msg": str(e)[:300]}
    rec["wall_s"] = round(time.time() - t0, 1)
    _emit(rec)
    return 0


def cmd_aliascheck(a):
    """별칭만 바꿔 본다(추적 없음). 텐서 dtype만, 모양만, 계획만, 커널 옵션만 다르면 별칭이 달라야 한다."""
    import numpy as np
    k, kw = build("small:B=1:res=bf16")
    _, kw_dc = build("small:B=1:res=bf16:dc=1")
    from nkidnn.spec import barrier
    lnc = int(os.environ["NEURON_LOGICAL_NC_CONFIG"])
    base = barrier.alias_key(k, kw, lnc)
    s1p = kw["h0_s1p"]
    rows = {
        "same": barrier.alias_key(k, dict(kw), lnc) == base,
        "dtype_only": barrier.alias_key(k, {**kw, "h0_s1p": np.zeros(s1p.shape, np.float64)}, lnc) != base,
        "shape_only": barrier.alias_key(k, {**kw, "h0_s1p": np.zeros((s1p.shape[0] + 1,) + s1p.shape[1:], s1p.dtype)},
                                        lnc) != base,
        "static_only": barrier.alias_key(k, {**kw, "plan": kw_dc["plan"]}, lnc) != base,
        "options_only": barrier.alias_key(k.disable_dead_code_elim(), kw, lnc) != base,
        "lnc_only": barrier.alias_key(k, kw, lnc + 1) != base,
    }
    _emit({"cmd": "aliascheck", "src": SRC, "checks": rows, "ok": all(rows.values())})
    return 0 if all(rows.values()) else 1


# ---------------------------------------------------------------- 하위 프로세스

def child(cmd, args, src=None, rec=None, env=None, timeout=None):
    e = dict(os.environ)
    e["NKIDNN_SRC"] = src or SRC
    if rec:
        e["NKIDNN_BARRIER_CHECK_DIR"] = rec
    e.update(env or {})
    p = subprocess.run([sys.executable, os.path.abspath(__file__), cmd] + list(args), env=e, capture_output=True,
                       text=True, timeout=timeout)
    out = [json.loads(ln[5:]) for ln in p.stdout.splitlines() if ln.startswith("K1T9 ")]
    if not out:
        return [{"error": (p.stderr or p.stdout)[-1500:], "rc": p.returncode}]
    return out


def cmd_keys(a):
    """(나): 하나씩 바꾼 구성의 IR 키가 모두 다르다, 같은 구성은 프로세스가 달라도 같다."""
    base = "small:B=1:res=bf16"
    variants = {
        "base": (base, {}),
        "base_again": (base, {"PYTHONHASHSEED": "7"}),
        "const": ("small:B=1:res=bf16:dc=1", {}),             # 셀프 어텐션 상수(계획)
        "length": ("small:B=1:res=bf16:L=640", {}),           # 길이
        "length1024": ("small:B=1:res=bf16:L=1024", {}),      # 길이만(계획 repr이 base와 같다)
        "batch2": ("small:B=2:res=bf16", {}),                 # 배치만
        "eps": ("small:B=1:res=bf16:eps=1e-5", {}),           # 명세 상수(FFN norm_eps)
        "residual": ("small:B=1:res=fp32", {}),               # 잔차 dtype
        "lnc1": (base, {"NEURON_LOGICAL_NC_CONFIG": "1"}),    # LNC
        "mask128": ("small:B=1:res=bf16:mask=128", {}),       # 마스크 꼬리
        "mask256": ("small:B=1:res=bf16:mask=256", {}),
    }
    rows = {}
    for name, (case, env) in variants.items():
        r = child("key", [case, "--local"], env=env)[0]
        rows[name] = r
        print(json.dumps({"variant": name, **{k: r.get(k) for k in ("case", "lnc", "ir_key", "ir_sha", "alias",
                                                                    "local_irsha", "trace_s", "error")}}), flush=True)
    ok = all("error" not in r for r in rows.values())
    same = rows["base"].get("ir_key") == rows["base_again"].get("ir_key") and \
        rows["base"].get("alias") == rows["base_again"].get("alias")
    keyed = [n for n in rows if n != "base_again"]
    distinct_keys = len({rows[n].get("ir_key") for n in keyed}) == len(keyed)
    distinct_ir = len({rows[n].get("ir_sha") for n in keyed}) == len(keyed)
    local_same = all(r.get("local_irsha") == r.get("ir_sha") for r in rows.values())
    # IR이 다른 모든 쌍은 별칭도 달라야 한다(별칭이 같으면 한쪽의 기록으로 다른 쪽을 건너뛴다)
    alias_collide = [(x, y) for i, x in enumerate(keyed) for y in keyed[i + 1:]
                     if rows[x].get("ir_sha") != rows[y].get("ir_sha") and rows[x].get("alias") == rows[y].get("alias")]
    ac = child("aliascheck", [])[0]
    print(json.dumps({"aliascheck": ac.get("checks"), "error": ac.get("error")}), flush=True)
    summ = {"deterministic": same, "distinct_ir_keys": distinct_keys, "distinct_ir_text": distinct_ir,
            "barrier_trace_equals_local_trace": local_same, "alias_collisions": alias_collide,
            "aliascheck_ok": ac.get("ok") is True, "errors": not ok}
    print(json.dumps({"summary": summ}), flush=True)
    good = ok and same and distinct_keys and distinct_ir and local_same and not alias_collide and ac.get("ok") is True
    return 0 if good else 1


def make_tree(dst, edits):
    """SRC의 nkidnn을 dst/nkidnn으로 복사하고 edits {상대 경로: 함수(text) -> text}를 적용한다."""
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(os.path.join(SRC, "nkidnn"), os.path.join(dst, "nkidnn"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    for rel, fn in edits.items():
        p = os.path.join(dst, rel)
        with open(p) as f:
            t = f.read()
        t2 = fn(t)
        assert t2 != t, rel
        with open(p, "w") as f:
            f.write(t2)
    return dst


def _comment_only(text):
    """주석과 빈 줄만 더한다: 모듈 맨 앞과 끝, 그리고 첫 함수 정의 바로 앞(그 뒤의 모든 줄 번호가 밀린다)."""
    i = text.find("\ndef ")
    i = text.find("\n@nki.jit\ndef ") if text.find("\n@nki.jit\ndef ") >= 0 else i
    head = "# K1-T9 시험: 주석만 더한 사본\n\n"
    mid = "\n# 주석만 더한 줄(줄 번호를 민다)\n\n\n"
    return head + text[:i] + mid + text[i:] + "\n# 끝\n"


def cmd_scenario(a):
    _setup()
    work = os.path.abspath(os.path.expanduser(a.work))
    if os.path.exists(work):
        shutil.rmtree(work)
    os.makedirs(work)
    rec = os.path.join(work, "rec")
    import spec_block_check as sbc
    c1 = make_tree(os.path.join(work, "c1"), {"nkidnn/kernels/block_gen.py": _comment_only,
                                              "nkidnn/kernels/attn_proj.py": _comment_only,
                                              "nkidnn/kernels/attention2.py": _comment_only})
    c2 = make_tree(os.path.join(work, "c2"), {"nkidnn/spec/blockspec.py": _comment_only})
    mut = sbc.mutant_src((0,), os.path.join(work, "mut"))
    base = a.case
    rows, bad = [], []

    def step(name, cmd, case, src=None, expect=None, rec_dir=None, env=None, **chk):
        r = child(cmd, [case], src=src, rec=rec_dir or rec, env=env)[0]
        r["step"] = name
        ok = "error" not in r
        for k, v in (expect or {}).items():
            if r.get(k) != v:
                ok = False
        for k, fn in chk.items():
            if not fn(r):
                ok = False
        r["as_expected"] = ok
        rows.append(r)
        if not ok:
            bad.append(name)
        print(json.dumps({x: r.get(x) for x in ("step", "as_expected", "result", "via", "code", "key", "alias",
                                                 "seconds", "trace_seconds", "compile_seconds", "wall_s", "error")
                          if x in r}), flush=True)
        return r

    def ir_files(d=rec):
        p = os.path.join(d, "v2", "ir")
        return sorted(os.listdir(p)) if os.path.isdir(p) else []

    r1 = step("A_first", "ensure", base, expect={"result": "OK", "via": "compiled"})
    K = r1.get("key")
    step("A_again_alias", "ensure", base, expect={"result": "OK", "via": "alias", "key": K})
    step("C1_kernel_comments_ir_hit", "ensure", base, src=c1, expect={"result": "OK", "via": "ir", "key": K},
         alias_new=lambda r: r.get("alias") != r1.get("alias"))
    step("C1_again_alias", "ensure", base, src=c1, expect={"result": "OK", "via": "alias", "key": K})
    step("C2_blockspec_comment_ir_hit", "ensure", base, src=c2, expect={"result": "OK", "via": "ir", "key": K},
         alias_new=lambda r: r.get("alias") != r1.get("alias"))
    n_before = len(ir_files())
    km = child("key", [base], src=mut)[0]
    rows.append({"step": "M_key", **km})
    print(json.dumps({"step": "M_key", "ir_key": km.get("ir_key"), "differs": km.get("ir_key") != K}), flush=True)
    if km.get("ir_key") == K:
        bad.append("M_key")
    step("M_barrier_dropped_caught", "ensure", base, src=mut, expect={"result": "FAILED", "code": "NCC_IXLB034"},
         no_record=lambda r: len(ir_files()) == n_before)
    # (라) 낡은 별칭이 잘못 적중하지 않는가
    step("A_other_length_compiles", "ensure", "small:B=1:res=bf16:L=640", expect={"result": "OK", "via": "compiled"},
         new_key=lambda r: r.get("key") != K)
    # 정적 인자만(어텐션 상수), 텐서 꼴만(길이 1024, 계획 repr은 같다) 다른 호출: 별칭에 적중하지 않고 새로 검사한다
    step("A_const_only_compiles", "ensure", "small:B=1:res=bf16:dc=1", expect={"result": "OK", "via": "compiled"},
         new_key=lambda r: r.get("key") != K)
    step("A_shape_only_compiles", "ensure", "small:B=1:res=bf16:L=1024", expect={"result": "OK", "via": "compiled"},
         new_key=lambda r: r.get("key") != K)
    # 키에 들어가는 환경 변수(NKI_*)가 다르면 같은 IR이어도 다른 기록이다. 캐시 스위치는 키에 들어가지 않는다
    step("A_nki_env_changes_key", "ensure", base, env={"NKI_K1T9_PROBE": "1"},
         expect={"result": "OK", "via": "compiled"}, new_key=lambda r: r.get("key") != K)
    step("A_cache_switch_ignored", "ensure", base, env={"NKI_ENABLE_TRACE_CACHE": "0"},
         expect={"result": "OK", "via": "alias", "key": K})
    os.remove(os.path.join(rec, "v2", "ir", K + ".json"))      # 별칭은 남기고 기록만 지운다
    step("A_alias_without_record_recompiles", "ensure", base, expect={"result": "OK", "via": "compiled", "key": K})
    ap = os.path.join(rec, "v2", "alias", r1["alias"] + ".json")
    with open(ap) as f:
        al = json.load(f)
    al["format"] = "nkidnn-barrier-alias/1"                     # 판 번호가 다른 별칭은 읽지 않는다
    with open(ap, "w") as f:
        json.dump(al, f)
    step("A_alias_old_format_ignored", "ensure", base, expect={"result": "OK", "via": "ir", "key": K})
    # 판 번호가 다른 IR 기록(같은 경로)과 예전 형식의 기록(폴더 해시 키, 기록 폴더 바로 아래)은 읽지 않는다
    rec2 = os.path.join(work, "rec_old")
    os.makedirs(os.path.join(rec2, "v2", "ir"))
    with open(os.path.join(rec2, "v2", "ir", K + ".json"), "w") as f:
        json.dump({"format": "nkidnn-barrier-record/1", "ok": True, "ir_key": K}, f)
    with open(os.path.join(rec2, "0" * 64 + ".json"), "w") as f:
        json.dump({"ok": True}, f)
    step("A_old_format_record_ignored", "ensure", base, rec_dir=rec2, expect={"result": "OK", "via": "compiled",
                                                                               "key": K})
    summ = {"steps": len(rows), "not_as_expected": bad, "ir_records": len(ir_files()),
            "aliases": len(os.listdir(os.path.join(rec, "v2", "alias")))}
    print(json.dumps({"summary": summ}), flush=True)
    if a.out:
        with open(os.path.expanduser(a.out), "a") as f:
            for r in rows:
                f.write(json.dumps({"cmd": "scenario", **r}) + "\n")
    if not a.keep:
        shutil.rmtree(work, ignore_errors=True)
    return 0 if not bad else 1


def cmd_stalechild(a):
    """stale의 한 단계(하위 프로세스). 경우(--case):
      src: first는 올바른 코드를 import한 뒤 디스크의 block_gen.py를 장벽 하나를 뺀 판으로 바꾸고 ensure.
      ext: 트리의 block_gen.py가 nkidnn/k1t9ext/flag.py(kernels·spec 밖)의 DROP을 읽는다. first는 DROP=()로 import한
           뒤 디스크의 flag.py를 DROP=(0,)으로 바꾸고 ensure.
      aba: 디스크의 block_gen.py는 장벽을 뺀 판(A)이다. first는 import nkidnn(스냅숏 A) -> 디스크를 올바른 판(B)으로
           -> block_gen import(B) -> 디스크를 A로 되돌림 -> ensure.
    second: 지금 디스크의 코드로 ensure."""
    import spec_block_check as sbc
    _setup()
    bg_path = os.path.join(SRC, "nkidnn", "kernels", "block_gen.py")
    if a.step == "first" and a.case == "aba":
        import nkidnn  # noqa: F401  (스냅숏 = 디스크의 A)
        with open(bg_path + ".clean") as f:
            clean = f.read()
        with open(bg_path) as f:
            racy = f.read()
        with open(bg_path, "w") as f:
            f.write(clean)
        k, kw = build("small:B=1:res=bf16")       # block_gen = B(올바른 판)
        with open(bg_path, "w") as f:
            f.write(racy)
    else:
        k, kw = build("small:B=1:res=bf16")
        if a.step == "first" and a.case == "src":
            with open(bg_path) as f:
                t = f.read()
            assert t.count(sbc.MUT_LINE) == 1
            with open(bg_path, "w") as f:
                f.write(t.replace(sbc.MUT_LINE, "        if si in barriers and si not in (0,):  # MUT\n"))
        elif a.step == "first" and a.case == "ext":
            with open(os.path.join(SRC, "nkidnn", "k1t9ext", "flag.py"), "w") as f:
                f.write("DROP = (0,)\n")
    from nkidnn.spec import barrier
    try:
        r = barrier.ensure_barrier_checked(k, kw)
        rec = {"result": "OK", "via": r.get("via"), "key": r.get("key")}
    except barrier.KernelCompileError as e:
        rec = {"result": "FAILED", "code": e.code}
    except Exception as e:  # noqa: BLE001
        rec = {"result": "ERROR", "exc": type(e).__name__, "msg": str(e)[:300]}
    _emit({"case": a.case, "step": a.step, "src": SRC, **rec})
    return 0


def _stale_tree(work, case):
    """경우마다 SRC를 복사하고 그 경우의 디스크 상태를 만든다."""
    import spec_block_check as sbc
    tree = os.path.join(work, case, "tree")
    shutil.copytree(os.path.join(SRC, "nkidnn"), os.path.join(tree, "nkidnn"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    bg = os.path.join(tree, "nkidnn", "kernels", "block_gen.py")
    with open(bg) as f:
        t = f.read()
    assert t.count(sbc.MUT_LINE) == 1
    if case == "ext":
        os.makedirs(os.path.join(tree, "nkidnn", "k1t9ext"))
        with open(os.path.join(tree, "nkidnn", "k1t9ext", "__init__.py"), "w") as f:
            f.write("")
        with open(os.path.join(tree, "nkidnn", "k1t9ext", "flag.py"), "w") as f:
            f.write("DROP = ()\n")
        imp = "from nkidnn.spec.callcheck import check_kernel_args\n"
        assert t.count(imp) == 1
        t = t.replace(imp, imp + "from nkidnn.k1t9ext.flag import DROP\n")
        t = t.replace(sbc.MUT_LINE, "        if si in barriers and si not in DROP:\n")
    elif case == "aba":
        with open(bg + ".clean", "w") as f:
            f.write(t)
        t = t.replace(sbc.MUT_LINE, "        if si in barriers and si not in (0,):  # MUT A\n")
    with open(bg, "w") as f:
        f.write(t)
    return tree


def cmd_stale(a):
    """(3) 디스크·메모리 어긋남 재현(경우 src, ext, aba). new: first SourceChangedError, second NCC_IXLB034.
    old(고치기 전 트리): first 통과, second 별칭으로 거짓 통과. 대조(새 기록 폴더, second)는 늘 NCC_IXLB034."""
    _setup()
    work = os.path.abspath(os.path.expanduser(a.work))
    if os.path.exists(work):
        shutil.rmtree(work)
    os.makedirs(work)
    oks = {}
    for case in a.cases.split(","):
        tree = _stale_tree(work, case)
        rec = os.path.join(work, case, "rec")
        r1 = child("stalechild", ["first", "--case", case], src=tree, rec=rec)[0]
        r2 = child("stalechild", ["second", "--case", case], src=tree, rec=rec)[0]
        r3 = child("stalechild", ["second", "--case", case], src=tree, rec=os.path.join(work, case, "rec_fresh"))[0]
        if a.expect == "new":
            ok = (r1.get("exc") == "SourceChangedError" and r2.get("result") == "FAILED"
                  and r2.get("code") == "NCC_IXLB034")
        else:
            ok = r1.get("result") == "OK" and r2.get("result") == "OK" and r2.get("via") == "alias"
        ok = ok and r3.get("result") == "FAILED" and r3.get("code") == "NCC_IXLB034"
        oks[case] = ok
        for name, r in (("first", r1), ("second", r2), ("control_fresh", r3)):
            print(json.dumps({"stale": f"{case}/{name}", **{x: r.get(x) for x in ("result", "via", "code", "exc",
                                                                                    "msg", "error") if x in r}}),
                  flush=True)
    print(json.dumps({"summary": {"stale": a.expect, "cases": oks, "as_expected": all(oks.values())}}), flush=True)
    if not a.keep:
        shutil.rmtree(work, ignore_errors=True)
    return 0 if all(oks.values()) else 1


_B = os.path.join("nkidnn", "spec", "barrier.py")
_I = os.path.join("nkidnn", "__init__.py")
# 리뷰 변이(리뷰어의 r9_mkmut.py와 같은 바꾸기) + X9(소스 대조를 뺀다), X10(스냅숏 범위를 kernels·spec으로 줄이고 범위 밖
# nkidnn 파일은 처음 읽은 값을 쓴다), X11(로드된 모듈의 pyc 대조를 뺀다). (파일, 바꿀 글, 바꾼 글)
MUTANTS = {
    "X1_alias_no_static": [(_B, "            sig.append((k, repr(v)))", "            sig.append((k, \"static\"))")],
    "X2_alias_no_shape": [(_B, "            sig.append((k, tuple(int(n) for n in v.shape), _dtype_name(v)))",
                           "            sig.append((k, _dtype_name(v)))")],
    "X3_irkey_no_cond": [(_B, "                key = ir_key(sha, cond)", "                key = ir_key(sha, {})")],
    "X5_alias_no_record_check": [
        (_B, "        if al is not None and al.get(\"alias\") == akey and has_record(al.get(\"ir_key\", \"\"), path):",
         "        if al is not None and al.get(\"alias\") == akey:")],
    "X8_record_on_failure": [
        (_B, "        except Exception as e:  # noqa: BLE001\n            msg = str(e)",
         "        except Exception as e:  # noqa: BLE001\n            if info.get(\"ir_key\"):\n"
         "                _write(os.path.join(records_root(), \"ir\", info[\"ir_key\"] + \".json\"), "
         "{\"format\": RECORD_FORMAT, \"ok\": True, \"ir_key\": info[\"ir_key\"]})\n            msg = str(e)")],
    "X9_no_source_check": [(_B, "        check_sources_unchanged(kernel)\n        al = _read(", "        al = _read("),
                           (_B, "        check_sources_unchanged(kernel)\n        _write(os.path.join(rd, \"alias\"",
                            "        _write(os.path.join(rd, \"alias\"")],
    "X10_snapshot_kernels_spec_only": [
        (_I, "        dirs[:] = sorted(x for x in dirs if x != \"__pycache__\")",
         "        dirs[:] = sorted(x for x in dirs if x in (\"kernels\", \"spec\")) if d == root else []"),
        (_B, "    if os.path.abspath(path).startswith(_PKG_DIR + os.sep):\n        raise SourceChangedError(",
         "    if False:\n        raise SourceChangedError(")],
    "X11_no_pyc_check": [(_B, "    loaded = [r for r, p in zip(rel, files) if _loaded_differs(p)]", "    loaded = []")],
}


def cmd_mutants(a):
    """변이마다 사본 트리를 만들어 keys·scenario·stale을 돌리고(하나라도 실패하면 걸린 것), 패치를 역적용해 원본과
    sha256이 같은지 본다."""
    work = os.path.abspath(os.path.expanduser(a.work))
    os.makedirs(work, exist_ok=True)
    origs = {}
    for rel in (_B, _I):
        with open(os.path.join(SRC, rel)) as f:
            origs[rel] = f.read()
    sha0 = {rel: hashlib.sha256(t.encode()).hexdigest() for rel, t in origs.items()}
    table, bad = [], []
    names = [n for n in MUTANTS if not a.only or n in a.only.split(",")]
    for name in names:
        d = os.path.join(work, name)
        if os.path.exists(d):
            shutil.rmtree(d)
        shutil.copytree(os.path.join(SRC, "nkidnn"), os.path.join(d, "nkidnn"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        texts = dict(origs)
        for rel, x, y in MUTANTS[name]:
            assert texts[rel].count(x) == 1, (name, x)
            texts[rel] = texts[rel].replace(x, y)
        for rel in texts:
            with open(os.path.join(d, rel), "w") as f:
                f.write(texts[rel])
        row = {"mutant": name, "files": sorted({rel for rel, _, _ in MUTANTS[name]})}
        e = dict(os.environ, NKIDNN_SRC=d)
        for cmd, extra in (("keys", []), ("scenario", ["--work", os.path.join(work, name + "_scn")]),
                           ("stale", ["--work", os.path.join(work, name + "_stale")])):
            p = subprocess.run([sys.executable, os.path.abspath(__file__), cmd] + extra, env=e, capture_output=True,
                               text=True)
            summ = [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith('{"summary"')]
            s_ = summ[-1]["summary"] if summ else {"error": (p.stderr or p.stdout)[-300:]}
            row[cmd] = {"rc": p.returncode, "detail": {k: v for k, v in s_.items()
                                                      if k in ("not_as_expected", "alias_collisions", "aliascheck_ok",
                                                               "cases", "error")}}
        row["caught"] = any(row[c]["rc"] != 0 for c in ("keys", "scenario", "stale"))
        # 패치 역적용: 변이 사본을 되돌리면 원본과 같아야 한다
        back = {}
        for rel in origs:
            with open(os.path.join(d, rel)) as f:
                back[rel] = f.read()
        for rel, x, y in MUTANTS[name]:
            back[rel] = back[rel].replace(y, x)
        row["reverted_sha_equal"] = all(hashlib.sha256(back[r].encode()).hexdigest() == sha0[r] for r in origs)
        if not (row["caught"] and row["reverted_sha_equal"]):
            bad.append(name)
        table.append(row)
        print(json.dumps(row), flush=True)
        shutil.rmtree(d, ignore_errors=True)
    print(json.dumps({"summary": {"mutants": len(table), "not_caught_or_not_reverted": bad,
                                  "orig_sha": {r: s[:12] for r, s in sha0.items()}}}), flush=True)
    if a.out:
        with open(os.path.expanduser(a.out), "a") as f:
            for r in table:
                f.write(json.dumps(r) + "\n")
    return 0 if not bad else 1


def cmd_real(a):
    """실제 크기: 새 기록 폴더에서 A(검사 컴파일) -> A 다시(별칭) -> C1(주석만 더한 kernels, IR 적중)."""
    _setup()
    work = os.path.abspath(os.path.expanduser(a.work))
    if os.path.exists(work):
        shutil.rmtree(work)
    os.makedirs(work)
    rec = os.path.join(work, "rec")
    c1 = make_tree(os.path.join(work, "c1"), {"nkidnn/kernels/block_gen.py": _comment_only,
                                              "nkidnn/kernels/attn_proj.py": _comment_only})
    rows, bad = [], []
    for name, src, want in (("A_first", None, "compiled"), ("A_again", None, "alias"), ("C1", c1, "ir")):
        r = child("ensure", [a.case], src=src, rec=rec)[0]
        r["step"] = name
        r["as_expected"] = r.get("result") == "OK" and r.get("via") == want and (
            not rows or r.get("key") == rows[0].get("key"))
        rows.append(r)
        if not r["as_expected"]:
            bad.append(name)
        print(json.dumps({x: r.get(x) for x in ("step", "as_expected", "result", "via", "code", "key", "seconds",
                                                 "trace_seconds", "compile_seconds", "wall_s", "error") if x in r}),
              flush=True)
    print(json.dumps({"summary": {"case": a.case, "not_as_expected": bad}}), flush=True)
    if a.out:
        with open(os.path.expanduser(a.out), "a") as f:
            for r in rows:
                f.write(json.dumps({"cmd": "real", "case": a.case, **r}) + "\n")
    shutil.rmtree(work, ignore_errors=True)
    return 0 if not bad else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("irsha")
    p.add_argument("cases", nargs="+")
    p = sub.add_parser("key")
    p.add_argument("case")
    p.add_argument("--local", action="store_true", help="이 스크립트의 추적으로도 IR sha를 구해 같은지 본다")
    p.add_argument("--sources", action="store_true", help="추적 소스 파일 목록을 찍는다")
    p = sub.add_parser("ensure")
    p.add_argument("case")
    sub.add_parser("keys")
    sub.add_parser("aliascheck")
    p = sub.add_parser("stalechild")
    p.add_argument("step", choices=["first", "second"])
    p.add_argument("--case", choices=["src", "ext", "aba"], default="src")
    p = sub.add_parser("stale")
    p.add_argument("--expect", choices=["new", "old"], default="new")
    p.add_argument("--cases", default="src,ext,aba")
    p.add_argument("--work", default="/mnt/scratch/k1-common/t9_stale")
    p.add_argument("--keep", action="store_true")
    p = sub.add_parser("mutants")
    p.add_argument("--work", default="/mnt/scratch/k1-common/t9_mutants")
    p.add_argument("--only", default="")
    p.add_argument("--out")
    p = sub.add_parser("scenario")
    p.add_argument("--case", default="small:B=1:res=bf16")
    p.add_argument("--work", default="/mnt/scratch/k1-common/t9_scenario")
    p.add_argument("--keep", action="store_true")
    p.add_argument("--out")
    p = sub.add_parser("real")
    p.add_argument("case")
    p.add_argument("--work", default="/mnt/scratch/k1-common/t9_real")
    p.add_argument("--out")
    a = ap.parse_args()
    return {"irsha": cmd_irsha, "key": cmd_key, "ensure": cmd_ensure, "keys": cmd_keys, "aliascheck": cmd_aliascheck,
            "scenario": cmd_scenario, "stalechild": cmd_stalechild, "stale": cmd_stale, "mutants": cmd_mutants,
            "real": cmd_real}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
