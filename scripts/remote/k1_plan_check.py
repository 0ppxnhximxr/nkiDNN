"""K1-T2 확인: 커널이 추적 단계에서 고른 SBUF 계획을 출력해 대조하고, 넘치는 크기가 추적 단계 assert로 걸리는지 본다.

    NKIDNN_SRC=<트리> bash scripts/sim.sh scripts/remote/k1_plan_check.py [--sim]

1. 계획 고정: 같은 크기에서 출력 bf16(실제 구성)과 fp32 출력 검증 변형(out_dtype=float32)의 계획이 같은가.
   커널이 부르는 계획 함수를 감싸 반환값을 기록한다(추적만 한다, source_to_mlir). pin_plan=False(예전 동작)도 같이 보인다.
2. 자동 계획: attn_front_fm이 MOSS 폭(D=F=3072)에서 assert 없이 계획을 고르는가, Anima에서는 예전 고정값과 같은가.
3. assert 경계: attn_back_fm과 attention_fm의 SBUF assert가 칩 컴파일 결과와 맞는가(컴파일까지 가지 않는다).
   main 커널을 칩에서 컴파일만 해 본 결과(scripts/remote/k1_compile_probe.py)로 기대값을 정했다: 컴파일되는 구성은
   assert 없이 추적되고(ok), 컴파일이 실패하는 구성은 추적 단계 assert로 멈춘다. 리뷰에서 짚은 구성(main에서 컴파일됨)도 넣었다.
--sim이면 MOSS 폭 attn_front_fm을 시뮬레이터로 돌려 판정(bench run)까지 한다.
"""

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.expanduser(os.environ.get("NKIDNN_SRC", os.path.join(HERE, "..", ".."))))
sys.path.insert(0, SRC)
sys.path.insert(1, HERE)
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import k1_cases  # noqa: E402

LOG = []


def _wrap(mod, name, tag):
    fn = getattr(mod, name)

    def w(*a, **k):
        r = fn(*a, **k)
        LOG.append((tag, a, k, r))
        return r
    setattr(mod, name, w)


def _install():
    from nkidnn.kernels import attn_proj, cross_half, ffn, ffn_fp8
    _wrap(ffn, "ffn_plan", "ffn_plan")
    _wrap(ffn_fp8, "ffn_fp8_plan", "ffn_fp8_plan")
    _wrap(cross_half, "cross_half_plan", "cross_half_plan")
    _wrap(cross_half, "cross_half_sbuf_bytes", "cross_bytes")
    _wrap(attn_proj, "attn_front_plan", "front_plan")
    _wrap(attn_proj, "attn_back_plan", "back_plan")
    _wrap(attn_proj, "attn_back_sbuf_bytes", "back_bytes")


def trace(name, **extra):
    """구성 name을 추적한다 -> (상태, 기록한 계획 목록)."""
    from nki.compiler.frontend import FrontendKind, source_to_mlir
    kern, args, kw, lnc = k1_cases.build(name)
    kw.update(extra)
    LOG.clear()
    try:
        source_to_mlir(kern, *args, target="trn2", lnc=lnc, frontend=FrontendKind.TRACER, **kw)
        st = "ok"
    except AssertionError as e:
        st = "assert: " + str(e)[:200]
    return st, list(LOG)


def _summary(log):
    """기록 -> 사람이 읽는 계획 요약."""
    out = []
    for tag, a, k, r in log:
        if tag == "ffn_plan" or tag == "ffn_fp8_plan":
            out.append(f"{tag}: tok_block={r[0]} ln_chunk={r[1]} ln_keep_d={r[2]} bytes={r[3]}")
        elif tag == "cross_half_plan":
            out.append(f"cross_half_plan(out_bytes={a[10] if len(a) > 10 else k.get('out_bytes')}, n_io={a[12] if len(a) > 12 else k.get('n_io')})"
                       f": keep_d={r[0]} n_hn={r[1]} bytes={r[2]}")
        elif tag == "cross_bytes":
            n_out = a[12] if len(a) > 12 else None
            out.append(f"cross_half_sbuf_bytes(keep_d={a[6]}, n_hn={a[7]}, out_bytes={a[9]}, n_io={a[11]}, n_out={n_out})"
                       f" = {r}")
        elif tag == "front_plan":
            out.append(f"attn_front_plan: tok_block={r[0]} ln_chunk={r[1]} ln_keep_d={r[2]} bytes={r[3]}")
        elif tag == "back_plan":
            out.append(f"attn_back_plan: tok_block={r[0]} bytes={r[1]}")
        elif tag == "back_bytes":
            out.append(f"attn_back_sbuf_bytes(block={a[3]}, out_bytes={a[6] if len(a) > 6 else 2}) = {r}")
    seen, uniq = set(), []
    for s in out:                    # LNC 2는 코어마다 한 번씩 추적한다: 같은 줄은 한 번만
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


def _plan_key(log):
    """계산 경로의 계획만(검증용 출력 바이트를 뺀 것)."""
    key = []
    for tag, a, k, r in log:
        if tag in ("ffn_plan", "ffn_fp8_plan", "front_plan"):
            key.append((tag, tuple(r[:3])))
        elif tag == "cross_half_plan":
            key.append((tag, tuple(r[:2]), a[12] if len(a) > 12 else k.get("n_io")))
        elif tag == "back_plan":
            key.append((tag, r[0]))
    return key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    args = ap.parse_args()
    _install()
    fails = 0
    print(f"source: {SRC}\n")

    print("== 1. 계획 고정: 출력 bf16(실제 구성) 대 fp32 출력 검증 변형 ==")
    pairs = [
        ("b:ffn:D=2048,H=8192,L=4096,B=1", "b:ffn:D=2048,H=8192,L=4096,B=1,out=fp32"),
        ("b:ffn:D=3072,H=8192,L=1100,B=1", "b:ffn:D=3072,H=8192,L=1100,B=1,out=fp32"),
        ("b:cross:D=2048,N=512,L=4096,B=1", "b:cross:D=2048,N=512,L=4096,B=1,out=fp32"),
        ("b:cross:D=2048,N=512,L=4096,B=2", "b:cross:D=2048,N=512,L=4096,B=2,out=fp32"),
        ("b:back:D=2048,L=4096,B=1,tok_block=0", "b:back:D=2048,L=4096,B=1,out=fp32,tok_block=0"),
    ]
    for prod, val in pairs:
        extra_p, extra_v = {}, {}
        if "tok_block=0" in prod:                 # attn_back_fm의 자동 계획(tok_block="auto")
            prod, val = prod.replace(",tok_block=0", ""), val.replace(",tok_block=0", "")
            extra_p = extra_v = {"tok_block": "auto"}
        sp, lp = trace(prod, **extra_p)
        sv, lv = trace(val, **extra_v)
        so, lo = trace(val, pin_plan=False, **extra_v)
        same = sp == "ok" and sv == "ok" and _plan_key(lp) == _plan_key(lv)
        fails += not same
        print(f"[{'SAME' if same else 'DIFF'}] {prod}")
        print(f"   실제 구성({sp}):"); [print("      " + s) for s in _summary(lp)]
        print(f"   fp32 출력, 계획 고정({sv}):"); [print("      " + s) for s in _summary(lv)]
        print(f"   fp32 출력, pin_plan=False(예전 동작)({so}): 계산 경로 계획 {'같음' if _plan_key(lo) == _plan_key(lp) else '다름'}")
        [print("      " + s) for s in _summary(lo)]

    print("\n== 2. attn_front_fm 자동 계획 ==")
    for name, expect in [("b:front:D=2048,L=4096,B=1", (512, True)), ("b:front:D=2048,L=4096,B=1,res=fp32", (512, True)),
                         ("b:front:D=2048,F=256,L=4096,B=1,proj=v,res=fp32", (1024, True)),
                         ("b:front:D=3072,L=1100,B=1", None), ("b:front:D=3072,L=1100,B=1,res=fp32", None),
                         ("b:front:D=3072,L=1100,B=1,proj=q", None), ("b:front:D=6144,L=1100,B=1", None)]:
        st, lg = trace(name)
        plan = [r for t, a, k, r in lg if t == "front_plan"]
        ok = st == "ok" and (expect is None or (plan and (plan[0][0], plan[0][2]) == expect))
        fails += not ok
        print(f"[{'OK' if ok else 'FAIL'}] {name}: {st}; " + "; ".join(_summary(lg)))

    print("\n== 3. assert 경계: 칩 컴파일 결과와 대조 ==")
    # 기대값의 근거는 줄 끝 주석: "컴파일" = main 커널이 칩 컴파일을 통과, 그 밖은 실패 코드(2026-12-08).
    checks = [
        ("b:back:D=6144,L=4096,B=1", {}, "ok"),                             # Krea 폭, 기본 tok_block 1024: 컴파일
        ("b:back:D=6144,L=4096,B=1", {"tok_block": "auto"}, "ok"),          # 자동 계획
        ("b:back:D=6144,L=8192,B=1,tok_block=2040", {}, "ok"),              # 컴파일
        ("b:back:D=6144,L=8192,B=1,tok_block=2048", {}, "assert"),          # NCC_IBIR229
        ("b:back:D=6144,F=6400,L=8192,B=1,tok_block=1960", {}, "ok"),       # 컴파일
        ("b:back:D=6144,F=6400,L=8192,B=1,tok_block=1984", {}, "assert"),   # NCC_IBIR229
        ("b:back:D=3072,L=4096,B=1", {}, "ok"),                             # MOSS 폭
        ("b:back:D=2048,L=4096,B=2", {}, "ok"),                             # Anima
        ("b:attn:G=2,Tq=128,Tk=49280,kernel=fm", {}, "ok"),                 # 긴 key, 빠른 경로: 컴파일
        ("b:attn:G=2,Tq=128,Tk=49408,kernel=fm", {}, "assert"),             # NCC_EGCA111
        ("b:attn:G=2,Tq=128,Tk=49280,kernel=fm,path=general", {}, "ok"),    # 긴 key, 일반 경로: 컴파일
        ("b:attn:G=2,Tq=128,Tk=49408,kernel=fm,path=general", {}, "assert"),  # NCC_EGCA111
        ("b:attn:G=2,Tq=49152,Tk=128,kernel=fm", {}, "ok"),                 # 긴 query, 빠른 경로: 컴파일
        ("b:attn:G=2,Tq=49280,Tk=128,kernel=fm", {}, "assert"),             # NCC_EGCA111
        ("b:attn:G=2,Tq=19840,Tk=128,kernel=fm,path=general", {}, "ok"),    # 긴 query, 일반 경로: 컴파일
        ("b:attn:G=2,Tq=19968,Tk=128,kernel=fm,path=general", {}, "assert"),  # NCC_EGCA111
        ("b:attn:G=16,Tq=9984,kernel=fm,path=general", {}, "ok"),           # 리뷰 B1의 구성들(main에서 컴파일)
        ("b:attn:G=2,Tq=9984,kernel=fm,path=general", {}, "ok"),
        ("b:attn:G=2,Tq=10496,kernel=fm,path=general", {}, "ok"),
        ("b:attn:G=2,Tq=12288,kernel=fm", {}, "ok"),
        ("b:attn:G=2,Tq=13056,kernel=fm", {}, "ok"),
        ("b:attn:G=2,Tq=9216,kernel=fm", {}, "ok"),                         # 1536², 빠른 경로
        ("b:attn:G=16,Tq=4096,kernel=fm,path=general", {}, "ok"),           # Anima
    ]
    for name, extra, expect in checks:
        st, lg = trace(name, **extra)
        ok = st.startswith(expect)
        fails += not ok
        print(f"[{'OK' if ok else 'FAIL'}] {name} {extra}: {st}; " + "; ".join(_summary(lg)))

    if args.sim:
        print("\n== 4. 시뮬레이터: MOSS 폭 attn_front_fm(자동 계획) ==")
        for prob in ("front:D=3072,L=1100,B=1", "front:D=3072,L=1100,B=1,res=fp32", "front:D=3072,L=1100,B=1,proj=q"):
            env = dict(os.environ, PYTHONPATH=SRC, OMP_NUM_THREADS="1")
            p = subprocess.run([sys.executable, "-m", "nkidnn.bench", "run", prob, "--mode", "sim", "--no-record"],
                               env=env, capture_output=True, text=True, cwd=SRC)
            line = (p.stdout.strip().splitlines() or ["(no output)"])[-1]
            fails += p.returncode != 0
            print(f"[{'OK' if p.returncode == 0 else 'FAIL'}] {line}")
    print(f"\nfailures: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
