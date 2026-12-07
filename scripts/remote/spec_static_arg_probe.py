"""스펙 Q11 탐침: 블록 명세(frozen dataclass)를 @nki.jit 커널의 정적 인자로 넘길 수 있는가.

작은 커널 spec_probe_kernel(x, spec)은 명세의 모든 필드에서 나온 상수 넷을 x의 열 구간 넷에 더하거나
곱한다(명세의 dim이 3의 배수면 곱하기, 아니면 더하기. FfnHalf 자리는 부호를 바꾼다). 그래서 명세가 다르면
출력이 다르고, 캐시가 다른 명세의 커널을 내주면 출력이 그 명세의 기대값과 맞는다(섞임 검출).
커널 본문은 추적할 때만 실행되므로 본문에서 센 횟수(TRACES)가 곧 추적 횟수다. 캐시가 맞으면 늘지 않는다.

경로(--path). 경로마다 프로세스를 따로 띄운다(nki 메모리 캐시가 커널 함수에 붙어 경로끼리 섞이므로):
  keys          칩 없이: nki의 실제 캐시 키 함수(_generate_cache_key, _generate_trace_cache_key)로
                모든 명세(기준 + 한 필드 변형 + 튜플 꼴)의 키가 갈리는지 본다. WSL에서도 돈다
  execute       nki.execute(kernel, x_np, spec)
  eager         kernel(x_neuron, spec)  (TorchNeuron eager 디스패치)
  compile_arg   torch.compile(lambda x, s: kernel(x, s), backend="neuron")(x_neuron, spec)
  compile_const 명세마다 torch.compile(lambda x: kernel(x, SPEC))(x_neuron)  (명세가 그래프 상수)

묶음(--set):
  basic   A, A(같은 객체), A(값이 같은 새 객체), A의 깊은 필드 하나 변형, MOSS 결합, MOSS 텍스트, A, 깊은 변형.
          --phase 2면 끝에 처음 보는 명세(A의 잔차 fp32) 하나를 더한다
  fields  A, MOSS 결합, MOSS 텍스트와 그 한 필드 변형 전부를 한 번씩, 그다음 전부를 한 번 더
--form dataclass|tuple: 명세를 그대로 넘길지 as_tuple()로 펼쳐 넘길지.

--wrong closure: 명세를 전역에서 읽고 상수 tag만 인자로 넘기는 틀린 커널(검증의 검증). eager에서 FAIL이어야 한다.

인스턴스(트랙 사본, 논리 코어 2, 잠금 래퍼 corerun.sh가 NEURON_RT_VISIBLE_CORES를 정한다).
추적 캐시는 경로마다 새 폴더(NKI_TRACE_CACHE_URL)를 써서 경로끼리, 공유 캐시와 섞이지 않게 한다:
  D=~/nkidnn/out/link/l_t1
  NKIDNN_SRC=~/nkidnn/link/src NKI_TRACE_CACHE_URL=$D/tc_eager NKI_TRACE_CACHE_VERBOSE=1 \\
    bash ~/nkidnn/remote/corerun.sh 2 bash ~/nkidnn/remote/run.sh \\
    ~/nkidnn/link/remote/spec_static_arg_probe.py --path eager --set basic --phase 1 --out $D/eager.p1.json
  (--phase 2는 같은 명령을 새 프로세스로 다시. 추적 캐시 목록: 같은 NKI_TRACE_CACHE_URL로
   bash ~/nkidnn/remote/run.sh -m nki.compiler._trace_cache list)
WSL(키만):
  wsl.exe -d Ubuntu -- bash -lc "cd /mnt/d/Claude_Project/nkiDNN-wt/link && NKIDNN_SRC=. bash scripts/sim.sh scripts/remote/spec_static_arg_probe.py --path keys"
종료 코드 0이면 그 경로의 판정이 모두 통과.
"""

import argparse
import collections
import contextlib
import dataclasses
import hashlib
import importlib.util
import io
import json
import os
import sys
import time

import numpy as np

SRC = os.path.abspath(os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/src")))
sys.path.insert(0, SRC)

import nki  # noqa: E402
import nki.isa as nisa  # noqa: E402
import nki.language as nl  # noqa: E402

from nkidnn.spec import AttnHalf, BlockSpec, FfnHalf, from_tuple  # noqa: E402
from nkidnn.spec.variants import one_field_variants  # noqa: E402

TRACES = collections.Counter()      # repr(spec 인자) -> 커널 본문이 실행된(추적된) 횟수
SHAPE = (128, 512)
N_SEG = 4


def _load_anima():
    """nkidnn.models 패키지는 torch를 import하므로 anima.py를 파일 경로로 읽는다(WSL에 torch가 없다)."""
    path = os.path.join(SRC, "nkidnn", "models", "specs", "anima.py")
    s = importlib.util.spec_from_file_location("_probe_anima", path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


ANIMA = _load_anima()
A = ANIMA.ANIMA_BLOCK
# MOSS-Image(스펙 6.1 예시. 정본은 MOSS 배선 파일 몫)
MOSS_J = BlockSpec(dim=3072, residual="fp32", halves=(
    AttnHalf(kind="self", heads=24, kv_heads=24, head_dim=128, norm="rms", norm_eps=1e-6, qk_norm="rms",
             qk_norm_eps=1e-6, rope="split_half", qkv_bias=False, out_bias=False, key_mask=True,
             softmax_scale=None, fused=False),
    FfnHalf(norm="rms", norm_eps=1e-6, hidden=8192, kind="glu", act="situ", act_params=(4.0, 25.0), bias=False),
))
MOSS_T = BlockSpec(dim=3072, residual="fp32", halves=(
    AttnHalf(kind="self", heads=24, kv_heads=24, head_dim=128, norm="rms", norm_eps=1e-6, qk_norm="rms",
             qk_norm_eps=1e-6, rope="split_half", qkv_bias=True, out_bias=True, key_mask=True,
             softmax_scale=None, fused=False),
    FfnHalf(norm="rms", norm_eps=1e-6, hidden=8192, kind="glu", act="situ", act_params=(4.0, 25.0), bias=True),
))
# 깊은 필드 하나만 다른 A: 셋째 절반(FFN)의 LayerNorm eps
A_DEEP = dataclasses.replace(A, halves=A.halves[:2] + (dataclasses.replace(A.halves[2], norm_eps=1e-5),))


def probe_plan(spec):
    """명세 -> (연산, 열 구간별 상수 넷). 명세의 모든 필드가 repr로 들어간다. 튜플 꼴도 같은 값을 낸다."""
    s = from_tuple(spec) if type(spec) is tuple else spec
    d = hashlib.sha256(repr(s).encode()).digest()
    mul = s.dim % 3 == 0                         # 코드 경로가 명세에 따라 갈린다(MOSS 3072 곱, Anima 2048 더함)
    vals = []
    for i in range(N_SEG):
        mag = 1.0 + int.from_bytes(d[2 * i:2 * i + 2], "little") / 4096.0     # fp32로 정확한 값
        h = s.halves[i] if i < len(s.halves) else None
        vals.append(-mag if isinstance(h, FfnHalf) else mag)
    return mul, vals


@nki.jit
def spec_probe_kernel(x, spec):
    """x [128, 512] fp32 -> 열 구간 i에 명세에서 나온 상수 i를 더하거나 곱한 값."""
    TRACES[repr(spec)] += 1                     # 추적할 때만 실행된다
    mul, vals = probe_plan(spec)
    P, F = x.shape
    W = F // N_SEG
    t = nl.ndarray((P, F), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=x)
    o = nl.ndarray((P, F), dtype=nl.float32, buffer=nl.sbuf)
    for i, v in enumerate(vals):
        nisa.tensor_scalar(dst=o[0:P, i * W:(i + 1) * W], data=t[0:P, i * W:(i + 1) * W],
                           op0=(nl.multiply if mul else nl.add), operand0=v)
    out = nl.ndarray((P, F), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=o)
    return out


_CLOSURE_SPEC = [None]              # --wrong closure: 명세를 인자가 아니라 전역에서 읽는 틀린 꼴


@nki.jit
def spec_probe_kernel_closure(x, tag):
    """틀린 변형(검증의 검증): 명세를 정적 인자가 아니라 전역에서 읽는다. 캐시 키에는 tag만 들어간다."""
    return spec_probe_kernel.func(x, _CLOSURE_SPEC[0])


def expected(x, spec):
    mul, vals = probe_plan(spec)
    y = np.empty_like(x)
    W = x.shape[1] // N_SEG
    for i, v in enumerate(vals):
        seg = x[:, i * W:(i + 1) * W]
        y[:, i * W:(i + 1) * W] = seg * np.float32(v) if mul else seg + np.float32(v)
    return y


# ---------------------------------------------------------------- 명세 묶음

def spec_set(name, phase):
    if name == "basic":
        items = [("A", A), ("A_again", A), ("A_equal_copy", from_tuple(A.as_tuple())), ("A_deep", A_DEEP),
                 ("MOSS_J", MOSS_J), ("MOSS_T", MOSS_T), ("A_back", A), ("A_deep_back", A_DEEP)]
        if phase == 2:
            items.append(("A_fp32_unseen", ANIMA.anima_block("fp32")))
        return items
    if name == "fields":
        one = []
        for bname, b in (("A", A), ("MOSS_J", MOSS_J), ("MOSS_T", MOSS_T)):
            one.append((bname, b))
            for path, v, _ in one_field_variants(b):
                if v is not None:
                    one.append((f"{bname}/{path}", v))
        # 같은 값의 변형(예: heads와 kv_heads 짝)은 한 번만
        seen, uniq = set(), []
        for lab, s in one:
            if repr(s) not in seen:
                seen.add(repr(s))
                uniq.append((lab, s))
        return uniq + [(lab + "#2", s) for lab, s in uniq]
    raise ValueError(name)


def all_key_specs():
    """keys 경로: 기준 + 모든 한 필드 변형 + 튜플 꼴 + 값이 같은 새 객체(다르게 만든 것 포함)."""
    out = []
    for bname, b in (("A", A), ("A_fp32", ANIMA.anima_block("fp32")), ("MOSS_J", MOSS_J), ("MOSS_T", MOSS_T)):
        out.append((bname, b))
        out.append((bname + "/copy", from_tuple(b.as_tuple())))
        for path, v, _ in one_field_variants(b):
            if v is not None:
                out.append((f"{bname}/{path}", v))
    # 값이 같은데 다르게 만든 명세: 정수 1과 float 1.0, -0.0과 0.0. 키가 같아야 한다
    h0 = A.halves[0]
    for lab, kw in (("scale_int", dict(softmax_scale=1)), ("scale_float", dict(softmax_scale=1.0))):
        out.append((f"A/{lab}", dataclasses.replace(A, halves=(dataclasses.replace(h0, **kw),) + A.halves[1:])))
    f1 = MOSS_J.halves[1]
    for lab, ap in (("negzero", (4, -0.0)), ("zero", (4.0, 0.0))):
        out.append((f"MOSS_J/{lab}", dataclasses.replace(MOSS_J, halves=(MOSS_J.halves[0],
                                                                          dataclasses.replace(f1, act_params=ap)))))
    out += [(lab + "/tuple", s.as_tuple()) for lab, s in list(out)]
    return out


def _same_value(a, b):
    """의미상 같은 값인지: 같은 꼴(dataclass/튜플)이고 == 가 참. dataclass의 ==는 모든 필드를 비교한다."""
    return type(a) is type(b) and a == b


# ---------------------------------------------------------------- keys 경로

def run_keys():
    from nki.framework.compiled import CompileKernel, StandaloneKernel

    res = {"path": "keys"}
    kernels = {"standalone": spec_probe_kernel._to_subclass(StandaloneKernel)}
    try:
        from nki.framework.torch_native import TorchNativeKernel
        kernels["torch_native"] = spec_probe_kernel._to_subclass(TorchNativeKernel)
    except Exception as e:  # noqa: BLE001
        res["torch_native_error"] = f"{type(e).__name__}: {e}"
    x = np.zeros(SHAPE, np.float32)
    items = all_key_specs()
    ok = True
    # 값의 종류 수: 의미상 같은 값(_same_value)끼리 묶는다(repr에 기대지 않는다)
    reps = []
    for _, s in items:
        if not any(_same_value(s, r) for r in reps):
            reps.append(s)
    nval = len(reps)

    def pairs_ok(keys):
        """모든 쌍에서: 같은 값 <=> 같은 키. 어긋난 쌍(라벨)을 몇 개 돌려준다."""
        collide, split = [], []
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                same_v = _same_value(items[i][1], items[j][1])
                same_k = keys[i] == keys[j]
                if same_k and not same_v:
                    collide.append((items[i][0], items[j][0]))
                elif same_v and not same_k:
                    split.append((items[i][0], items[j][0]))
        return collide, split

    for kname, k in kernels.items():
        opts = k._compile_opts()
        hashable_ok = True
        mem, disk = [], []
        for lab, s in items:
            h, is_h = CompileKernel._hashable_arg(s, "spec")
            hashable_ok &= bool(is_h)
            inputs = {"x": x, "spec": s}
            mem.append(k._generate_cache_key(inputs, opts))
            disk.append(k._generate_trace_cache_key(inputs, opts))
        mc, ms = pairs_ok(mem)
        dc, ds = pairs_ok(disk)
        r = {"specs": len(items), "distinct_values": nval, "distinct_mem_keys": len(set(mem)),
             "distinct_trace_keys": len(set(disk)), "hashable_all": hashable_ok,
             "mem_key_collisions": len(mc), "mem_key_splits": len(ms),
             "trace_key_collisions": len(dc), "trace_key_splits": len(ds),
             "examples": (mc + ms + dc + ds)[:5]}
        ok &= hashable_ok and not (mc or ms or dc or ds)
        res[kname] = r
    # TorchNeuron eager의 상수 인자 키(nki_hop.py NKIHOPCaller.__call__와 같은 식)
    ek = [str(tuple((k, v) for k, v in sorted({"spec": s}.items()))) for _, s in items]
    ec, es = pairs_ok(ek)
    res["eager_key"] = {"distinct_keys": len(set(ek)), "collisions": len(ec), "splits": len(es),
                        "examples": (ec + es)[:5]}
    ok &= not (ec or es)
    # 활성 함수 이름이 커널의 표와 맞는지(situ는 gate형 새 커널 몫)
    try:
        from nkidnn.kernels.ffn import ACTIVATIONS
        from nkidnn.spec.blockspec import ACTS, GLU_ONLY_ACTS
        res["acts_match_ffn"] = sorted(set(ACTS) - set(GLU_ONLY_ACTS)) == sorted(ACTIVATIONS)
        ok &= res["acts_match_ffn"]
    except Exception as e:  # noqa: BLE001
        res["acts_match_ffn"] = f"{type(e).__name__}: {e}"
        ok = False
    res["pass"] = bool(ok)
    return res


# ---------------------------------------------------------------- 칩 경로

class Runner:
    def __init__(self, path, form, wrong="none"):
        self.path, self.form, self.wrong = path, form, wrong
        assert wrong == "none" or path in ("execute", "eager"), "--wrong closure is for execute/eager"
        self.cf = None
        if path != "execute":
            import torch
            import torch_neuronx  # noqa: F401  (neuron 장치와 백엔드 등록)
            self.torch = torch
        if path == "compile_arg":
            def _call(x, s):
                return spec_probe_kernel(x, s)
            self.cf = self.torch.compile(_call, backend="neuron", fullgraph=True, dynamic=False)
        self.const_fns = {}

    def arg(self, spec):
        return spec.as_tuple() if self.form == "tuple" else spec

    def __call__(self, x, spec):
        s = self.arg(spec)
        if self.wrong == "closure":
            _CLOSURE_SPEC[0] = s
        if self.path == "execute":
            if self.wrong == "closure":
                return np.asarray(nki.execute(spec_probe_kernel_closure, x, "fixed"))
            return np.asarray(nki.execute(spec_probe_kernel, x, s))
        torch = self.torch
        xn = torch.from_numpy(x).to("neuron")
        if self.path == "eager":
            y = spec_probe_kernel_closure(xn, "fixed") if self.wrong == "closure" else spec_probe_kernel(xn, s)
        elif self.path == "compile_arg":
            y = self.cf(xn, s)
        elif self.path == "compile_const":
            k = repr(s)
            if k not in self.const_fns:
                def _f(x, _s=s):
                    return spec_probe_kernel(x, _s)
                self.const_fns[k] = torch.compile(_f, backend="neuron", fullgraph=True, dynamic=False)
            y = self.const_fns[k](xn)
        else:
            raise ValueError(self.path)
        torch.neuron.synchronize()
        return y.cpu().numpy()


def run_chip(args):
    rng = np.random.default_rng(0)
    x = rng.standard_normal(SHAPE).astype(np.float32)
    items = spec_set(args.set, args.phase)
    known = {}
    for _, s in items + spec_set("basic", 2):
        known.setdefault(repr(s), s)
    exp = {k: expected(x, s) for k, s in known.items()}
    runner = Runner(args.path, args.form, args.wrong)
    seen = set()
    recs = []
    ok = True
    for lab, s in items:
        before = sum(TRACES.values())
        buf = io.StringIO()
        t0 = time.perf_counter()
        err = None
        try:
            with contextlib.redirect_stdout(buf):
                y = runner(x, s)
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {str(e)[:3000]}"
            y = None
        wall = time.perf_counter() - t0
        traces = sum(TRACES.values()) - before
        tc_log = [ln.strip() for ln in buf.getvalue().splitlines() if "trace-cache" in ln]
        rec = {"label": lab, "spec_key": s.key()[:16], "wall_s": round(wall, 3), "traces": traces,
               "trace_cache_log": tc_log}
        if err is not None:
            rec["error"] = err
            ok = False
            recs.append(rec)
            print(json.dumps(rec), flush=True)
            if not recs[:-1] or all("error" in r for r in recs):
                break
            continue
        diffs = {k: float(np.max(np.abs(y - e))) for k, e in exp.items()}
        best = min(diffs, key=diffs.get)
        own = diffs[repr(s)]
        rec["own_max_abs_diff"] = own
        rec["output_own"] = own <= 1e-4
        if not rec["output_own"]:
            rec["matched_other"] = known[best].key()[:16] if diffs[best] <= 1e-4 else None
        new_in_process = repr(s) not in seen
        rec["new_in_process"] = new_in_process
        seen.add(repr(s))
        ok &= rec["output_own"]
        recs.append(rec)
        print(json.dumps(rec), flush=True)
    # 판정: 출력이 모두 자기 명세의 것. 같은 프로세스에서 다시 부른 명세는 추적하지 않는다(execute는 캐시가 없다)
    re_calls = [r for r in recs if "error" not in r and not r["new_in_process"]]
    first_calls = [r for r in recs if "error" not in r and r["new_in_process"]]
    summary = {
        "path": args.path, "form": args.form, "set": args.set, "phase": args.phase, "wrong": args.wrong,
        "calls": len(recs), "errors": sum("error" in r for r in recs),
        "outputs_own": sum(r.get("output_own", False) for r in recs),
        "first_calls": len(first_calls), "first_call_traces": sum(r["traces"] for r in first_calls),
        "repeat_calls": len(re_calls), "repeat_call_traces": sum(r["traces"] for r in re_calls),
        "first_call_wall_s_median": float(np.median([r["wall_s"] for r in first_calls])) if first_calls else None,
        "repeat_call_wall_s_median": float(np.median([r["wall_s"] for r in re_calls])) if re_calls else None,
        "trace_cache_hits": sum(sum("HIT" in ln for ln in r.get("trace_cache_log", [])) for r in recs),
    }
    if args.path != "execute":
        ok &= summary["repeat_call_traces"] == 0
    summary["pass"] = bool(ok)
    return {"summary": summary, "records": recs, "env": env_info()}


def env_info():
    info = {k: os.environ.get(k) for k in ("NEURON_LOGICAL_NC_CONFIG", "NEURON_RT_VISIBLE_CORES",
                                           "NKI_ENABLE_TRACE_CACHE", "NKI_TRACE_CACHE_URL",
                                           "NEURON_PLATFORM_TARGET_OVERRIDE", "NKIDNN_SRC")}
    info["nki"] = getattr(nki, "__version__", None)
    try:
        from nki.compiler._trace_cache import get_trace_cache_dir
        info["trace_cache_dir"] = get_trace_cache_dir()
    except Exception:  # noqa: BLE001
        pass
    for mod in ("torch", "torch_neuronx"):
        if mod in sys.modules:
            info[mod] = getattr(sys.modules[mod], "__version__", None)
    info["python"] = sys.version.split()[0]
    return info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--path", required=True, choices=["keys", "execute", "eager", "compile_arg", "compile_const"])
    p.add_argument("--set", default="basic", choices=["basic", "fields"])
    p.add_argument("--form", default="dataclass", choices=["dataclass", "tuple"])
    p.add_argument("--phase", type=int, default=1, choices=[1, 2])
    p.add_argument("--wrong", default="none", choices=["none", "closure"],
                   help="closure: 명세를 전역에서 읽는 틀린 커널(검증의 검증. eager에서 FAIL이어야 한다)")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    if args.path == "keys":
        res = run_keys()
        res["env"] = env_info()
        summary = res
    else:
        res = run_chip(args)
        summary = res["summary"]
    print(json.dumps(summary, indent=1))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(os.path.expanduser(args.out))), exist_ok=True)
        with open(os.path.expanduser(args.out), "w") as f:
            json.dump(res, f, indent=1)
    return 0 if summary.get("pass") else 1


if __name__ == "__main__":
    sys.exit(main())
