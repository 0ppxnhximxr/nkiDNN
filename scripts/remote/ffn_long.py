"""K3-T4: ffn_glu_fm이 긴 길이에서 무너지는 원인 탐침과 고친 판의 대조. 인스턴스에서 run.sh로 실행한다.

    # 컴파일만(코어 안 씀). 구성마다 <root>/<이름>/kernel.neff, log-neuron-cc.txt, meta.json(gflop, alloc_semaphores 줄)
    bash ~/nkidnn/remote/run.sh ffn_long.py build --root <root> -j 3 "<이름>|D=3072,H=8192,T=11264,seg=6,fresh=hn" ...
    # 칩에서 한 번 돌려 출력 sha256을 남긴다(같은 seed의 입력. 고치기 전후 바이트 대조용). corerun 안에서.
    bash ~/nkidnn/remote/run.sh ffn_long.py outs --root <root> <이름>...
    # 출력 sha 비교
    python3 ffn_long.py cmp <root_a>/<이름> <root_b>/<이름>

구성 키: D, H, T, B(1), act(situ|swiglu, situ는 (4, 25)), res(fp32|bf16), mod(1|0: shift·gate 유무), norm(rms|layer),
bias(0|1), tb(tok_block), seg(seg_blocks), fresh(seg_fresh, +로 잇는다. 1라운드 실험 트리 전용:
ffn_long_mut/r1_fresh_experiment.patch), kw.<인자>=<파이썬 값>.
커널 소스는 NKIDNN_SRC의 트리다(고치기 전 판은 그 판의 트리를 가리킨다). 이 트리에 없는 인자(seg 등)를 주면 서명
대조에서 멈춘다.
"""

import argparse
import ast
import dataclasses
import hashlib
import json
import os
import re
import subprocess
import sys
import time

SRC = os.path.expanduser(os.environ.get("NKIDNN_SRC")
                         or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, SRC)

import ml_dtypes  # noqa: E402
import numpy as np  # noqa: E402

BF16 = ml_dtypes.bfloat16
SEM_RE = re.compile(r"Inputs to alloc_semaphores: modules=\d+ functions=\d+ allocs=(\d+) blocks=\d+ "
                    r"instructions=(\d+) Max writers: (\d+) Max Readers: (\d+)")


def parse_spec(s):
    name, rest = s.split("|", 1)
    c = {"D": 3072, "H": 8192, "T": 4096, "B": 1, "act": "situ", "res": "fp32", "mod": 1, "norm": "rms", "bias": 0}
    kw = {}
    for item in [t for t in rest.split(",") if t]:
        k, v = item.split("=", 1)
        if k.startswith("kw."):
            kw[k[3:]] = ast.literal_eval(v)
        elif k == "tb":
            kw["tok_block"] = int(v)
        elif k == "seg":
            kw["seg_blocks"] = int(v)
        elif k == "fresh":
            kw["seg_fresh"] = tuple(t for t in v.split("+") if t)
        elif k in ("act", "res", "norm"):
            c[k] = v
        else:
            c[k] = int(v)
    return name, c, kw


def make_args(c, kw, rng=None):
    """커널 인자(NumPy). rng가 없으면 0(컴파일용)."""
    D, H, T, B = c["D"], c["H"], c["T"], c["B"]
    P = 128

    def rnd(shape, std, dt):
        if rng is None:
            return np.zeros(shape, dtype=dt)
        return (rng.standard_normal(shape, dtype=np.float32) * std).astype(dt)

    xdt = np.float32 if c["res"] == "fp32" else BF16
    from nkidnn.kernels.ffn_glu import glu_tile_weight
    from nkidnn.kernels.ffn import ffn_tile_weight
    if rng is None:
        w_ug = np.zeros((2 * (H // P), P, D // P, P), dtype=BF16)
        w_d = np.zeros((D // P, P, H // P, P), dtype=BF16)
    else:
        w_ug = glu_tile_weight(rnd((H, D), 6.0 / np.sqrt(D), BF16), rnd((H, D), 6.0 / np.sqrt(D), BF16))
        w_d = ffn_tile_weight(rnd((D, H), 1.0 / np.sqrt(H), BF16))
    args = {"x_T": rnd((D, T), 1.0, xdt),
            "scale1p": (1.0 + rnd((B, D), 0.1, np.float32)).astype(np.float32),
            "shift": rnd((B, D), 0.1, np.float32) if c["mod"] else None,
            "gate": rnd((B, D), 0.5, np.float32) if c["mod"] else None,
            "w_ug_t": w_ug, "w_d_t": w_d}
    k = dict(kw)
    if c["bias"]:
        k["b_u"] = rnd((H,), 0.1, np.float32)
        k["b_g"] = rnd((H,), 0.1, np.float32)
        k["b_d"] = rnd((D,), 0.1, np.float32)
    k["act"] = c["act"]
    k["act_params"] = (4.0, 25.0) if c["act"] == "situ" else ()
    k["norm"] = c["norm"]
    return args, k


def gflop(c):
    return 2 * c["T"] * (c["D"] * 2 * c["H"] + c["H"] * c["D"]) / 1e9


def build_one(root, spec):
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    name, c, kw = parse_spec(spec)
    from nki._standalone.execute import _resolve_framework_and_get_kernel_frontend
    from nki.compiler.driver import _compile_bir_to_neff, _tensor_inputs
    from nki.framework.compiled import compile_kernel_to_nir
    from nkidnn.kernels.ffn_glu import ffn_glu_fm
    import inspect
    art = os.path.join(root, name)
    os.makedirs(art, exist_ok=True)
    for f in os.listdir(art):
        if f.endswith(".neff") or f.startswith("log-neuron-cc") or f == "profile.ntff":
            os.remove(os.path.join(art, f))
    args, k = make_args(c, kw)
    inspect.signature(ffn_glu_fm.func).bind(*args.values(), **k)
    t0 = time.time()
    meta = {"spec": spec, "config": c, "kw": {a: repr(b) for a, b in kw.items()}, "src": SRC,
            "gflop": round(gflop(c), 3), "kind": "ffn_glu"}
    try:
        kern, fe = _resolve_framework_and_get_kernel_frontend(ffn_glu_fm, sys._getframe(0), *args.values(), **k)
        inputs = kern._bind_args(tuple(args.values()), dict(k))
        opts = dataclasses.replace(kern._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"))
        nir = compile_kernel_to_nir(kern, inputs=inputs, compile_opts=opts, frontend=fe, enable_cache=False)
        _compile_bir_to_neff(nir, opts, _tensor_inputs(inputs))
        meta["status"] = "ok"
    except Exception as e:  # noqa: BLE001
        meta["status"] = "error"
        meta["error"] = f"{type(e).__name__}: {str(e)[-1500:]}"
    meta["compile_s"] = round(time.time() - t0, 1)
    log = os.path.join(art, "log-neuron-cc.txt")
    if os.path.exists(log):
        with open(log, errors="replace") as f:
            m = SEM_RE.search(f.read())
        if m:
            meta["sem"] = {"allocs": int(m.group(1)), "instructions": int(m.group(2)),
                           "max_writers": int(m.group(3)), "max_readers": int(m.group(4))}
    with open(os.path.join(art, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("BUILD " + json.dumps({"name": name, "status": meta["status"], "compile_s": meta["compile_s"],
                                 "sem": meta.get("sem"), "error": meta.get("error", "")[-300:]}), flush=True)


def cmd_build(a):
    root = os.path.expanduser(a.root)
    if a.one:
        build_one(root, a.specs[0])
        return 0
    from concurrent.futures import ThreadPoolExecutor

    def child(s):
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "build", "--root", root, "--one", s],
                           capture_output=True, text=True)
        lines = [ln for ln in p.stdout.splitlines() if ln.startswith("BUILD ")]
        return lines[-1] if lines else f"BUILD-CRASH {s} rc={p.returncode} {(p.stderr or p.stdout)[-800:]}"

    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for ln in ex.map(child, a.specs):
            print(ln, flush=True)
    return 0


def cmd_outs(a):
    """NEFF를 같은 seed의 입력으로 한 번 돌리고 출력의 sha256(과 갱신항 통계)을 <dir>/outs.json에 남긴다."""
    from nrtpy import NrtpyModel, NrtpyTensor
    root = os.path.expanduser(a.root)
    for name in a.names:
        d = os.path.join(root, name)
        meta = json.load(open(os.path.join(d, "meta.json")))
        _, c, kw = parse_spec(meta["spec"])
        args, k = make_args(c, kw, np.random.default_rng(a.seed))
        arrs = dict(args)
        for key in ("b_u", "b_g", "b_d"):
            if key in k:
                arrs[key] = k[key]
        model = NrtpyModel.load_from_neff(os.path.join(d, "kernel.neff"))
        ins = {}
        for nm in model.input_tensors_info:
            ins[nm] = NrtpyTensor.from_numpy(np.ascontiguousarray(arrs[nm]), name=nm)
        res = model(inputs=ins)
        outs = {}
        for nm, v in res.items():
            o = np.ascontiguousarray(v.numpy())
            if o.dtype.kind == "V":         # nrtpy가 모르는 dtype은 바이트로 준다: 원소 크기로 다시 본다
                o = o.view(np.float32 if o.dtype.itemsize == 4 else BF16)
            outs[nm] = o
        rec = {"name": name, "seed": a.seed, "outs": {}}
        x = args["x_T"].astype(np.float32)
        for nm, o in outs.items():
            upd = o.astype(np.float32) - x
            rec["outs"][nm] = {"sha256": hashlib.sha256(o.tobytes()).hexdigest(), "dtype": str(o.dtype),
                               "shape": list(o.shape), "finite": bool(np.isfinite(o).all()),
                               "upd_rms": float(np.sqrt(np.mean(upd.astype(np.float64) ** 2)))}
        if a.save:
            np.save(os.path.join(d, f"out_seed{a.seed}.npy"), list(outs.values())[0])
        with open(os.path.join(d, f"outs_seed{a.seed}.json"), "w") as f:
            json.dump(rec, f, indent=1)
        print("OUTS " + json.dumps({"name": name, **{k2: v["sha256"][:16] for k2, v in rec["outs"].items()},
                                    "finite": all(v["finite"] for v in rec["outs"].values())}), flush=True)
    return 0


def cmd_cmp(a):
    """outs json 두 개(또는 폴더 두 개)의 출력 sha가 같은지."""
    def load(p):
        p = os.path.expanduser(p)
        if os.path.isdir(p):
            p = os.path.join(p, f"outs_seed{a.seed}.json")
        return json.load(open(p))
    x, y = load(a.a), load(a.b)
    same = all(x["outs"][k]["sha256"] == y["outs"][k]["sha256"] for k in x["outs"]) and x["outs"].keys() == y["outs"].keys()
    print(f"{'SAME' if same else 'DIFF'} {a.a} {a.b}")
    return 0 if same else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--root", required=True)
    b.add_argument("-j", "--jobs", type=int, default=2)
    b.add_argument("--one", action="store_true")
    b.add_argument("specs", nargs="+")
    o = sub.add_parser("outs")
    o.add_argument("--root", required=True)
    o.add_argument("--seed", type=int, default=7)
    o.add_argument("--save", action="store_true")
    o.add_argument("names", nargs="+")
    c = sub.add_parser("cmp")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    return {"build": cmd_build, "outs": cmd_outs, "cmp": cmd_cmp}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
