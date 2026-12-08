"""attention2_fm 두 판이 같은 명령열을 내는지 칩 없이 본다(호스트 CPU의 neuronx-cc로 NEFF까지만 만들고 비교).

    NKIDNN_SRC=<새 판 소스> bash ~/nkidnn/remote/run.sh ~/nkidnn/k2-attn/remote/a2_ir_same.py \
        --old <예전 attention2.py 파일> --art <폴더> [--cfg self,cross,gen,moss,check,mask_fast,mask_gen,bias]

예전 판은 파일에서 따로 불러오고(모듈 이름 a2old), 새 판은 NKIDNN_SRC의 nkidnn.kernels.attention2다. 구성마다 두 판을
같은 입력으로 컴파일해 <art>/<구성>_{old,new}/kernel.neff를 남기고, a2_neff_same.contents로 NEFF 안의 파일(소스 위치만
담는 디버그 파일과 info.json 빼고)을 비교한다. 결과: 구성마다 JSON 한 줄, 모두 같으면 종료 코드 0. 칩 잠금이 필요 없다.
구성 bias는 새 판에만 있는 인자(score_bias)를 쓰므로 --old도 그 인자를 아는 판이어야 한다.
"""

import argparse
import importlib.util
import json
import math
import os
import sys
import time

import ml_dtypes
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/src"))))
from a2_neff_same import contents  # noqa: E402


def compile_only(kernel, **kwargs):
    """nki.execute와 같은 단계로 NEFF(NKI_ARTIFACTS_DIR/kernel.neff)까지만 만든다(실행기를 비운다. 칩이 필요 없다)."""
    from nki._standalone.execute import (_compile_and_run, _resolve_framework_and_get_kernel_frontend,
                                         _set_active_top_level_kernel)
    from nki.compiler.driver import run_from_bir
    from nki.framework.compiled import compile_kernel_to_nir
    kernel, frontend = _resolve_framework_and_get_kernel_frontend(kernel, sys._getframe(1), **kwargs)
    inputs = kernel._bind_args((), kwargs)
    compile_opts = kernel._compile_opts()

    def compile_and_run(co):
        nir = compile_kernel_to_nir(kernel, inputs=inputs, compile_opts=co, frontend=frontend, enable_cache=False)
        return run_from_bir(nir, co, inputs, executor=lambda compiled, i, o: None)

    with _set_active_top_level_kernel(kernel):
        return _compile_and_run(compile_opts, compile_and_run)

# 이름: (head 수, 샘플 수, Tq, Tk, 빠른 경로, 마스크 꼬리, 그 밖의 인자)
CFGS = {
    "self": (16, 1, 4096, 4096, True, None, {}),
    "cross": (16, 1, 4096, 512, True, None, {}),
    "gen": (16, 1, 4096, 4096, False, None, {}),
    "moss": (24, 1, 4224, 4224, True, None, {}),
    "check": (16, 1, 1000, 1000, True, None, {"check": True}),
    "mask_fast": (24, 1, 4224, 4224, True, 128, {}),
    "mask_gen": (24, 1, 4224, 4224, False, 128, {}),
    "mask_b2": (48, 2, 4224, 4224, True, 128, {}),
    # K2-T8 꼴(head 24, MOSS 1024²의 길이와 key 타일 수가 16의 배수가 아닌 것들)
    "h24_4096": (24, 1, 4096, 4096, True, None, {}),
    "h24_4224": (24, 1, 4224, 4224, True, None, {}),
    "h24_4224m": (24, 1, 4224, 4224, True, 128, {}),
    "h24_4224g": (24, 1, 4224, 4224, False, None, {}),
    "h24_4352": (24, 1, 4352, 4352, True, None, {}),
    "h24_4608": (24, 1, 4608, 4608, True, None, {}),
    "h24_5120": (24, 1, 5120, 5120, True, None, {}),
    "h24_6144": (24, 1, 6144, 6144, True, None, {}),
    "h24_8192": (24, 1, 8192, 8192, True, None, {}),
    "bias": (16, 1, 4096, 4096, True, None, {"score_bias": True}),
    "bias_mask": (24, 1, 4224, 4224, True, 128, {"score_bias": True}),
}


def inputs(G, B, Tq, Tk, tail, seed=0):
    rng = np.random.default_rng(seed)
    dh = 128
    bf = ml_dtypes.bfloat16
    q_T = (0.1 * rng.standard_normal((G * dh, Tq))).astype(np.float32).astype(bf)
    k_T = (0.1 * rng.standard_normal((G * dh, Tk))).astype(np.float32).astype(bf)
    v = rng.standard_normal((Tk, G * dh)).astype(np.float32).astype(bf)
    kw = {}
    if tail is not None:
        m = np.ones((B, Tk), dtype=np.float32)
        m[:, Tk - tail // 2:] = 0.0
        kw.update(key_mask=m, mask_tail=tail)
    return dict(q_T=q_T, k_T=k_T, v=v), kw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--old", required=True)
    p.add_argument("--art", required=True)
    p.add_argument("--cfg", default="self,cross,gen,moss,check,mask_fast,mask_gen")
    args = p.parse_args()
    spec = importlib.util.spec_from_file_location("a2old", os.path.expanduser(args.old))
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    from nkidnn.kernels import attention2 as new
    art = os.path.abspath(os.path.expanduser(args.art))
    ok_all = True
    for name in args.cfg.split(","):
        G, B, Tq, Tk, fast, tail, extra = CFGS[name]
        data, kw = inputs(G, B, Tq, Tk, tail)
        kw.update(heads=G, score_max=(5 * 8 * math.log(2.0)) if fast else None)
        extra = dict(extra)
        if extra.pop("score_bias", False):
            kw["score_bias"] = new.a2_score_bias(kw["score_max"])
        kw.update(extra)
        info = dict(cfg=name, G=G, B=B, Tq=Tq, Tk=Tk, fast=fast, mask_tail=tail)
        dirs = {}
        for tag, mod in (("old", old), ("new", new)):
            d = os.path.join(art, f"{name}_{tag}")
            os.makedirs(d, exist_ok=True)
            os.environ["NKI_ARTIFACTS_DIR"] = d
            t0 = time.time()
            compile_only(mod.attention2_fm, **data, **kw)
            info[f"compile_s_{tag}"] = round(time.time() - t0, 1)
            dirs[tag] = d
        ca, cb = contents(dirs["old"]), contents(dirs["new"])
        diff = sorted(k for k in set(ca) | set(cb) if ca.get(k) != cb.get(k))
        info.update(files=len(ca), bins=len([k for k in ca if k.endswith(".bin")]), same=not diff, diff=diff[:20])
        ok_all &= not diff
        print(json.dumps(info), flush=True)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
