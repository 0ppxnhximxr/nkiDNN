"""gemm_fm 커널을 시뮬레이터와 Trn2에서 돌려 NumPy fp32 기준값과 대조한다. 인스턴스에서 실행한다.

    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/06_gemm_check.py --mode sim --d-in 256 --d-out 384 --tokens 1300
    NKI_ARTIFACTS_DIR=<dir> bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/06_gemm_check.py --mode device --iters 0

--opts '{"gm": 2, "w_layout": "tiles"}' 로 커널 튜닝 인자를 넘긴다(w_layout=tiles면 가중치를
arrange_weight로 미리 바꿔 넘긴다). --cc 로 nki.compiler.CompileConfig 변형을 고른다.
--skip-k 3 은 K 타일 하나를 빼먹은 틀린 변형을 돌린다. 이 변형이 실패해야 검사 자체가 동작하는 것이다.
device 모드의 call_ms는 호스트에서 본 호출 시간이다. 디바이스 실행 시간은 kbench.py로 잰다.
"""

import argparse
import json
import os
import sys
import time

import ml_dtypes
import numpy as np

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))

import nki  # noqa: E402

from nkidnn.kernels.gemm import arrange_weight, gemm_fm, gemm_fm_kernel  # noqa: E402


def make_kernel(cc):
    """--cc 이름에 맞는 CompileConfig로 감싼 커널을 돌려준다. none이면 기본(현재 흐름)."""
    if cc == "none":
        return gemm_fm
    from nki.compiler import Allocation, CompileConfig, OptLevel
    cfg = {
        "linear": CompileConfig(allocation=Allocation.LINEAR),
        "linear_o2": CompileConfig(allocation=Allocation.LINEAR, opt_level=OptLevel.O2),
        "sched": CompileConfig(allocation=Allocation.LINEAR, scheduling=True),
        "sched_o2": CompileConfig(allocation=Allocation.LINEAR, scheduling=True, opt_level=OptLevel.O2),
    }[cc]
    return nki.jit(compile_config=cfg)(gemm_fm_kernel)

BF16 = ml_dtypes.bfloat16


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["sim", "device"], required=True)
    p.add_argument("--d-in", type=int, default=2048)
    p.add_argument("--d-out", type=int, default=2048)
    p.add_argument("--tokens", type=int, default=4096)
    p.add_argument("--bias", action="store_true", help="bias 벡터 [d_out]을 더한다")
    p.add_argument("--opts", default="{}", help="커널 튜닝 인자(JSON)")
    p.add_argument("--skip-k", type=int, default=-1, help="검증용 틀린 변형: 이 K 타일을 빼먹는다")
    p.add_argument("--iters", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cc", default="none", choices=["none", "linear", "linear_o2", "sched", "sched_o2"],
                   help="nki.compiler.CompileConfig 변형")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    x_T = rng.standard_normal((args.d_in, args.tokens)).astype(np.float32).astype(BF16)
    # 선형층 가중치 크기에 맞춰 출력이 1 근처가 되게 한다.
    w_T = (rng.standard_normal((args.d_in, args.d_out)) / np.sqrt(args.d_in)).astype(np.float32).astype(BF16)
    ref = w_T.astype(np.float32).T @ x_T.astype(np.float32)
    kw = json.loads(args.opts)
    if args.skip_k >= 0:
        kw["skip_k"] = args.skip_k
    # w_layout=tiles면 가중치를 호스트에서 미리 타일 우선 배치로 바꿔 넘긴다(모델 적재 때 한 번 하는 일).
    w_in = arrange_weight(w_T) if kw.get("w_layout") == "tiles" else w_T
    call_args = [x_T, w_in]
    if args.bias:
        b = rng.standard_normal(args.d_out).astype(np.float32).astype(BF16)
        ref = ref + b.astype(np.float32)[:, None]
        call_args.append(b)

    info = {
        "mode": args.mode, "d_in": args.d_in, "d_out": args.d_out, "tokens": args.tokens,
        "bias": args.bias, "opts": kw, "cc": args.cc,
        "nki": getattr(nki, "__version__", "?"),
        "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG", "(unset)"),
        "target": os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE", "(unset)"),
        "gflop": round(2 * args.d_in * args.d_out * args.tokens / 1e9, 3),
    }

    if args.mode == "sim":
        t0 = time.time()
        out = np.asarray(nki.simulate(make_kernel(args.cc))(*call_args, **kw))
        info["sim_s"] = round(time.time() - t0, 2)
    else:
        t0 = time.time()
        kern = make_kernel(args.cc)
        out = np.asarray(nki.execute(kern, *call_args, **kw))
        info["first_call_s"] = round(time.time() - t0, 2)
        times = []
        for _ in range(args.iters):
            t0 = time.time()
            out = np.asarray(nki.execute(kern, *call_args, **kw))
            times.append(round((time.time() - t0) * 1000, 1))
        if times:
            info["call_ms"] = times

    diff = out.astype(np.float32) - ref
    info["rel_l2"] = float(np.linalg.norm(diff) / np.linalg.norm(ref))
    info["max_abs"] = float(np.abs(diff).max())
    info["out_shape"] = list(out.shape)
    info["out_dtype"] = str(out.dtype)
    info["finite"] = bool(np.isfinite(out.astype(np.float32)).all())
    # BF16 출력 반올림만 남아야 한다. 유효 숫자 8비트면 상대 오차는 0.2% 안쪽이다.
    info["pass"] = bool(info["finite"] and info["rel_l2"] < 3e-3 and list(out.shape) == list(ref.shape))
    print(json.dumps(info))
    sys.exit(0 if info["pass"] else 1)


if __name__ == "__main__":
    main()
