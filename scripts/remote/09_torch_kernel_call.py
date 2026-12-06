"""NKI 커널을 PyTorch(neuron 장치)에서 부르는 경로를 확인한다. 인스턴스에서 실행한다.

    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/09_torch_kernel_call.py

세 가지를 본다.
1. eager: neuron 텐서로 커널을 직접 호출한다.
2. compile: torch.compile(backend="neuron") 그래프 안에서 커널을 호출한다.
3. 커널 두 개를 PyTorch 연산(GELU)으로 이어 붙였을 때 호출 시간이 얼마나 느는지.
   커널 경계마다 중간값이 HBM을 거치므로, 융합 커널이 필요한지 가늠하는 숫자다.
여기서 재는 시간은 호스트 시간이다.
"""

import json
import os
import sys
import time

import torch
import torch.nn.functional as F
import torch_neuronx  # noqa: F401

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))
from nkidnn.kernels.gemm import gemm_fm  # noqa: E402

# v0 커널은 입력 블록 전체를 SBUF에 올리므로 특징 수가 크면 SBUF 한도를 넘는다.
# 통합 경로만 보는 시험이라 지원되는 크기를 기본값으로 둔다.
D = 2048
HID = int(os.environ.get("NKIDNN_TEST_HIDDEN", "2048"))
T = 4096


def timed(fn, iters=10):
    out = fn()
    torch.neuron.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.time()
        out = fn()
        torch.neuron.synchronize()
        times.append(round((time.time() - t0) * 1000, 2))
    return out, sorted(times)


def rel_l2(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    return ((a - b).norm() / b.norm()).item()


def main():
    g = torch.Generator().manual_seed(0)
    x_T = torch.randn(D, T, generator=g)
    w1_T = torch.randn(D, HID, generator=g) / D ** 0.5      # [d_in, d_out]
    w2_T = torch.randn(HID, D, generator=g) / HID ** 0.5

    bf = torch.bfloat16
    ref1 = w1_T.to(bf).float().T @ x_T.to(bf).float()        # [HID, T]
    ref_mlp = w2_T.to(bf).float().T @ F.gelu(ref1.to(bf).float())

    xn, w1n, w2n = (t.to("neuron", bf).contiguous() for t in (x_T, w1_T, w2_T))
    result = {"shape": {"d": D, "hidden": HID, "tokens": T}}

    with torch.inference_mode():
        t0 = time.time()
        out1, times = timed(lambda: gemm_fm(xn, w1n))
        result["eager_gemm"] = {"total_s": round(time.time() - t0, 1), "call_ms": times,
                                "rel_l2": rel_l2(out1, ref1)}

        def mlp(x, w1, w2):
            return gemm_fm(F.gelu(gemm_fm(x, w1)), w2)

        t0 = time.time()
        out2, times = timed(lambda: mlp(xn, w1n, w2n))
        result["eager_mlp_two_kernels"] = {"total_s": round(time.time() - t0, 1), "call_ms": times,
                                           "rel_l2": rel_l2(out2, ref_mlp)}

        compiled = torch.compile(mlp, backend="neuron", fullgraph=True, dynamic=False)
        t0 = time.time()
        try:
            out3, times = timed(lambda: compiled(xn, w1n, w2n))
            result["compiled_mlp_two_kernels"] = {"total_s": round(time.time() - t0, 1), "call_ms": times,
                                                  "rel_l2": rel_l2(out3, ref_mlp)}
        except Exception as exc:
            result["compiled_mlp_two_kernels"] = {"error": f"{type(exc).__name__}: {str(exc)[:1500]}"}

    # 두 행렬곱의 연산량과 논리 코어 하나(157.2 TFLOPS)의 이상 시간.
    gflop = 2 * 2 * D * HID * T / 1e9
    result["mlp_gflop"] = round(gflop, 1)
    result["mlp_ideal_ms"] = round(gflop / 157.2, 3)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
