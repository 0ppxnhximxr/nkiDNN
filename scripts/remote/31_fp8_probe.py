"""Trn2에서 FP8 행렬곱(double_row)이 실제로 도는지, 얼마나 빠른지 칩에서 확인한다. 인스턴스에서 실행한다.

    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/31_fp8_probe.py --case mm --mode sim
    NEURON_RT_VISIBLE_CORES=3 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/31_fp8_probe.py --case mm --mode device
    ... --case cast --mode device --fmt e4m3
    NKI_ARTIFACTS_DIR=<dir> ... --case bench --mode device --bench-mode fp8 --reps 128

case
  mm     호스트에서 FP8로 양자화한 두 행렬을 double_row 행렬곱으로 곱해, 같은 FP8 값의 fp32 곱과 대조한다.
         양자화 오차는 기준값에도 똑같이 들어 있으므로 남는 차이는 fp32 누산 순서뿐이어야 한다.
  cast   BF16/FP32 값을 칩 안에서 FP8로 바꾸는 방법(엔진별)을 해 보고, 반올림 방식과 범위를 넘는 값의
         처리를 NumPy의 FP8 변환(가까운 짝수로 반올림)과 대조한다. Trn2에는 양자화 전용 명령이 없다.
  bench  수축 길이가 같은 누산 그룹을 FP8 double_row와 BF16으로 각각 반복한다. 시간은 kbench.py로 잰다.

double_row의 배치: 수축 축 256개를 (partition 128, 그다음 축 2)에 나눠 싣는다. 수축 색인 c는
partition c // 2, 둘째 축 c % 2에 온다. stationary는 [128, 2, M<=128], moving은 [128, 2, N<=512]다.
"""

import argparse
import json
import os
import sys
import time

import ml_dtypes
import numpy as np

import nki
import nki.isa as nisa
import nki.language as nl

P = 128
NT = 512
BF16 = ml_dtypes.bfloat16
NP_FP8 = {"e4m3": ml_dtypes.float8_e4m3, "e5m2": ml_dtypes.float8_e5m2}
FP8_MAX = {"e4m3": 240.0, "e5m2": 57344.0}


def _nl_fp8(fmt):
    return nl.float8_e4m3 if fmt == "e4m3" else nl.float8_e5m2


def _pad16(n):
    return (n + 15) // 16 * 16


@nki.jit
def fp8_mm(x8, w8):
    """out[M, T] = sum_k w8[k].reshape(256, M).T @ x8[k].reshape(256, T). 누산 그룹 하나."""
    KT, _, _, T = x8.shape
    M = w8.shape[3]
    out = nl.ndarray((M, T), dtype=nl.float32, buffer=nl.shared_hbm)
    # 칩 컴파일러의 규칙: double_row 입력에서 둘째 축(크기 2)의 보폭은 16바이트의 배수여야 한다
    # ("the second dim of the input AP must have Num=2, Size%16==0"). 시뮬레이터는 잡지 못한다.
    # 그래서 버퍼의 마지막 축을 16의 배수로 잡고 앞쪽 T, M개만 쓴다.
    x_sb = nl.ndarray((P, KT, 2, _pad16(T)), dtype=x8.dtype, buffer=nl.sbuf)
    w_sb = nl.ndarray((P, KT, 2, _pad16(M)), dtype=w8.dtype, buffer=nl.sbuf)
    for k in range(KT):
        nisa.dma_copy(dst=x_sb[0:P, k, 0:2, 0:T], src=x8[k, 0:P, 0:2, 0:T])
        nisa.dma_copy(dst=w_sb[0:P, k, 0:2, 0:M], src=w8[k, 0:P, 0:2, 0:M])
    ps = nl.ndarray((P, NT), dtype=nl.float32, buffer=nl.psum)
    for k in range(KT):
        nisa.nc_matmul(dst=ps[0:M, 0:T], stationary=w_sb[0:P, k, 0:2, 0:M], moving=x_sb[0:P, k, 0:2, 0:T],
                       perf_mode=nisa.matmul_perf_mode.double_row, accumulate=(k > 0))
    o_sb = nl.ndarray((P, NT), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=o_sb[0:M, 0:T], src=ps[0:M, 0:T])
    nisa.dma_copy(dst=out[0:M, 0:T], src=o_sb[0:M, 0:T])
    return out


CAST_OPS = ("act", "dve_scale", "dve_copy", "act_psum", "dve_psum", "pool_copy")


@nki.jit
def fp8_cast(x, eye, fmt="e4m3", scale=1.0, ops=CAST_OPS):
    """x [128, F<=512] bf16을 엔진별로 FP8로 바꾼다. out[i]가 ops[i]의 결과다.

    act        Scalar Engine activation(copy, scale)   SBUF bf16 -> SBUF fp8
    dve_scale  Vector Engine tensor_scalar(multiply)   SBUF bf16 -> SBUF fp8
    dve_copy   Vector Engine tensor_copy (scale 없음)   SBUF bf16 -> SBUF fp8
    act_psum   Scalar Engine activation(copy, scale)   PSUM fp32 -> SBUF fp8
    dve_psum   Vector Engine tensor_scalar(multiply)   PSUM fp32 -> SBUF fp8
    pool_copy  GpSimd Engine tensor_copy (scale 없음)   SBUF bf16 -> SBUF fp8
    """
    F = x.shape[1]
    dt = _nl_fp8(fmt)
    out = nl.ndarray((len(ops), P, F), dtype=dt, buffer=nl.shared_hbm)
    x_sb = nl.ndarray((P, F), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    ps = None
    if "act_psum" in ops or "dve_psum" in ops:
        # 단위행렬을 곱해 같은 값을 fp32 PSUM에 올린다.
        eye_sb = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=eye_sb, src=eye)
        ps = nl.ndarray((P, NT), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps[0:P, 0:F], stationary=eye_sb[0:P, 0:P], moving=x_sb[0:P, 0:F])
    for i in range(len(ops)):
        op = ops[i]
        r = nl.ndarray((P, F), dtype=dt, buffer=nl.sbuf)
        if op == "act":
            nisa.activation(dst=r, op=nl.copy, data=x_sb, scale=scale)
        elif op == "dve_scale":
            nisa.tensor_scalar(dst=r, data=x_sb, op0=nl.multiply, operand0=scale, engine=nisa.engine.vector)
        elif op == "dve_copy":
            nisa.tensor_copy(dst=r, src=x_sb, engine=nisa.engine.vector)
        elif op == "act_psum":
            nisa.activation(dst=r, op=nl.copy, data=ps[0:P, 0:F], scale=scale)
        elif op == "dve_psum":
            nisa.tensor_scalar(dst=r, data=ps[0:P, 0:F], op0=nl.multiply, operand0=scale, engine=nisa.engine.vector)
        elif op == "pool_copy":
            nisa.tensor_copy(dst=r, src=x_sb, engine=nisa.engine.gpsimd)
        else:
            assert False, op
        nisa.dma_copy(dst=out[i, 0:P, 0:F], src=r)
    return out


@nki.jit
def fp8_bench(x, w, mode="fp8", fmt="e4m3", reps=16, kt=16, banks=8, cast="dve"):
    """수축 길이 kt*256인 누산 그룹을 reps*banks번 돈다. 값이 아니라 시간을 본다.

    x [128, 2*kt, 512] bf16, w [128, 2*kt, 128] bf16.
    mode="fp8":  칩 안에서 FP8로 바꾼 뒤 double_row 행렬곱 kt개가 그룹 하나.
    mode="bf16": 보통 행렬곱 2*kt개가 그룹 하나(같은 수축 길이).
    그룹 결과는 SBUF의 fp32 합에 더해 둔다(결과가 쓰이지 않아 지워지는 일이 없게).
    """
    out = nl.ndarray((P, banks, NT), dtype=nl.float32, buffer=nl.shared_hbm)
    x_sb = nl.ndarray((P, 2 * kt, NT), dtype=nl.bfloat16, buffer=nl.sbuf)
    w_sb = nl.ndarray((P, 2 * kt, P), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    nisa.dma_copy(dst=w_sb, src=w)
    acc = nl.ndarray((P, banks, NT), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    if mode == "fp8":
        dt = _nl_fp8(fmt)
        x8 = nl.ndarray((P, kt, 2, NT), dtype=dt, buffer=nl.sbuf)
        w8 = nl.ndarray((P, kt, 2, P), dtype=dt, buffer=nl.sbuf)
        for k in range(kt):
            if cast == "dve":
                nisa.tensor_copy(dst=x8[0:P, k, 0:2, 0:NT], src=x_sb[0:P, 2 * k:2 * k + 2, 0:NT],
                                 engine=nisa.engine.vector)
                nisa.tensor_copy(dst=w8[0:P, k, 0:2, 0:P], src=w_sb[0:P, 2 * k:2 * k + 2, 0:P],
                                 engine=nisa.engine.vector)
            else:
                nisa.activation(dst=x8[0:P, k, 0:2, 0:NT], op=nl.copy, data=x_sb[0:P, 2 * k:2 * k + 2, 0:NT])
                nisa.activation(dst=w8[0:P, k, 0:2, 0:P], op=nl.copy, data=w_sb[0:P, 2 * k:2 * k + 2, 0:P])
    ps = [nl.ndarray((P, NT), dtype=nl.float32, buffer=nl.psum) for _ in range(banks)]
    for r in range(reps):
        for b in range(banks):
            if mode == "fp8":
                for k in range(kt):
                    nisa.nc_matmul(dst=ps[b][0:P, 0:NT], stationary=w8[0:P, k, 0:2, 0:P],
                                   moving=x8[0:P, k, 0:2, 0:NT],
                                   perf_mode=nisa.matmul_perf_mode.double_row, accumulate=(k > 0))
            else:
                for k in range(2 * kt):
                    nisa.nc_matmul(dst=ps[b][0:P, 0:NT], stationary=w_sb[0:P, k, 0:P],
                                   moving=x_sb[0:P, k, 0:NT], accumulate=(k > 0))
            nisa.tensor_tensor(dst=acc[0:P, b, 0:NT], data1=acc[0:P, b, 0:NT], data2=ps[b][0:P, 0:NT], op=nl.add)
    nisa.dma_copy(dst=out, src=acc)
    return out


# ---------------------------------------------------------------------------


def arrange_double(a):
    """[K, N] (K는 256의 배수) -> [K/256, 128, 2, N]. 수축 색인 c는 타일 c//256, partition (c%256)//2, 둘째 축 c%2."""
    K, N = a.shape
    assert K % 256 == 0
    return np.ascontiguousarray(a.reshape(K // 256, P, 2, N))


def run(kernel, where, /, *args, **kw):
    """where가 "sim"이면 시뮬레이터, 아니면 칩에서 돌린다. 커널 인자와 이름이 겹치지 않게 위치 전용으로 받는다."""
    if where == "sim":
        return np.asarray(nki.simulate(kernel)(*args, **kw))
    return np.asarray(nki.execute(kernel, *args, **kw))


def case_mm(args, rng):
    results = []
    shapes = [(args.kt, args.tokens, args.m)] if args.kt else [(4, 512, 128), (3, 300, 100), (16, 512, 128)]
    for kt, T, M in shapes:
        for fx, fw in (("e4m3", "e4m3"), ("e5m2", "e4m3"), ("e5m2", "e5m2")):
            K = kt * 256
            x = rng.standard_normal((K, T)).astype(np.float32) * 4.0
            w = (rng.standard_normal((K, M)) / np.sqrt(K)).astype(np.float32) * 64.0
            x8 = x.astype(NP_FP8[fx])
            w8 = w.astype(NP_FP8[fw])
            ref = w8.astype(np.float32).T @ x8.astype(np.float32)
            ref_exact = w.T @ x
            t0 = time.time()
            out = run(fp8_mm, args.mode, arrange_double(x8), arrange_double(w8)).astype(np.float32)
            rel = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
            # 검증의 검증: K 타일 하나를 뺀 기준값과는 맞지 않아야 한다.
            ref_wrong = w8[256:].astype(np.float32).T @ x8[256:].astype(np.float32)
            rel_wrong = float(np.linalg.norm(out - ref_wrong) / np.linalg.norm(ref_wrong))
            results.append({
                "kt": kt, "tokens": T, "m": M, "x": fx, "w": fw,
                "rel_l2_vs_fp8_product": rel, "rel_l2_vs_dropped_tile": rel_wrong,
                "quantization_rel_l2": float(np.linalg.norm(ref - ref_exact) / np.linalg.norm(ref_exact)),
                "seconds": round(time.time() - t0, 1), "pass": bool(rel < 1e-3 and rel_wrong > 1e-2),
            })
            print(json.dumps(results[-1]), flush=True)
    return {"case": "mm", "results": results, "pass": all(r["pass"] for r in results)}


def _truncate(v32, fmt):
    """0 쪽으로 버리는 FP8 변환(대조용)."""
    q = v32.astype(NP_FP8[fmt]).astype(np.float32)
    over = np.abs(q) > np.abs(v32)
    if not over.any():
        return q
    bits = q.astype(NP_FP8[fmt]).view(np.uint8).copy()
    bits[over] -= 1                      # 부호-크기 표현이라 비트 값을 1 줄이면 크기가 한 칸 준다
    return bits.view(NP_FP8[fmt]).astype(np.float32)


def case_cast(args, rng):
    fmt = args.fmt
    F = 512
    x = rng.standard_normal((P, F)).astype(np.float32)
    x[0:32] *= 30.0                                   # 넓은 범위
    x[32:48] *= 1e-3                                  # 정규 범위 아래(subnormal)
    # FP8에서 이웃한 두 값의 정확히 가운데(짝수 반올림과 버림을 가른다)
    grid = np.arange(256, dtype=np.uint8).view(NP_FP8[fmt]).astype(np.float32)
    grid = np.sort(grid[np.isfinite(grid)])
    mids = ((grid[:-1] + grid[1:]) / 2).astype(np.float32)
    mids = mids[np.isfinite(mids)]
    x[48, :min(F, mids.size)] = mids[:F]
    # 범위를 넘는 값
    big = FP8_MAX[fmt]
    x[49, :8] = np.array([big, big * 1.01, big * 1.06, big * 2, big * 100, -big * 1.06, -big * 100, 0.0], np.float32)
    x = x.astype(BF16)
    x32 = x.astype(np.float32) * np.float32(args.scale)
    eye = np.eye(P, dtype=np.float32).astype(BF16)
    ops = tuple(args.ops.split(",")) if args.ops else CAST_OPS
    out = run(fp8_cast, args.mode, x, eye, fmt=fmt, scale=args.scale, ops=ops)
    res = {"case": "cast", "fmt": fmt, "scale": args.scale, "out_dtype": str(out.dtype), "ops": {}}
    for i, op in enumerate(ops):
        src = x.astype(np.float32) if op in ("dve_copy", "pool_copy") else x32
        got = out[i].astype(np.float32)
        rne = src.astype(NP_FP8[fmt]).astype(np.float32)
        trunc = _truncate(src, fmt)
        inr = np.abs(src) <= big                       # 범위 안의 값만 반올림 방식을 가른다
        inr[49] = False
        both = np.isfinite(got) & inr
        entry = {
            "match_round_nearest_even": float((got[both] == rne[both]).mean()),
            "match_truncate": float((got[both] == trunc[both]).mean()),
            "midpoints_match_rne": float((got[48] == rne[48]).mean()),
            "midpoints_match_trunc": float((got[48] == trunc[48]).mean()),
            "non_finite_in_range": int((~np.isfinite(got[inr])).sum()),
            "overflow_inputs": [float(v) for v in src[49, :8]],
            "overflow_outputs": [float(v) for v in got[49, :8]],
            "rel_l2_vs_source": float(np.linalg.norm((got - src)[both]) / np.linalg.norm(src[both])),
        }
        res["ops"][op] = entry
    return res


def case_bench(args, rng):
    kt = args.kt or 16
    x = rng.standard_normal((P, 2 * kt, NT)).astype(np.float32).astype(BF16)
    w = (rng.standard_normal((P, 2 * kt, P)) / 16.0).astype(np.float32).astype(BF16)
    t0 = time.time()
    out = run(fp8_bench, args.mode, x, w, mode=args.bench_mode, fmt=args.fmt, reps=args.reps, kt=kt,
              banks=args.banks, cast=args.bench_cast).astype(np.float32)
    # 기준: 그룹 하나의 값 x reps. FP8이면 양자화한 값으로 계산한다.
    if args.bench_mode == "fp8":
        xq = x.astype(np.float32).astype(NP_FP8[args.fmt]).astype(np.float32)
        wq = w.astype(np.float32).astype(NP_FP8[args.fmt]).astype(np.float32)
    else:
        xq, wq = x.astype(np.float32), w.astype(np.float32)
    one = np.einsum("pkm,pkn->mn", wq, xq)
    ref = np.broadcast_to(one[:, None, :] * args.reps, out.shape)
    mm = args.reps * args.banks * (kt if args.bench_mode == "fp8" else 2 * kt)
    return {"case": "bench", "bench_mode": args.bench_mode, "fmt": args.fmt, "reps": args.reps, "kt": kt,
            "banks": args.banks, "matmuls": mm,
            "gflop": round(2 * 256 * kt * P * NT * args.reps * args.banks / 1e9, 4),
            "rel_l2": float(np.linalg.norm(out - ref) / np.linalg.norm(ref)),
            "finite": bool(np.isfinite(out).all()), "seconds": round(time.time() - t0, 1)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", choices=["mm", "cast", "bench"], required=True)
    p.add_argument("--mode", choices=["sim", "device"], required=True)
    p.add_argument("--fmt", choices=["e4m3", "e5m2"], default="e4m3")
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--ops", default="")
    p.add_argument("--kt", type=int, default=0)
    p.add_argument("--tokens", type=int, default=512)
    p.add_argument("--m", type=int, default=128)
    p.add_argument("--reps", type=int, default=16)
    p.add_argument("--banks", type=int, default=8)
    p.add_argument("--bench-mode", choices=["fp8", "bf16"], default="fp8")
    p.add_argument("--bench-cast", choices=["dve", "act"], default="dve")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    info = {"mode": args.mode, "nki": getattr(nki, "__version__", "?"),
            "target": os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE", "(unset)"),
            "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG", "(unset)")}
    info.update({"mm": case_mm, "cast": case_cast, "bench": case_bench}[args.case](args, rng))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    sys.exit(main())
