"""K1-T8 기준선: neuron 장치 텐서의 head 묶음 자르기·잇기 시간과, 잘린 텐서를 커널 입력으로 넘길 때의 결과.

    bash ~/nkidnn/remote/corerun.sh 0 bash ~/nkidnn/remote/run.sh k1_slice_probe.py [--n 16512] [--out <jsonl>]

시간(TorchNeuron eager, 매번 torch.neuron.synchronize()까지의 호스트 시간, ms): 처음 한 번과 그 뒤 반복의 중앙값·최소.
    q·k는 특징 우선 [3072, N] bf16이라 head 묶음이 행 구간이고, v는 토큰 우선 [N, 3072]라 열 구간이다.
    row_view     q[1024:2048]                 (뷰만 만든다)
    row_clone    q[1024:2048].clone()         (행 구간을 새 텐서로 복사)
    col_contig   v[:, 1024:2048].contiguous() (열 구간 복사)
    cat3_rows    torch.cat([o0, o1, o2], 0)   (묶음 출력 [1024, N] 셋을 [3072, N]으로)
정확성(작은 꼴, attention2_fm 일반 경로): head 6개 텐서에서 묶음 하나(head 2..3)를 잘라 넘긴 결과가 따로 복사해 넘긴 결과,
    그리고 head 6개를 한 번에 부른 결과의 해당 행과 바이트 단위로 같은가. 자른 형태 셋을 본다: 행 뷰(q, k, 저장 위치가 0이
    아니다), 열 뷰를 그대로(v, 연속이 아니다), 열 뷰를 contiguous()로 복사한 것.
"""

import argparse
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.expanduser(os.environ.get("NKIDNN_SRC", os.path.join(HERE, "..", ".."))))
sys.path.insert(0, SRC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16512)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--out")
    a = ap.parse_args()
    import torch
    import torch_neuronx  # noqa: F401
    dev = "neuron"

    def sync():
        torch.neuron.synchronize()

    def timed(fn):
        sync()
        t0 = time.perf_counter()
        r = fn()
        sync()
        first = (time.perf_counter() - t0) * 1e3
        ts = []
        for _ in range(a.reps):
            t0 = time.perf_counter()
            r = fn()
            sync()
            ts.append((time.perf_counter() - t0) * 1e3)
        del r
        return {"first_ms": round(first, 3), "median_ms": round(statistics.median(ts), 4), "min_ms": round(min(ts), 4)}

    F, N = 3072, a.n
    g = torch.Generator().manual_seed(0)
    q = torch.randn(F, N, generator=g).to(torch.bfloat16).to(dev)
    v = torch.randn(N, F, generator=g).to(torch.bfloat16).to(dev)
    parts = [torch.randn(1024, N, generator=g).to(torch.bfloat16).to(dev) for _ in range(3)]
    sync()
    rec = {"N": N, "F": F, "dtype": "bf16", "reps": a.reps}
    rec["row_view"] = timed(lambda: q[1024:2048])
    rec["row_clone"] = timed(lambda: q[1024:2048].clone())
    rec["col_contig"] = timed(lambda: v[:, 1024:2048].contiguous())
    rec["cat3_rows"] = timed(lambda: torch.cat(parts, 0))
    rec["sync_only"] = timed(lambda: None)
    for k in ("row_view", "row_clone", "col_contig", "cat3_rows", "sync_only"):
        print(f"{k:12s} {rec[k]}", flush=True)

    # 정확성: 잘린 텐서를 커널 입력으로
    from nkidnn.kernels.attention2 import attention2_fm
    H, dh, L = 6, 128, 512
    qf = (0.5 * torch.randn(H * dh, L, generator=g)).to(torch.bfloat16)
    kf = (0.5 * torch.randn(H * dh, L, generator=g)).to(torch.bfloat16)
    vf = torch.randn(L, H * dh, generator=g).to(torch.bfloat16)
    qd, kd, vd = qf.to(dev), kf.to(dev), vf.to(dev)
    r0, r1 = 2 * dh, 4 * dh                                   # 묶음: head 2, 3

    def call(qq, kk, vv, heads):
        o = attention2_fm(qq, kk, vv, heads)
        sync()
        return o.detach().cpu().view(torch.int16).numpy()
    full = call(qd, kd, vd, H)[r0:r1]
    copy = call(qd[r0:r1].clone(), kd[r0:r1].clone(), vd[:, r0:r1].contiguous(), 2)
    view_c = call(qd[r0:r1], kd[r0:r1], vd[:, r0:r1].contiguous(), 2)
    res = {"copy_vs_full": bool((copy == full).all()), "rowview_vs_copy": bool((view_c == copy).all())}
    try:
        view_nc = call(qd[r0:r1], kd[r0:r1], vd[:, r0:r1], 2)
        res["colview_noncontig_vs_copy"] = bool((view_nc == copy).all())
        res["colview_noncontig_diff_elems"] = int((view_nc != copy).sum())
    except Exception as e:  # noqa: BLE001
        res["colview_noncontig_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    rec["kernel_input"] = res
    print("kernel_input", res, flush=True)
    if a.out:
        with open(a.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
