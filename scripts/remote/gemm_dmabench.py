"""HBM -> SBUF DMA 대역폭을 연속 구간 크기와 descriptor 방식별로 잰다(gemm 적재 설계용).

    NEURON_RT_VISIBLE_CORES=2 NEURON_LOGICAL_NC_CONFIG=1 bash ~/nkidnn/remote/run.sh \
        ~/nkidnn/remote/gemm_dmabench.py --run 512:hw:sync 1024:hw:sync ...

읽은 값을 쓰지 않는 DMA는 컴파일러가 지우므로 dead_code_elim=False로 컴파일한다.
x_T [2048, 4096] bf16 (16 MiB)를 gemm이 읽는 모양 그대로 [128, 16, n_tok] 창으로 나눠 SBUF에 올린다.
n_tok*2 바이트가 partition 한 행의 연속 구간이다. 같은 일을 하는 커널을 0 MiB(빈 적재)와 비교해
고정 비용을 빼고 대역폭을 낸다. 시간은 nrtpy device 모드 최소값이다.
"""

import argparse
import json
import os
import subprocess
import sys

import ml_dtypes
import numpy as np

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))

import nki  # noqa: E402
import nki.isa as nisa  # noqa: E402
import nki.language as nl  # noqa: E402
from nki.compiler import CompileConfig  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


@nki.jit(compile_config=CompileConfig(dead_code_elim=False))
def dma_bench(x_T, n_tok=512, mode="hw", eng="sync", kch=16, frac=1):
    d, T = x_T.shape
    kt = d // 128
    out = nl.ndarray((128, 8), dtype=nl.float32, buffer=nl.shared_hbm)
    sb = nl.ndarray((128, kt, T), dtype=x_T.dtype, buffer=nl.sbuf)
    n_dma = 0
    n_win = (T // n_tok) // frac
    for w in range(n_win):
        for k0 in range(0, kt, kch):
            src = x_T.ap(pattern=[[T, 128], [128 * T, kch], [1, n_tok]], offset=k0 * 128 * T + w * n_tok)
            dst = sb[0:128, k0:k0 + kch, w * n_tok:(w + 1) * n_tok]
            e = eng
            if eng == "alt":
                e = "sync" if n_dma % 2 == 0 else "scalar"
            if mode == "hw":
                nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge,
                              engine=nisa.engine.sync if e == "sync" else nisa.engine.scalar)
            elif mode == "sw":
                nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.swdge)
            elif mode == "static":
                nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.none)
            else:
                nisa.dma_copy(dst=dst, src=src)
            n_dma += 1
    # 적재가 지워지지 않게 결과 하나를 남긴다.
    r = nl.ndarray((128, 8), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=r, src=sb[0:128, kt - 1, T - 8:T])
    nisa.dma_copy(dst=out, src=r)
    return out


def parse(spec):
    parts = spec.split(":")
    n_tok, mode, eng = int(parts[0]), parts[1], parts[2]
    kch = int(parts[3]) if len(parts) > 3 else 16
    frac = int(parts[4]) if len(parts) > 4 else 1
    return n_tok, mode, eng, kch, frac


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", nargs="+", help="n_tok:mode:eng[:kch[:frac]]")
    p.add_argument("--one", help="이 변형 하나만 컴파일·실행하고 끝낸다(런타임을 붙잡지 않게 자식 프로세스로 부른다)")
    args = p.parse_args()
    if args.one:
        n_tok, mode, eng, kch, frac = parse(args.one)
        rng = np.random.default_rng(0)
        x = rng.standard_normal((2048, 4096)).astype(np.float32).astype(ml_dtypes.bfloat16)
        nki.execute(dma_bench, x, n_tok=n_tok, mode=mode, eng=eng, kch=kch, frac=frac)
        return
    for spec in args.run:
        n_tok, mode, eng, kch, frac = parse(spec)
        art = os.path.expanduser(f"~/nkidnn/out/art/dmab_{spec.replace(':', '_')}")
        os.makedirs(art, exist_ok=True)
        c = subprocess.run([sys.executable, os.path.abspath(__file__), "--one", spec],
                           env=dict(os.environ, NKI_ARTIFACTS_DIR=art), capture_output=True, text=True)
        if c.returncode != 0:
            print(spec, "COMPILE/RUN ERR", (c.stdout + c.stderr)[-800:], flush=True)
            continue
        lnc = os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1")
        b = subprocess.run([sys.executable, os.path.join(HERE, "kbench.py"), os.path.join(art, "kernel.neff"),
                            "--cores", lnc, "--iters", "20"], capture_output=True, text=True)
        try:
            r = json.loads(b.stdout[b.stdout.find("{"):])
            mib = 16.0 / frac
            print(json.dumps({"spec": spec, "run_bytes": n_tok * 2, "dma_bytes": 128 * kch * n_tok * 2,
                              "MiB": mib, "min_us": round(r["device_ms_min"] * 1e3, 1),
                              "mean_us": round(r["device_ms_mean"] * 1e3, 1)}), flush=True)
        except Exception:
            print(spec, "ERR", (b.stdout + b.stderr)[-800:], flush=True)


if __name__ == "__main__":
    main()
