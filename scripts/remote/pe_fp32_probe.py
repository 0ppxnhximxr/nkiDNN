"""Tensor Engine 비용 탐침: fp32·bf16 행렬곱과 전치의 명령당 시간을 moving 폭(N), stationary 바꿈 여부로 잰다.
인스턴스에서 잠금 래퍼 안에서 부른다. 변형마다 nki.execute로 NEFF를 만들고 kbench(nrtpy device)로 잰다.

    bash ~/nkidnn/remote/corerun.sh 2 bash ~/nkidnn/te/remote/pe_fp32_probe.sh <폴더>

build: 변형마다 nki.execute로 NEFF를 만든다. report: 각 NEFF를 kbench로 잰 결과(<폴더>/<변형>/kbench.json)를 모아
명령당 시간 = (reps개 시간 - reps0개 시간) / (reps - reps0)을 적는다. 코어를 잡은 프로세스의 자식은 그 코어를 못 쓰므로
kbench는 셸에서 따로 부른다.
"""

import argparse
import json
import os

import numpy as np

import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def probe(x, w, op="mm", n=128, reps=64, nw=8, dt="fp32"):
    dtype = nl.float32 if dt == "fp32" else nl.bfloat16
    xs = nl.ndarray((128, 512), dtype=dtype, buffer=nl.sbuf)
    ws = nl.ndarray((128, nw, 128), dtype=dtype, buffer=nl.sbuf)
    xf = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
    wf = nl.ndarray((128, nw, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=xf, src=x)
    nisa.dma_copy(dst=wf, src=w[0:128, 0:nw, 0:128])
    nisa.tensor_copy(dst=xs, src=xf, engine=nisa.engine.vector)
    nisa.tensor_copy(dst=ws, src=wf, engine=nisa.engine.vector)
    out = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.shared_hbm)
    acc = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
    if op == "mm":
        for i in range(reps):
            nisa.nc_matmul(dst=acc[0:128, 0:n], stationary=ws[0:128, i % nw, 0:128], moving=xs[0:128, 0:n])
        res = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=res, value=0.0)
        nisa.tensor_copy(dst=res[0:128, 0:n], src=acc[0:128, 0:n], engine=nisa.engine.vector)
    else:   # 전치: 결과를 PSUM에 차례로 쓰고 마지막 것만 꺼낸다
        tdt = nl.float32 if dt == "fp32" else nl.bfloat16
        tp = nl.ndarray((128, 4, 128), dtype=tdt, buffer=nl.psum)
        for i in range(reps):
            nisa.nc_transpose(dst=tp[0:128, i % 4, 0:128], data=ws[0:128, i % nw, 0:128])
        res = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=res, src=tp.reshape((128, 512)), engine=nisa.engine.vector)
    nisa.dma_copy(dst=out, src=res)
    return out


def bench(d):
    t = open(os.path.join(d, "kbench.json")).read()
    return json.loads(t[t.find("{"):])["device_ms_min"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("build", "report"))
    p.add_argument("--out", default=os.path.expanduser("~/nkidnn/out/te/pe_probe"))
    p.add_argument("--reps", type=int, default=256)
    p.add_argument("--reps0", type=int, default=32)
    a = p.parse_args()
    rng = np.random.default_rng(0)
    x = rng.standard_normal((128, 512)).astype(np.float32)
    w = rng.standard_normal((128, 8, 128)).astype(np.float32)
    variants = []
    for dt in ("fp32", "bf16"):
        for n in (64, 128, 256, 512):
            variants.append(dict(op="mm", n=n, nw=8, dt=dt))
        variants.append(dict(op="mm", n=128, nw=1, dt=dt))      # 같은 stationary를 이어서
        variants.append(dict(op="tp", n=128, nw=8, dt=dt))
    rows = []
    for v in variants:
        t = {}
        for reps in (a.reps0, a.reps):
            d = os.path.join(a.out, f"{v['op']}_{v['dt']}_n{v['n']}_w{v['nw']}_r{reps}")
            if a.mode == "build":
                if os.path.exists(os.path.join(d, "kernel.neff")):
                    continue
                os.makedirs(d, exist_ok=True)
                os.environ["NKI_ARTIFACTS_DIR"] = d
                try:
                    nki.execute(probe, x, w, reps=reps, **v)
                except Exception as e:  # noqa: BLE001
                    print(f"build failed {d}: {type(e).__name__}: {str(e)[:300]}", flush=True)
            else:
                try:
                    t[reps] = bench(d)
                except (OSError, ValueError, KeyError):
                    t[reps] = None
        if a.mode == "build":
            continue
        if None in t.values():
            print(json.dumps({**v, "error": "missing"}), flush=True)
            continue
        per = (t[a.reps] - t[a.reps0]) / (a.reps - a.reps0) * 1e6
        row = {**v, "ms_small": t[a.reps0], "ms_big": t[a.reps], "ns_per_instr": round(per, 1)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(os.path.join(a.out, "pe_probe.json"), "w") as fh:
        json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
