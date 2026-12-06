"""엔진별 원소 단위 명령 비용을 칩에서 잰다(attn_proj 설계용). 인스턴스에서 실행한다.

    NEURON_RT_VISIBLE_CORES=0 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/attn_proj_ubench.py

[128, 512] 타일 하나짜리 명령을 종류마다 여러 번 내고, 프로파일의 명령별 시간을 (엔진, 종류)로 묶어
중앙값을 출력한다. 종류는 명령 이름(name=)으로 구분한다.
"""

import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import CompileConfig

REP = 24
N = 512


# 결과를 읽지 않는 명령은 컴파일러가 지운다. 측정용이라 끈다.
@nki.jit(compile_config=CompileConfig(dead_code_elim=False))
def ubench(a, b):
    P = 128
    out = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.shared_hbm)
    a32 = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf)
    b32 = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=a32, src=a)
    nisa.dma_copy(dst=b32, src=b)
    a16 = nl.ndarray((P, N), dtype=nl.bfloat16, buffer=nl.sbuf)
    b16 = nl.ndarray((P, N), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=a16, src=a32)
    nisa.tensor_copy(dst=b16, src=b32)
    ps = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.psum)
    ones = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    nisa.nc_matmul(dst=ps, stationary=ones, moving=a16)
    col = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=col, value=0.5)
    acc = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)

    # 결과를 매번 다른 버퍼에 쓰면 SBUF가 모자라므로 몇 개를 돌려 쓴다(서로 의존이 생기지 않게 읽기 전용 입력만 쓴다).
    def dst32(i):
        return nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf)

    for i in range(REP):
        nisa.tensor_tensor(dst=dst32(i), data1=a32, data2=b32, op=nl.multiply, engine=nisa.engine.vector,
                           name=f"v_tt_f32_{i}")
    for i in range(REP):
        nisa.tensor_tensor(dst=dst32(i), data1=ps, data2=b32, op=nl.multiply, engine=nisa.engine.vector,
                           name=f"v_tt_psum_{i}")
    for i in range(REP):
        d = nl.ndarray((P, N), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=d, data1=a16, data2=b16, op=nl.multiply, engine=nisa.engine.vector,
                           name=f"v_tt_bf16_{i}")
    for i in range(REP):
        nisa.scalar_tensor_tensor(dst=dst32(i), data=a32, op0=nl.multiply, operand0=col, op1=nl.multiply,
                                  operand1=b32, name=f"v_stt_f32_{i}")
    for i in range(REP):
        nisa.tensor_tensor(dst=dst32(i), data1=a32, data2=b32, op=nl.multiply, engine=nisa.engine.gpsimd,
                           name=f"g_tt_f32_{i}")
    for i in range(REP):
        d = nl.ndarray((P, N), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=d, data1=a16, data2=b16, op=nl.multiply, engine=nisa.engine.gpsimd,
                           name=f"g_tt_bf16_{i}")
    for i in range(REP):
        nisa.tensor_scalar(dst=dst32(i), data=a32, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd,
                           name=f"g_rsqrt_{i}")
    for i in range(REP):
        nisa.activation(dst=dst32(i), op=nl.copy, data=ps, scale=col, name=f"s_act_psum_f32_{i}")
    for i in range(REP):
        d = nl.ndarray((P, N), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.activation(dst=d, op=nl.square, data=ps, name=f"s_sq_psum_bf16_{i}")
    for i in range(REP):
        nisa.activation(dst=dst32(i), op=nl.rsqrt, data=a32, name=f"s_rsqrt_{i}")
    nisa.tensor_tensor(dst=acc, data1=acc, data2=a32, op=nl.add)
    nisa.dma_copy(dst=out, src=acc)
    return out


def main():
    art = os.path.expanduser("~/nkidnn/out/attn_proj/ubench")
    os.makedirs(art, exist_ok=True)
    for f in glob.glob(os.path.join(art, "*")):
        if os.path.isfile(f):
            os.remove(f)
    os.environ["NKI_ARTIFACTS_DIR"] = art
    a = (np.random.default_rng(0).random((128, N)) + 0.5).astype(np.float32)
    b = (np.random.default_rng(1).random((128, N)) + 0.5).astype(np.float32)
    nki.execute(ubench, a, b)
    from nrtpy import NrtpyModel, NrtpyTensor
    neff = os.path.join(art, "kernel.neff")
    model = NrtpyModel.load_from_neff(neff)
    ins = {n: NrtpyTensor.from_numpy(a if i == 0 else b, name=n) for i, n in enumerate(model.input_tensors_info)}
    ntff = os.path.join(art, "profile.ntff")
    model(inputs=ins, save_trace=True, ntff_name=ntff)
    data = os.path.expanduser("~/nkidnn/prof_attn_proj")
    out = os.path.join(data, "profiles", "global", "ubench@latest")
    if os.path.exists(out):
        shutil.rmtree(out)
    subprocess.run(["neuron-explorer", "view", "-n", neff, "-s", ntff, "--data-path", data,
                    "--display-name", "ubench", "--ingest-only"], capture_output=True, text=True)
    ins_df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(out + "/Instruction*.parquet"))])
    df = ins_df[ins_df.pcore_idx == ins_df.pcore_idx.min()].copy()
    df = df[~df.opcode.isin(["EVENT_SEMAPHORE", "NOP", "DRAIN", "NOTIFY", "TENSOR_LOAD", "COMPARE_BRANCH",
                             "SET_ORDERING_MODE"])]
    keys = ["engine", "opcode", "src1_memory", "src1_dtype", "src2_dtype", "dst_dtype", "scalar_activation_fn"]
    for c in keys[2:]:
        df[c] = df[c].astype(str)
    res = {}
    for k, g in df.groupby(keys):
        if len(g) < 4:
            continue
        st = np.sort(g.start_ts.to_numpy())
        res[" ".join(k)] = {"n": int(len(g)), "duration_ns_median": float(g.duration_ns.median()),
                            "issue_interval_ns_median": float(np.median(np.diff(st)))}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    sys.exit(main())
