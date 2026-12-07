"""K1-T4 확인: cross_half_fm의 프로그램 순서(손으로 맞춘 지연)가 짧은 단계와 큰 지연에서도 맞는지 시뮬레이터로 훑는다.

    NKIDNN_SRC=<트리> bash scripts/sim.sh scripts/remote/k1_lag_sweep.py [--quick] [-j 8] [--out 파일]

구성마다 bench `cross` 드라이버로 돌려 판정(유한, 비율 <= 1.5, 128토큰 타일)한다. 훑는 축:
    폭 (D, F) = (256, 256), (512, 256), (512, 512), (512, 128), (256, 128)        F/128 = 1, 2, 4
    샘플당 토큰 L, 배치 B, LNC: 코어당 토큰이 64 ~ 1100(블록 하나 ~ 셋, 마지막 블록이 짧은 경우 포함)
    지연: 기본(rms_lag 2, apply_lag 7, epi_lag 1, evac_lag 1), apply_lag 20, epi_lag 6, rms_lag 5, evac_lag 3
    잔차: bf16(출력 fp32, 갱신항을 본다), fp32(잔차·출력 fp32: 재적재 칸·x 적재 일정이 다르다)
기본 지연은 Anima 크기(F/128 = 16)에 맞춘 값이고, 고치기 전에는 F/128 = 2이거나 코어당 토큰이 256 이하면 출력이 NaN이었다.
LNC는 구성마다 하위 프로세스로 나눈다(nki를 불러오기 전에 정해야 한다).
"""

import argparse
import itertools
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.expanduser(os.environ.get("NKIDNN_SRC", os.path.join(HERE, "..", ".."))))

WIDTHS = [(256, 256), (512, 256), (512, 512), (512, 128), (256, 128)]
TOKENS = [(64, 1, 1), (128, 1, 1), (200, 1, 1), (256, 1, 1), (300, 1, 1), (513, 1, 1), (1100, 1, 1),
          (128, 1, 2), (256, 1, 2), (512, 1, 2), (600, 1, 2), (1100, 1, 2), (300, 2, 2), (1100, 2, 2), (4173, 1, 2)]
LAGS = ["", "apply_lag=20", "epi_lag=6", "rms_lag=5", "evac_lag=3", "apply_lag=20,epi_lag=6,rms_lag=5,evac_lag=3"]


def problems(quick):
    out = []
    for (D, F), (L, B, lnc), lag, res in itertools.product(WIDTHS, TOKENS, LAGS, ("bf16", "fp32")):
        if quick and lag not in ("", LAGS[-1]):
            continue
        p = f"cross:D={D},F={F},N=512,L={L},B={B},res={res},out=fp32,lnc={lnc}" + (f",{lag}" if lag else "")
        out.append((p, lnc))
    return out


def run_one(item):
    prob, lnc = item
    env = dict(os.environ, NEURON_LOGICAL_NC_CONFIG=str(lnc), OMP_NUM_THREADS="1", PYTHONPATH=SRC,
               NEURON_PLATFORM_TARGET_OVERRIDE="trn2")
    p = subprocess.run([sys.executable, "-m", "nkidnn.bench", "run", prob, "--mode", "sim", "--no-record"],
                       env=env, capture_output=True, text=True, cwd=SRC)
    line = (p.stdout.strip().splitlines() or [(p.stderr or "no output").strip().splitlines()[-1]])[-1]
    return prob, p.returncode, line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("-j", "--jobs", type=int, default=8)
    ap.add_argument("--out")
    a = ap.parse_args()
    todo = problems(a.quick)
    bad = 0
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for prob, rc, line in ex.map(run_one, todo):
            ok = rc == 0 and line.startswith("PASS")
            bad += not ok
            print(("OK  " if ok else "BAD ") + line[:230], flush=True)
            if a.out:
                with open(a.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"problem": prob, "rc": rc, "line": line, "ok": ok}) + "\n")
    print(f"cases {len(todo)}, bad {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
