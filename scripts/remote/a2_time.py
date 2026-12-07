"""attention2_fm NEFF들의 디바이스 시간을 한 프로세스에서 번갈아 잰다(nrtpy device). 인스턴스에서, 조용한 칩에서:

    NKIDNN_SRC=~/nkidnn/k2-attn/src bash ~/nkidnn/remote/corerun.sh --perf 1 bash ~/nkidnn/remote/run.sh \
        ~/nkidnn/k2-attn/remote/a2_time.py --root ~/nkidnn/out/k2-attn/t2/neff \
        --spec "c1f/none=c1/none_fast" --spec "c1f/mask=c1/mask_fast,valid=4158" ... --reps 3 --profile c1f/none

spec: "<묶음>/<변형>=<root 아래 NEFF 폴더>[,valid=<유효 key 수>][,sb=<score_bias 값>]". 묶음마다 처음 적은 변형이 기준이다.
입력은 NEFF의 입력 이름과 모양으로 만든다: q_T [G*dh, Tq], k_T [G*dh, Tk], v [Tk, G*dh](토큰 우선)는 탐침과 같은 분포
(head별 RMS 정규화 x 1.5, 봉우리 2 %), key_mask [B, Tk]는 앞 valid개가 1, score_bias [1]은 sb(없으면 -C', C는 입력의
코시-슈바르츠 상한). valid가 있으면 계약대로 채운 key의 k·v를 0으로 둔다. 측정마다 그 코어의 물리 코어 스로틀(sysfs),
칩 온도, die 전력 사용률을 앞뒤로 적는다. 결과 JSONL은 --out, 마지막에 묶음별 표(3회 최소값의 중앙값, 기준 대비 %).
"""

import argparse
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
import time

import numpy as np
from nrtpy import NrtpyModel, NrtpyTensor

HERE = os.path.dirname(os.path.abspath(__file__))
SYS = "/sys/devices/virtual/neuron_device/neuron0"
LN2 = math.log(2.0)


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


probe = _load("a2probe", "a2_mask_probe.py")
kbench = _load("kbench", "kbench.py")


def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def chip_state(phys):
    """물리 코어별 스로틀(sysfs 통계의 mean 값, 쉴 때 128/255), 칩 온도(die 쪽 둘), die 전력 사용률 원문."""
    th = {}
    for c in phys:
        v = _read(f"{SYS}/neuron_core{c}/stats/hardware/ham_throttle/throttle") or ""
        m = [w for w in v.split() if w.startswith("mean=")]
        th[c] = m[0][5:] if m else v[:60]
    temp = None
    for _ in range(3):              # 칩이 바쁠 때 한 번 읽기가 비는 일이 있었다
        t = _read(f"{SYS}/stats/hardware/temperature")
        if t:
            temp = [int(x) for x in t.split() if x.lstrip("-").isdigit()]
            break
        time.sleep(0.05)
    return {"throttle": th, "temp": temp, "power_util": _read(f"{SYS}/stats/hardware/power/utilization")}


def phys_cores():
    """NEURON_RT_VISIBLE_CORES(논리, LNC 2)의 물리 코어. CLAUDE.md: 논리 0->4,5 1->6,7 2->2,3 3->0,1."""
    m = {0: (4, 5), 1: (6, 7), 2: (2, 3), 3: (0, 1)}
    out = []
    for part in os.environ.get("NEURON_RT_VISIBLE_CORES", "").split(","):
        if "-" in part:
            a, b = part.split("-")
            rng = range(int(a), int(b) + 1)
        elif part:
            rng = [int(part)]
        else:
            rng = []
        for c in rng:
            out += list(m.get(c, ()))
    return out


def parse_spec(sp):
    label, rest = sp.split("=", 1)
    parts = rest.split(",")
    d = {"label": label, "dir": parts[0]}
    for p_ in parts[1:]:
        k, v = p_.split("=", 1)
        d[k] = float(v) if k == "sb" else int(v)
    return d


def make_inputs(model, sp, dh):
    info = {n: tuple(t.shape) for n, t in model.input_tensors_info.items()}
    GD, Tq = info["q_T"]
    Tk = info["k_T"][1]
    G = GD // dh
    q, k, v = probe.make_inputs(G, dh, max(Tq, Tk), 1.5, 0.02, 0)
    q, k, v = q[:, :Tq].copy(), k[:, :Tk].copy(), v[:, :Tk].copy()
    valid = sp.get("valid")
    if valid is not None:
        k[:, valid:] = 0
        v[:, valid:] = 0
    q_T, k_T, v_in = probe.to_kernel(q, k, v) if Tq == Tk else (
        np.ascontiguousarray(q.transpose(0, 2, 1).reshape(GD, Tq)),
        np.ascontiguousarray(k.transpose(0, 2, 1).reshape(GD, Tk)),
        np.ascontiguousarray(v.transpose(1, 0, 2).reshape(Tk, GD)))
    arrs = {"q_T": q_T, "k_T": k_T, "v": v_in}
    if "key_mask" in info:
        B = info["key_mask"][0]
        mk = np.zeros((B, Tk), dtype=np.float32)
        mk[:, :valid if valid is not None else Tk] = 1.0
        arrs["key_mask"] = mk
    if "score_bias" in info:
        sb = sp.get("sb")
        if sb is None:
            cs = float(np.linalg.norm(q.astype(np.float32), axis=-1).max()
                       * np.linalg.norm(k.astype(np.float32), axis=-1).max() / math.sqrt(dh))
            sb = -math.ceil(cs / LN2) * LN2
        arrs["score_bias"] = np.array([sb], dtype=np.float32)
    out = {}
    for n, t in model.input_tensors_info.items():
        a = arrs[n]
        assert a.size == int(np.prod(t.shape)), (n, a.shape, t.shape)
        a = a.reshape(tuple(t.shape))                    # score_bias [1]은 NEFF에서 [1, 1]이다
        want = kbench.DTYPES[t.dtype]
        out[n] = NrtpyTensor.from_numpy(np.ascontiguousarray(a.astype(np.float32).astype(want)), name=n)
    return out, 4 * G * Tq * Tk * dh / 1e9


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="spec의 NEFF 폴더가 상대 경로로 붙는 뿌리")
    p.add_argument("--spec", action="append", required=True)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--dh", type=int, default=128)
    p.add_argument("--profile", default="", help="프로파일 요약도 뜰 spec 이름(쉼표 목록)")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    root = os.path.expanduser(args.root)
    phys = phys_cores()
    specs = [parse_spec(s_) for s_ in args.spec]
    models = {}
    for sp in specs:
        neff = os.path.join(root, sp["dir"], "kernel.neff")
        model = NrtpyModel.load_from_neff(neff)
        inputs, gflop = make_inputs(model, sp, args.dh)
        models[sp["label"]] = (model, inputs, gflop, neff)
    rows = []
    outf = open(os.path.expanduser(args.out), "a")
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    for rep in range(args.reps):
        for sp in specs:
            model, inputs, gflop, neff = models[sp["label"]]
            before = chip_state(phys)
            st = model.benchmark(inputs=inputs, warmup_iter=args.warmup, benchmark_iter=args.iters, mode="device")
            after = chip_state(phys)
            r = dict(stamp=stamp, rep=rep, label=sp["label"], dir=sp["dir"], device_ms_min=round(st.min_ms, 4),
                     device_ms_mean=round(st.mean_ms, 4), device_ms_std=round(st.std_dev_ms, 4), gflop=round(gflop, 3),
                     pct_of_peak=round(100 * gflop / st.min_ms / (78.6 * 2), 2), before=before, after=after,
                     cores=os.environ.get("NEURON_RT_VISIBLE_CORES"))
            rows.append(r)
            outf.write(json.dumps(r) + "\n")
            outf.flush()
            print(json.dumps(r), flush=True)
    for lab in [c for c in args.profile.split(",") if c]:
        model, inputs, gflop, neff = models[lab]
        ntff = os.path.join(os.path.dirname(neff), "profile.ntff")
        if os.path.exists(ntff):
            os.remove(ntff)
        model(inputs=inputs, save_trace=True, ntff_name=ntff)
        pr = subprocess.run(["neuron-explorer", "view", "--output-format", "summary-json", "-n", neff, "-s", ntff],
                            capture_output=True, text=True)
        text = pr.stdout
        try:
            met = kbench.pick_metrics(json.loads(text[text.find("{"):]))
            keep = {k: v for k, v in met.items()
                    if any(s_ in k for s_ in ("mfu_estimated_percent", "engine_active_time_percent",
                                              "throttle_activity", "total_time"))}
        except (json.JSONDecodeError, ValueError):
            keep = {"error": (pr.stderr or text)[-400:]}
        r = dict(stamp=stamp, profile=True, label=lab, ntff=ntff, metrics=keep)
        outf.write(json.dumps(r) + "\n")
        print(json.dumps(r), flush=True)
    outf.close()
    print("label median_min_ms runs pct_vs_group_base pct_of_peak")
    base = {}
    for sp in specs:
        lab = sp["label"]
        grp = lab.split("/")[0]
        ts = [r["device_ms_min"] for r in rows if r["label"] == lab]
        med = statistics.median(ts)
        base.setdefault(grp, med)
        pk = statistics.median([r["pct_of_peak"] for r in rows if r["label"] == lab])
        print(lab, round(med, 4), ts, f"{100 * (med / base[grp] - 1):+.2f}%", pk)


if __name__ == "__main__":
    sys.exit(main())
