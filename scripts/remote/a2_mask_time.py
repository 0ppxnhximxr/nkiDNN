"""K2-T1 키 마스크 시간 비교: 같은 N에서 마스크 없음 / (가) bias / (나) vcol NEFF를 한 프로세스에서 번갈아 잰다(nrtpy device).

a2_mask_device.sh가 남긴 NEFF(~/nkidnn/out/k2-attn/neff/<경우>/<마스크>_<경로>/kernel.neff)를 쓴다. 조용한 칩에서:
    NKIDNN_SRC=~/nkidnn/k2-attn/src bash ~/nkidnn/remote/corerun.sh --perf 1 bash ~/nkidnn/remote/run.sh \
        ~/nkidnn/k2-attn/remote/a2_mask_time.py --reps 3 --profile c1_fast,c4_fast
입력은 탐침과 같은 분포(정규화 q, k와 유효 0/1 마스크)다. 측정마다 그 코어의 물리 코어 스로틀 값, 칩 온도, die 전력
사용률을 앞뒤로 기록한다. 결과 JSONL: ~/nkidnn/out/k2-attn/time.jsonl, 표: 마지막 줄들.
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
    v = os.environ.get("NEURON_RT_VISIBLE_CORES", "")
    out = []
    for part in v.split(","):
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


def make_inputs(model, case):
    """탐침과 같은 분포. NEFF 입력 이름이 커널 인자 이름이면 이름으로, 아니면 순서(q_T, k_T, v, key_mask)로 맞춘다."""
    cfg = probe.CASES[case]
    info = model.input_tensors_info
    names = list(info.keys())
    dh = 128
    G = tuple(info["q_T" if "q_T" in info else names[0]].shape)[0] // dh
    B = len(cfg["valid"])
    N = cfg["img"] + cfg["bucket"]
    if "adv" in cfg:
        nv = [cfg["img"] + cfg["valid"][g // (G // B)] for g in range(G)]
        q, k, v = probe.make_adv(G, dh, N, nv, cfg["adv"], 20.0, 0)
    else:
        q, k, v = probe.make_inputs(G, dh, N, 1.5, 0.02, 0)
    q_T, k_T, v_in = probe.to_kernel(q, k, v)
    mask = np.zeros((B, N), dtype=np.float32)
    for b, val in enumerate(cfg["valid"]):
        mask[b, :cfg["img"] + val] = 1.0
    arrs = {"q_T": q_T, "k_T": k_T, "v": v_in, "key_mask": mask}
    order = ["q_T", "k_T", "v", "key_mask"]
    out = {}
    for i, n in enumerate(names):
        key = n if n in arrs else order[i]
        a = arrs[key]
        want = kbench.DTYPES[info[n].dtype]
        assert tuple(a.shape) == tuple(info[n].shape), (n, a.shape, info[n].shape)
        out[n] = NrtpyTensor.from_numpy(np.ascontiguousarray(a.astype(np.float32).astype(want)), name=n)
    return out, G, N


def main():
    p = argparse.ArgumentParser()
    # 플랜의 c1·c3·c4·t1 빠른 경로, c1·c4 일반 경로 + 꼬리 타일이 전부인 t2(텍스트 블록 512)
    p.add_argument("--configs", default="c1_fast,c3_fast,c4_fast,t1_fast,t2_fast,c1_general,c4_general")
    p.add_argument("--masks", default="none,bias,vcol")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--profile", default="", help="프로파일 요약도 뜰 구성(쉼표 목록, 마스크 셋 모두)")
    p.add_argument("--neff-root", default="~/nkidnn/out/k2-attn/neff")
    p.add_argument("--out", default="~/nkidnn/out/k2-attn/time.jsonl")
    args = p.parse_args()
    root = os.path.expanduser(args.neff_root)
    phys = phys_cores()
    masks = args.masks.split(",")
    models = {}
    for cp in args.configs.split(","):
        case, path = cp.split("_")
        for mm in masks:
            neff = os.path.join(root, case, f"{mm}_{path}", "kernel.neff")
            model = NrtpyModel.load_from_neff(neff)
            inputs, G, N = make_inputs(model, case)
            gflop = 4 * G * N * N * 128 / 1e9
            models[(cp, mm)] = (model, inputs, gflop, neff)
    rows = []
    outf = open(os.path.expanduser(args.out), "a")
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    for rep in range(args.reps):
        for cp in args.configs.split(","):
            for mm in masks:
                model, inputs, gflop, neff = models[(cp, mm)]
                before = chip_state(phys)
                st = model.benchmark(inputs=inputs, warmup_iter=args.warmup, benchmark_iter=args.iters, mode="device")
                after = chip_state(phys)
                r = dict(stamp=stamp, rep=rep, config=cp, mask=mm, device_ms_min=round(st.min_ms, 4),
                         device_ms_mean=round(st.mean_ms, 4), device_ms_std=round(st.std_dev_ms, 4),
                         gflop=round(gflop, 3), pct_of_peak=round(100 * gflop / st.min_ms / (78.6 * 2), 2),
                         before=before, after=after, cores=os.environ.get("NEURON_RT_VISIBLE_CORES"))
                rows.append(r)
                outf.write(json.dumps(r) + "\n")
                outf.flush()
                print(json.dumps(r), flush=True)
    prof = [c for c in args.profile.split(",") if c]
    for cp in prof:
        for mm in masks:
            model, inputs, gflop, neff = models[(cp, mm)]
            ntff = os.path.join(os.path.dirname(neff), "profile.ntff")
            if os.path.exists(ntff):
                os.remove(ntff)
            model(inputs=inputs, save_trace=True, ntff_name=ntff)
            pr = subprocess.run(["neuron-explorer", "view", "--output-format", "summary-json", "-n", neff, "-s", ntff],
                                capture_output=True, text=True)
            text = pr.stdout
            try:
                summ = json.loads(text[text.find("{"):])
                met = kbench.pick_metrics(summ)
                keep = {k: v for k, v in met.items()
                        if any(s in k for s in ("mfu_estimated_percent", "engine_active_time_percent",
                                                "throttle_activity", "total_time"))}
            except (json.JSONDecodeError, ValueError):
                keep = {"error": (pr.stderr or text)[-400:]}
            r = dict(stamp=stamp, profile=True, config=cp, mask=mm, metrics=keep)
            outf.write(json.dumps(r) + "\n")
            print(json.dumps(r), flush=True)
    outf.close()
    # 표: 구성별 마스크별 최소값의 중앙값(rep 셋), 마스크 없는 커널 대비 %
    print("config mask median_min_ms runs pct_vs_none pct_of_peak")
    for cp in args.configs.split(","):
        base = None
        for mm in masks:
            ts = [r["device_ms_min"] for r in rows if r["config"] == cp and r["mask"] == mm]
            med = statistics.median(ts)
            if mm == "none":
                base = med
            pk = statistics.median([r["pct_of_peak"] for r in rows if r["config"] == cp and r["mask"] == mm])
            d = "" if base is None else f"{100 * (med / base - 1):+.2f}%"
            print(cp, mm, round(med, 4), ts, d, pk)


if __name__ == "__main__":
    sys.exit(main())
