"""같은 die의 논리 코어 둘을 함께 쓰면 느려지는 현상의 최소 재현. Trn2 인스턴스에서 실행한다.

    NEURON_LOGICAL_NC_CONFIG=2 NEURON_PLATFORM_TARGET_OVERRIDE=trn2 \
        python 40_die_power_repro.py --sets "0;0,1;0,2;0,1,2;0,1,2,3" --seconds 20

모델 가중치가 필요 없다. BF16 행렬곱(nki.isa.nc_matmul)만 반복하는 NKI 커널 하나를 논리 코어마다 프로세스
하나씩 띄워(NEURON_RT_VISIBLE_CORES=<n>) 쉬지 않고 부르고, 그동안 Neuron 드라이버의 sysfs 값을 읽는다.
--sets의 조합을 차례로 돌린다(세미콜론으로 구분, 조합 안은 쉼표). 조합마다 --seconds 동안 돌고 --rest 동안 쉰다.

출력(--out 폴더)
  summary.txt, summary.json   조합별 코어당 호출 시간·처리량, die 전력 사용률, ham_throttle 값
  core<n>.jsonl               코어별 호출 시각과 시간
  sysfs.jsonl                 0.25초 간격의 sysfs 기록
  neuron_monitor.jsonl, top_<조합>.txt, dmesg_neuron.txt, env.txt   (--collect를 주면)

읽는 sysfs 값(/sys/devices/virtual/neuron_device/neuron0/ 아래)
  stats/hardware/power/utilization_raw                       die별 값(100으로 나누면 %)
  neuron_core<n>/stats/hardware/ham_throttle/throttle        물리 코어별 mean=x/255
  neuron_core<n>/stats/hardware/tensor_engine/pe_cntrs       물리 코어별 행렬곱 활동 카운터
  stats/hardware/temperature

커널 하나의 호출은 물리 코어마다 2*128*128*512 FLOP짜리 행렬곱을 2*kt*banks*reps번 한다(LNC 2에서는 논리
코어의 두 물리 코어가 같은 일을 한다). 값은 쓰지 않고 시간만 본다.
"""

import argparse
import glob
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time

try:
    import nki
    import nki.isa as nisa
    import nki.language as nl
except ImportError:          # 부모 프로세스는 nki 없이도 돈다(자식이 쓴다)
    nki = None

SYS = "/sys/devices/virtual/neuron_device/neuron0"
P = 128
NT = 512

if nki is not None:
    @nki.jit
    def mm_loop(x, w, reps=96, kt=16, banks=8):
        """x [128, 2*kt, 512] bf16, w [128, 2*kt, 128] bf16. 수축 길이 2*kt*128인 누산 그룹을 reps*banks번 돈다."""
        out = nl.ndarray((P, banks, NT), dtype=nl.float32, buffer=nl.shared_hbm)
        x_sb = nl.ndarray((P, 2 * kt, NT), dtype=nl.bfloat16, buffer=nl.sbuf)
        w_sb = nl.ndarray((P, 2 * kt, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_sb, src=x)
        nisa.dma_copy(dst=w_sb, src=w)
        acc = nl.ndarray((P, banks, NT), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=acc, value=0.0)
        ps = [nl.ndarray((P, NT), dtype=nl.float32, buffer=nl.psum) for _ in range(banks)]
        for r in range(reps):
            for b in range(banks):
                for k in range(2 * kt):
                    nisa.nc_matmul(dst=ps[b][0:P, 0:NT], stationary=w_sb[0:P, k, 0:P],
                                   moving=x_sb[0:P, k, 0:NT], accumulate=(k > 0))
                # 그룹 결과를 SBUF의 합에 더해 둔다(결과가 쓰이지 않아 지워지는 일이 없게)
                nisa.tensor_tensor(dst=acc[0:P, b, 0:NT], data1=acc[0:P, b, 0:NT], data2=ps[b][0:P, 0:NT], op=nl.add)
        nisa.dma_copy(dst=out, src=acc)
        return out


def gflop_per_call(reps, kt, banks, phys_per_logical):
    return 2 * P * P * NT * (2 * kt) * banks * reps * phys_per_logical / 1e9


# ---------------------------------------------------------------------------
# 자식: 논리 코어 하나에서 정해진 구간 동안 커널을 반복한다
# ---------------------------------------------------------------------------

def worker(args):
    import torch
    import torch_neuronx  # noqa: F401

    windows = [tuple(float(v) for v in w.split("-")) for w in args.windows.split(",") if w]
    g = torch.Generator().manual_seed(0)
    x = torch.randn(P, 2 * args.kt, NT, generator=g).to(torch.bfloat16).to("neuron").contiguous()
    w = (torch.randn(P, 2 * args.kt, P, generator=g) / 16).to(torch.bfloat16).to("neuron").contiguous()
    kw = dict(reps=args.reps, kt=args.kt, banks=args.banks)
    t0 = time.time()
    for _ in range(3):                                   # 컴파일, 적재, 예열
        mm_loop(x, w, **kw)
    torch.neuron.synchronize()
    with open(args.log, "w") as f:
        f.write(json.dumps({"ready": round(time.time() - args.t0, 2), "compile_s": round(time.time() - t0, 1)}) + "\n")
        f.flush()
        for a, b in windows:
            while time.time() < args.t0 + a:
                time.sleep(0.002)
            while time.time() < args.t0 + b:
                s = time.time()
                for _ in range(args.burst):              # 기다리지 않고 이어서 낸다(칩이 쉬지 않게)
                    mm_loop(x, w, **kw)
                torch.neuron.synchronize()
                e = time.time()
                f.write(json.dumps({"t": round(e - args.t0, 4), "ms": round((e - s) * 1000 / args.burst, 4)}) + "\n")
            f.flush()


# ---------------------------------------------------------------------------
# 부모: 자식을 띄우고 sysfs를 읽고 요약한다
# ---------------------------------------------------------------------------

def read(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError as err:
        return f"ERR {err}"


def sysfs_row(cores):
    row = {}
    raw = read(f"{SYS}/stats/hardware/power/utilization_raw").strip().splitlines()[1:]
    row["die_bips"] = [int(line.split(",")[1]) for line in raw if line.count(",") >= 2]
    thr, mm = [], []
    for c in cores:
        first = (read(f"{SYS}/neuron_core{c}/stats/hardware/ham_throttle/throttle").splitlines() or [""])[0]
        m = re.search(r"mean=(\d+)/255", first)
        thr.append(int(m.group(1)) if m else None)
        lines = read(f"{SYS}/neuron_core{c}/stats/hardware/tensor_engine/pe_cntrs").strip().splitlines()[1:]
        mm.append(sum(int(line.split(",")[1]) for line in lines if line.count(",") == 3))
    row["throttle"] = thr
    row["mm"] = mm
    row["temp"] = [int(v) for v in read(f"{SYS}/stats/hardware/temperature").split() if v.lstrip("-").isdigit()]
    return row


def run_quiet(cmd, path, shell=False):
    try:
        out = subprocess.run(cmd, shell=shell, capture_output=True, text=True, timeout=60)
        text = out.stdout + (("\n[stderr]\n" + out.stderr) if out.stderr.strip() else "")
    except (OSError, subprocess.SubprocessError) as err:
        text = f"failed: {err}"
    with open(path, "w") as f:
        f.write(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sets", default="0;0,1;0,2;0,1,2;0,1,2,3", help="차례로 돌릴 논리 코어 조합")
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--rest", type=float, default=10.0)
    p.add_argument("--lead", type=float, default=90.0,
                   help="측정을 시작하기 전에 기다리는 시간(초). 자식들이 이 안에 커널 컴파일을 마쳐야 한다(실측 약 15초)")
    p.add_argument("--reps", type=int, default=96)
    p.add_argument("--kt", type=int, default=16)
    p.add_argument("--banks", type=int, default=8)
    p.add_argument("--burst", type=int, default=20)
    p.add_argument("--out", default=os.path.expanduser("~/die_power_repro"))
    p.add_argument("--collect", action="store_true", help="neuron-monitor, top, dmesg, neuron-ls 출력도 저장한다")
    p.add_argument("--worker", action="store_true")
    p.add_argument("--t0", type=float, default=0.0)
    p.add_argument("--windows", default="")
    p.add_argument("--log", default="")
    args = p.parse_args()
    if args.worker:
        return worker(args)

    os.makedirs(args.out, exist_ok=True)
    sets = [[int(c) for c in s.split(",")] for s in args.sets.split(";") if s]
    logical = sorted({c for s in sets for c in s})
    lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
    phys = sorted(int(re.search(r"neuron_core(\d+)$", d).group(1)) for d in glob.glob(f"{SYS}/neuron_core*"))
    step = args.seconds + args.rest
    t0 = time.time() + args.lead
    windows = {c: [f"{i * step}-{i * step + args.seconds}" for i, s in enumerate(sets) if c in s] for c in logical}

    if args.collect:
        run_quiet("neuron-ls; echo; dpkg -l | grep -i neuron; echo; env | grep -i neuron", os.path.join(args.out, "env.txt"), shell=True)
    monitor = None
    if args.collect:
        try:
            monitor = subprocess.Popen(["neuron-monitor"], stdout=open(os.path.join(args.out, "neuron_monitor.jsonl"), "w"),
                                       stderr=subprocess.DEVNULL)
        except OSError:
            monitor = None

    procs = []
    for c in logical:
        env = dict(os.environ, NEURON_RT_VISIBLE_CORES=str(c))
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--t0", str(t0), "--windows", ",".join(windows[c]),
               "--log", os.path.join(args.out, f"core{c}.jsonl"), "--reps", str(args.reps), "--kt", str(args.kt),
               "--banks", str(args.banks), "--burst", str(args.burst)]
        procs.append(subprocess.Popen(cmd, env=env, stdout=open(os.path.join(args.out, f"core{c}.log"), "w"),
                                      stderr=subprocess.STDOUT))

    rows, stop = [], threading.Event()

    def sample():
        with open(os.path.join(args.out, "sysfs.jsonl"), "w") as f:
            while not stop.is_set():
                row = dict(t=round(time.time() - t0, 3), **sysfs_row(phys))
                rows.append(row)
                f.write(json.dumps(row) + "\n")
                time.sleep(0.25)

    th = threading.Thread(target=sample, daemon=True)
    th.start()
    for i, s in enumerate(sets):
        if args.collect:                                  # 조합이 5초쯤 돈 시점의 top
            while time.time() < t0 + i * step + 5:
                time.sleep(0.2)
            run_quiet("top -b -n 1 | head -20", os.path.join(args.out, "top_%s.txt" % "_".join(map(str, s))), shell=True)
    for pr in procs:
        pr.wait()
    stop.set()
    th.join()
    if monitor is not None:
        monitor.terminate()
    if args.collect:
        # 일반 사용자의 dmesg는 막혀 있을 수 있다. 파이프의 종료 코드는 마지막 명령(tail)의 것이라
        # "dmesg | grep | tail || sudo ..." 꼴은 넘어가지 않는다. sudo를 먼저 시도하고, 안 되면 그냥 읽는다.
        run_quiet("(sudo -n dmesg 2>/dev/null || dmesg 2>/dev/null) | grep -i neuron | tail -n 400",
                  os.path.join(args.out, "dmesg_neuron.txt"), shell=True)

    # ---- 요약
    calls = {}
    for c in logical:
        try:
            calls[c] = [json.loads(line) for line in open(os.path.join(args.out, f"core{c}.jsonl")) if line.strip()]
        except OSError:
            calls[c] = []
    not_ready = [c for c in logical if not any("ready" in r and r["ready"] < 0 for r in calls[c])]
    g_logical = gflop_per_call(args.reps, args.kt, args.banks, lnc)
    summary = {"start_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(t0)), "seconds": args.seconds, "lnc": lnc,
               "gflop_per_call_per_logical_core": round(g_logical, 1), "not_ready_before_start": not_ready, "sets": []}
    lines = ["start %s UTC, %g s per set, %.1f GFLOP per call per logical core (LNC %d)" %
             (summary["start_utc"], args.seconds, g_logical, lnc), ""]
    for i, s in enumerate(sets):
        a, b = i * step + 3, i * step + args.seconds - 1          # 처음 3초와 마지막 1초는 뺀다
        ms = {c: statistics.median([r["ms"] for r in calls[c] if "ms" in r and a <= r["t"] < b] or [float("nan")]) for c in s}
        win = [r for r in rows if a <= r["t"] < b]
        die = [round(statistics.mean(r["die_bips"][j] for r in win if len(r["die_bips"]) > j) / 100, 1)
               for j in range(len(win[0]["die_bips"]))] if win else []
        thr = [round(statistics.mean(r["throttle"][j] for r in win if r["throttle"][j] is not None)) for j in range(len(phys))] if win else []
        first, last = (win[0]["mm"], win[-1]["mm"]) if win else ([], [])
        active = [phys[j] for j in range(len(phys)) if last and last[j] - first[j] > 0]
        tf = {c: g_logical / ms[c] for c in s}
        entry = {"logical_cores": s, "window_utc": [time.strftime("%H:%M:%S", time.gmtime(t0 + i * step)),
                                                    time.strftime("%H:%M:%S", time.gmtime(t0 + i * step + args.seconds))],
                 "call_ms": {str(c): round(ms[c], 3) for c in s}, "tflops": {str(c): round(tf[c], 1) for c in s},
                 "tflops_total": round(sum(tf.values()), 1), "die_power_pct": die, "ham_throttle_mean_per_physical_core": thr,
                 "active_physical_cores": active, "temp_max": [max(r["temp"][j] for r in win) for j in range(len(win[0]["temp"]))] if win and win[0]["temp"] else []}
        summary["sets"].append(entry)
        lines.append("logical cores %-9s %s~%s  call ms %s  TFLOPS %s (total %.0f)  die power %% %s  ham_throttle/255 %s  "
                     "temperature max %s  active physical cores %s" % (
            "+".join(map(str, s)), entry["window_utc"][0], entry["window_utc"][1],
            " / ".join("%.2f" % ms[c] for c in s), " / ".join("%.0f" % tf[c] for c in s), entry["tflops_total"],
            die, thr, entry["temp_max"], active))
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if not_ready:
        print("WARNING: workers for logical cores %s were not ready before the start time; raise --lead" % not_ready)


if __name__ == "__main__":
    main()
