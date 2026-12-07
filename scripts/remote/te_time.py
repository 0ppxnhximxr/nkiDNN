"""T-T3: 텍스트 인코더 Trn2 경로의 시간. 인스턴스에서 잠금 래퍼로 부른다.

    NKIDNN_SRC=~/nkidnn/te/src bash ~/nkidnn/remote/corerun.sh 2 bash ~/nkidnn/remote/run.sh \
        ~/nkidnn/te/remote/te_time.py --buckets 128,512 [--reps 5] [--tag x] [--gdn ours|nkilib|both]
    (확정 수치는 --perf 잠금 안에서: corerun.sh --perf 2 ...)

--gdn both: 같은 실행기(같은 올린 가중치)에서 GDN 경로를 바꿔 가며(ours, nkilib, ours, nkilib, ...) 잰다.
--proj both: 같은 실행기에서 층 입력 RMSNorm + 투영 경로를 바꿔 가며(fused, compiler, ...) 잰다(GDN은 --gdn 값).
결과 캐시는 끈다(같은 토큰 열을 되풀이해 재므로).

버킷마다(입력은 p4096의 앞 L토큰, L = 버킷 길이):
- 첫 호출 시간(컴파일 포함, 캐시가 차 있으면 적재만),
- 이어서 부른 호출 reps번의 호스트 시간(토큰 번호 -> 임베딩 행 꺼내기 -> 장치 -> last_hidden_state를 CPU로),
- 부품마다 동기화한 분해 한 번(동기화가 시간을 늘리므로 합은 위 시간보다 길다),
- 연산량(스펙 8.2): 선형 13.837 GFLOP × L + 어텐션 65,536 · L(L+1) + GDN 핵심 24층 × 32 head × L/128 × 33.6 MFLOP,
  사용률 = 연산량 / 시간 / 157.2 TFLOPS, L < 240이면 가중치 읽기 하한(21 ms, 0.65 TB/s 측정 대역폭) 대비.
- 측정 전후의 die 온도, 물리 코어별 스로틀 값(sysfs).
결과: TE_OUT/time_<tag>.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

SRC = Path(os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/te/src")))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch  # noqa: E402

from nkidnn.models import qwen35_text as qt  # noqa: E402
from nkidnn.models import te_runner as tr  # noqa: E402

MODEL = Path(os.path.expanduser(os.environ.get("TE_MODEL", "~/models/moss_image")))
OUT = Path(os.path.expanduser(os.environ.get("TE_OUT", "~/nkidnn/out/te")))
SYS = Path("/sys/devices/virtual/neuron_device/neuron0")
PEAK = 157.2e12
WEIGHT_FLOOR_S = 13.84e9 / 0.65e12


def log(*a):
    print(*a, flush=True)


def flops(L: int) -> float:
    gdn_core = 24 * 32 * (-(-L // 128)) * 33.6e6
    return 13.837e9 * L + 65536.0 * L * (L + 1) + gdn_core


def hw() -> dict:
    d = {}
    try:
        d["temperature"] = (SYS / "stats" / "hardware" / "temperature").read_text().split()
    except OSError:
        pass
    th = {}
    for c in sorted(SYS.glob("neuron_core*")):
        f = c / "stats" / "hardware" / "ham_throttle" / "throttle"
        if f.exists():
            txt = f.read_text()
            m = re.search(r"mean=(\d+)/255", txt)
            acts = dict(re.findall(r"(activity_\d)\s+(\d+)%", txt))
            th[c.name] = {"mean_of_255": int(m.group(1)) if m else None, "activity_pct": acts}
    d["throttle"] = th
    try:
        d["power_util"] = (SYS / "stats" / "hardware" / "power" / "utilization").read_text().strip()
    except OSError:
        pass
    return d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--buckets", default="128,512,2048,4096")
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--src-id", default="p4096")
    p.add_argument("--tag", default="")
    p.add_argument("--gdn", default="ours", choices=("ours", "nkilib", "both"))
    p.add_argument("--proj", default="compiler", choices=("fused", "compiler", "both"))
    p.add_argument("--rounds", type=int, default=2, help="both: 번갈아 재는 횟수")
    args = p.parse_args()
    if args.gdn == "both" and args.proj == "both":
        raise SystemExit("--gdn both and --proj both cannot be combined")
    if args.proj == "both":
        impls = [("proj_norm_impl", "fused"), ("proj_norm_impl", "compiler")]
    elif args.gdn == "both":
        impls = [("gdn_impl", "ours"), ("gdn_impl", "nkilib")]
    else:
        impls = [("gdn_impl", args.gdn)]
    buckets = [int(b) for b in args.buckets.split(",")]
    prompts = {r["id"]: r for r in json.loads((OUT / "prompts.json").read_text())["prompts"]}
    src = prompts[args.src_id]["ids"]
    t0 = time.time()
    cfg, state = qt.load_weights(MODEL / "text_encoder", torch.bfloat16)
    runner = tr.TeRunner(MODEL / "text_encoder", cfg=cfg, state=state, buckets=tuple(sorted(set(buckets))),
                         gdn="ours" if args.gdn == "both" else args.gdn, proj_norm=args.proj, cache_size=0)
    log(f"load {time.time() - t0:.1f}s (runner {runner.load_seconds:.1f}s), device weights "
        f"{runner.device_weight_bytes / 2 ** 30:.2f} GiB")
    res = {"env": {"visible_cores": os.environ.get("NEURON_RT_VISIBLE_CORES"),
                   "perf_lock": os.environ.get("NKIDNN_PERF_LOCK", ""), "time_utc":
                   time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "load_seconds": round(time.time() - t0, 1),
                   "gdn": args.gdn, "proj": args.proj},
           "rows": []}
    for b in buckets:
        ids = src[:b]
        L = len(ids)
        hw0 = hw()
        first, times = {}, {m: [] for m in impls}
        for m in impls:
            setattr(runner, *m)
            t1 = time.time()
            runner.forward(ids, bucket=b)
            first[m] = time.time() - t1
        for _ in range(args.rounds if len(impls) > 1 else 1):
            for m in impls:
                setattr(runner, *m)
                for _ in range(args.reps):
                    t1 = time.perf_counter()
                    runner.forward(ids, bucket=b)
                    times[m].append(time.perf_counter() - t1)
        hw1 = hw()
        for m in impls:
            setattr(runner, *m)
            row_for(res, runner, m[1], ids, b, L, first[m], times[m], hw0, hw1)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"time{args.tag}.json"
    path.write_text(json.dumps(res, indent=1))
    log(f"wrote {path}")


def row_for(res, runner, impl, ids, b, L, first, times, hw0, hw1):
    """부품마다 동기화한 분해 한 번을 더 재고, 결과 행을 res에 넣는다."""
    timing = {}
    t1 = time.perf_counter()
    runner.forward(ids, bucket=b, timing=timing)
    synced = time.perf_counter() - t1
    best = min(times)
    f = flops(L)
    row = {"L": L, "bucket": b, "impl": impl, "gdn": runner.gdn_impl, "proj_norm": runner.proj_norm_impl,
           "first_call_s": round(first, 2),
           "times_ms": [round(t * 1e3, 2) for t in times],
           "best_ms": round(best * 1e3, 2), "mean_ms": round(sum(times) / len(times) * 1e3, 2),
           "gflop": round(f / 1e9, 1), "util_best": f / best / PEAK, "weight_floor_ms": round(WEIGHT_FLOOR_S * 1e3, 1),
           "best_over_weight_floor": best / WEIGHT_FLOOR_S,
           "synced_total_ms": round(synced * 1e3, 2),
           "breakdown_ms": {k: round(v * 1e3, 2) for k, v in sorted(timing.items(), key=lambda kv: -kv[1])},
           "hw_before": hw0, "hw_after": hw1}
    res["rows"].append(row)
    log(f"[{impl}] L {L:>4} b{b:>4}: first {first:.1f}s | best {row['best_ms']:.1f} ms mean {row['mean_ms']:.1f} ms"
        f" | util {row['util_best'] * 100:.1f}% | weight floor x{row['best_over_weight_floor']:.2f}"
        f" | synced {row['synced_total_ms']:.1f} ms")
    for k, v in list(row["breakdown_ms"].items())[:14]:
        log(f"      {k:<40} {v:9.2f} ms")

if __name__ == "__main__":
    main()
