"""gemm_fm 변형 하나를 칩에서 검증하고, 디바이스 시간과 프로파일을 한 번에 뽑는다.

    NEURON_RT_VISIBLE_CORES=2 NEURON_LOGICAL_NC_CONFIG=2 bash ~/nkidnn/remote/run.sh \
        ~/nkidnn/remote/gemm_run.py --tag v1 --opt tb=1024 --opt gm=2 --profile

1) 06_gemm_check.py --mode device 로 NumPy 기준값과 대조한다(산출물: ~/nkidnn/out/art/<tag>/).
2) 통과하면 kbench.py로 디바이스 시간(nrtpy device 모드, --iters 회 중 최소/평균)을 잰다.
3) --profile 이면 트레이스를 떠서 gemm_prof.py 요약을 덧붙인다.
명령줄에 작은따옴표를 쓰지 않게 튜닝 인자는 --opt 키=값으로 받는다.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_opt(s):
    k, v = s.split("=", 1)
    if "," in v:
        return k, tuple(int(a) for a in v.split(",") if a)
    for cast in (int, float):
        try:
            return k, cast(v)
        except ValueError:
            pass
    if v in ("True", "False"):
        return k, v == "True"
    return k, v


def last_json(text):
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                pass
    start = text.find("{")
    return json.loads(text[start:]) if start >= 0 else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--d-in", type=int, default=2048)
    p.add_argument("--d-out", type=int, default=2048)
    p.add_argument("--tokens", type=int, default=4096)
    p.add_argument("--bias", action="store_true")
    p.add_argument("--opt", action="append", default=[])
    p.add_argument("--skip-k", type=int, default=-1)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--no-bench", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--cc", default="none", help="06_gemm_check.py --cc (CompileConfig 변형)")
    args = p.parse_args()

    opts = dict(parse_opt(s) for s in args.opt)
    art = os.path.expanduser(f"~/nkidnn/out/art/{args.tag}")
    if os.path.exists(art):
        shutil.rmtree(art)
    os.makedirs(art)
    env = dict(os.environ, NKI_ARTIFACTS_DIR=art)
    cmd = [sys.executable, os.path.join(HERE, "06_gemm_check.py"), "--mode", "device",
           "--d-in", str(args.d_in), "--d-out", str(args.d_out), "--tokens", str(args.tokens),
           "--opts", json.dumps(opts), "--skip-k", str(args.skip_k), "--cc", args.cc]
    if args.bias:
        cmd.append("--bias")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    chk = last_json(proc.stdout)
    result = {"tag": args.tag, "check": chk}
    if chk is None:
        result["check_error"] = (proc.stdout + proc.stderr)[-3000:]
        print(json.dumps(result, indent=1))
        sys.exit(2)

    if chk.get("pass") and not args.no_bench:
        lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
        bcmd = [sys.executable, os.path.join(HERE, "kbench.py"), os.path.join(art, "kernel.neff"),
                "--gflop", str(chk["gflop"]), "--cores", str(lnc), "--iters", str(args.iters)]
        if args.profile:
            bcmd += ["--profile", "--all-metrics"]
        bproc = subprocess.run(bcmd, capture_output=True, text=True)
        bench = last_json(bproc.stdout) if bproc.stdout.strip() else None
        if bench is None:
            result["bench_error"] = (bproc.stdout + bproc.stderr)[-3000:]
        else:
            prof = bench.pop("profile", {}) or {}
            keep = {}
            for k, v in prof.items():
                kl = k.lower()
                if any(w in kl for w in ("mfu_estimated", "tensor_engine_active_time_percent", "throttle_avg_util",
                                         "dma_active_time_percent", "software_dynamic_dma_packet_count",
                                         "hardware_dynamic_dma_packet_count", "static_dma_packet_count",
                                         "total_time", "gpsimd_engine_active_time_percent",
                                         "throttle_activity_1_active_time")):
                    keep[k.split(".")[-1]] = v
            bench["profile"] = keep
            result["bench"] = bench
        if args.profile and os.path.exists(os.path.join(art, "profile.ntff")):
            pproc = subprocess.run([sys.executable, os.path.join(HERE, "gemm_prof.py"), art, args.tag],
                                   capture_output=True, text=True)
            try:
                result["prof"] = json.loads(pproc.stdout[pproc.stdout.find("{"):])
            except Exception:
                result["prof_error"] = (pproc.stdout + pproc.stderr)[-2000:]
    print(json.dumps(result, indent=1))
    sys.exit(0 if chk.get("pass") else 1)


if __name__ == "__main__":
    main()
