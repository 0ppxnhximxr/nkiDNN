"""화질 비교용 프롬프트 묶음(quality_set.json)을 GPU 또는 Trn2에서 차례로 생성한다.

    GPU 인스턴스:  cd ~/ComfyUI && ~/venvs/anima/bin/python ~/nkidnn/remote/23_quality_set.py --where gpu
    Trn2 인스턴스: NEURON_RT_VISIBLE_CORES=2 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/23_quality_set.py --where trn2

묶음의 항목마다 ~/nkidnn/out/q_<이름>/ 아래에 쓴다. GPU는 reference/(FP32, BF16),
Trn2는 trn2/(커널 실행기)다. GPU 쪽 reference/ 폴더를 Trn2 인스턴스의 같은 자리에 가져다 두고
22_compare_gpu.py 로 비교한다. 프롬프트를 셸 따옴표 없이 넘기려고 파이썬에서 직접 실행한다.
"""

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
COMFY = os.path.expanduser("~/ComfyUI")
OUT = os.path.expanduser("~/nkidnn/out")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--where", choices=["gpu", "trn2"], required=True)
    p.add_argument("--only", default="", help="쉼표로 구분한 항목 이름. 비우면 전부")
    p.add_argument("--devices", default="neuron", help="trn2: 실행기가 쓸 장치 목록")
    p.add_argument("--tag", default="", help="trn2: 결과 이름. 비우면 11_generate_trn2.py의 기본값")
    p.add_argument("--set", default="quality_set.json", help="프롬프트 묶음 파일(이 스크립트와 같은 폴더)")
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--fp8", default="",
                   help="gpu: FP8 모의 구성. '이름=묶음,묶음;이름=...' (예: 'linear=ffn,sproj,cproj;ffn=ffn'). "
                        "주면 FP32/BF16 기준은 다시 만들지 않고 이 구성들만 만든다")
    p.add_argument("--fp8-opts", default="{}", help="gpu: FP8Sim.apply에 넘길 나머지 인자(JSON)")
    p.add_argument("--fp8-collect", default="", help="gpu: 특징 중요도를 저장할 파일(04_capture_reference.py로 넘긴다)")
    p.add_argument("--residual-fp32", action="store_true",
                   help="gpu: 잔차 스트림만 FP32로 둔다. --fp8의 묶음을 비워 '이름='으로 주면 FP8 없이 이것만 건다")
    p.add_argument("--fp8-steps", default="", help="gpu: a:b. 이 구간의 스텝만 FP8로 돌린다(04_capture_reference.py로 넘긴다)")
    p.add_argument("--gram", default="",
                   help="gpu: 선형층 입력의 XᵀX를 이 파일에 쌓는다(GPTQ 보정용). 항목마다 BF16 실행 하나만 돌고 "
                        "결과는 gram_<이름>/ 아래에 둔다(q_<이름>/의 기준을 건드리지 않는다)")
    p.add_argument("--gram-every", type=int, default=3)
    p.add_argument("--extra", default="", help="trn2: 11_generate_trn2.py에 그대로 덧붙일 인자(따옴표로 묶은 한 문자열)")
    args = p.parse_args()

    with open(os.path.join(HERE, args.set), encoding="utf-8") as f:
        entries = json.load(f)
    only = {s for s in args.only.split(",") if s}
    for e in entries:
        if only and e["name"] not in only:
            continue
        # 1024x1024가 아니면 폴더 이름에 크기를 붙인다(같은 프롬프트의 다른 크기와 섞이지 않게).
        size = "" if (args.width, args.height) == (1024, 1024) else f"_{args.width}x{args.height}"
        root = os.path.join(OUT, f"{'gram' if args.gram else 'q'}_{e['name']}{size}")
        common = ["--out-root", root, "--prompt", e["prompt"], "--negative", e["negative"], "--seed", str(e["seed"]),
                  "--width", str(args.width), "--height", str(args.height)]
        if args.where == "gpu" and args.gram:
            cmd = [sys.executable, os.path.join(HERE, "04_capture_reference.py"), "--device", "cuda",
                   "--stage", "bf16", "--no-capture", "--gram", args.gram, "--gram-every", str(args.gram_every)] + common
            print(f"== {e['name']} gpu bf16 + gram", flush=True)
            subprocess.run(cmd, cwd=COMFY, check=True)
        elif args.where == "gpu" and args.fp8:
            # FP8 모의: BF16 실행에서 고른 행렬곱의 입력만 FP8 격자로 반올림한다. 묶음 구성마다 한 번.
            for spec in args.fp8.split(";"):
                name, _, sets = spec.partition("=")
                cmd = [sys.executable, os.path.join(HERE, "04_capture_reference.py"), "--device", "cuda",
                       "--stage", "bf16", "--no-capture", "--fp8-name", name, "--fp8-opts", args.fp8_opts] + common
                if sets:
                    cmd += ["--fp8", sets]
                if args.residual_fp32:
                    cmd += ["--residual-fp32"]
                if args.fp8_collect:
                    cmd += ["--fp8-collect", args.fp8_collect]
                if args.fp8_steps:
                    cmd += ["--fp8-steps", args.fp8_steps]
                print(f"== {e['name']} gpu bf16 + fp8 {name} ({sets})", flush=True)
                subprocess.run(cmd, cwd=COMFY, check=True)
        elif args.where == "gpu":
            for stage in ("fp32", "bf16"):
                cmd = [sys.executable, os.path.join(HERE, "04_capture_reference.py"), "--device", "cuda",
                       "--stage", stage, "--no-capture"] + common
                print(f"== {e['name']} gpu {stage}", flush=True)
                subprocess.run(cmd, cwd=COMFY, check=True)
        else:
            cmd = [sys.executable, os.path.join(HERE, "11_generate_trn2.py"), "--mode", "eager", "--runner",
                   "--devices", args.devices] + common
            if args.tag:
                cmd += ["--tag", args.tag]
            if args.extra:
                import shlex
                cmd += shlex.split(args.extra)
            print(f"== {e['name']} trn2 {args.devices}", flush=True)
            subprocess.run(cmd, cwd=COMFY, check=True)
    print("quality set done")


if __name__ == "__main__":
    main()
