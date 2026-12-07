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
    args = p.parse_args()

    with open(os.path.join(HERE, args.set), encoding="utf-8") as f:
        entries = json.load(f)
    only = {s for s in args.only.split(",") if s}
    for e in entries:
        if only and e["name"] not in only:
            continue
        # 1024x1024가 아니면 폴더 이름에 크기를 붙인다(같은 프롬프트의 다른 크기와 섞이지 않게).
        size = "" if (args.width, args.height) == (1024, 1024) else f"_{args.width}x{args.height}"
        root = os.path.join(OUT, f"q_{e['name']}{size}")
        common = ["--out-root", root, "--prompt", e["prompt"], "--negative", e["negative"], "--seed", str(e["seed"]),
                  "--width", str(args.width), "--height", str(args.height)]
        if args.where == "gpu":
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
            print(f"== {e['name']} trn2 {args.devices}", flush=True)
            subprocess.run(cmd, cwd=COMFY, check=True)
    print("quality set done")


if __name__ == "__main__":
    main()
