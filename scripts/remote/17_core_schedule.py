"""정해진 시간 구간에만 DiT 통과를 반복하고 호출마다 시각과 시간을 기록한다. 인스턴스에서 실행한다.

17_core_schedule.sh가 논리 코어마다 이 스크립트를 하나씩 띄운다. 코어 조합(혼자, 둘, 넷)에 따라
호출 시간이 어떻게 달라지는지, 그때 칩의 전력·스로틀 값이 어떤지를 같은 시간축에서 보려는 것이다.
여기서 재는 시간은 호스트 시간이다.
"""

import argparse
import json
import os
import sys
import time

import torch
import torch_neuronx  # noqa: F401
from safetensors.torch import load_file

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))
from nkidnn.models import cosmos_predict2 as cp2  # noqa: E402
from nkidnn.models.runner import KernelDiT  # noqa: E402

OUT = os.path.expanduser("~/nkidnn/out")
MODEL = os.path.expanduser("~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--core", type=int, required=True, help="기록 파일 이름에만 쓴다. 코어 지정은 NEURON_RT_VISIBLE_CORES로 한다")
    p.add_argument("--t0", type=float, required=True, help="기준 시각(epoch 초)")
    p.add_argument("--windows", required=True, help="t0 기준 실행 구간. 예: 0-20,60-100")
    p.add_argument("--latent", type=int, default=128)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--out-dir", default=os.path.join(OUT, "sched"))
    args = p.parse_args()

    windows = [tuple(float(v) for v in w.split("-")) for w in args.windows.split(",")]
    ref = torch.load(os.path.join(OUT, f"ref_{args.latent}_b{args.batch}.pt"))
    sd = cp2.strip_state_dict_prefix(load_file(MODEL))
    bf = torch.bfloat16
    path = os.path.join(args.out_dir, f"core{args.core}.jsonl")

    with torch.inference_mode(), open(path, "w") as f:
        runner = KernelDiT(cp2.build_model(sd, dtype=bf)).to("neuron")
        x = ref["x"].to("neuron", bf).contiguous()
        t = ref["t"].to("neuron").contiguous()
        kv = runner.prepare_context(ref["ctx"].to("neuron", bf).contiguous())

        def call():
            s = time.time()
            runner(x, t, context_kv=kv)
            torch.neuron.synchronize()
            return s, time.time()

        for _ in range(3):                      # 커널 적재와 예열
            call()
        f.write(json.dumps({"ready": round(time.time() - args.t0, 2)}) + "\n")
        f.flush()

        for a, b in windows:
            while time.time() < args.t0 + a:
                time.sleep(0.002)
            while time.time() < args.t0 + b:
                s, e = call()
                f.write(json.dumps({"t": round(e - args.t0, 4), "ms": round((e - s) * 1000, 2)}) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
