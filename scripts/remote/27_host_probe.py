"""이 인스턴스(호스트)에서 논리 코어마다의 지속 속도와 온도 여유를 잰다. Trn2 인스턴스에서 실행한다.

    NEURON_RT_VISIBLE_CORES=0-3 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/27_host_probe.py

스로틀은 die 전력 한도와 온도 한도 둘로 걸리고, 온도 여유는 호스트와 코어 위치에 따라 다르다.
인스턴스를 새로 띄우거나 껐다 켜면 호스트가 바뀔 수 있으므로, 같은 측정을 여러 인스턴스에서 돌려
차이를 본다. ComfyUI 없이 커널 실행기와 난수 입력만 쓴다(1024x1024, 최종 구성).

  1. 장치(논리 코어)마다 혼자 seconds 동안 통과를 반복: 처음 속도, 지속 속도, 물리 코어, die, 온도
  2. die가 다른 가장 빠른 둘을 골라 CFG 한 쌍(배치 2)을 pair_seconds 동안 반복: 지속 스텝 시간
"""

import argparse
import hashlib
import json
import os
import statistics
import sys
import time

import torch
import torch_neuronx
from safetensors.torch import load_file

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))
from nkidnn.models import cosmos_predict2 as cp2  # noqa: E402
from nkidnn.models.multicore import MultiCoreDiT, _chip_temps  # noqa: E402
from nkidnn.models.runner import KernelDiT  # noqa: E402

MODEL = os.path.expanduser("~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")
SYS = "/sys/devices/virtual/neuron_device/neuron0"


def host_tag():
    """같은 칩인지 구분하는 짧은 표식(일련번호의 해시). 일련번호 자체는 남기지 않는다."""
    try:
        with open(f"{SYS}/info/serial_number") as f:
            serial = f.read().strip()
        return hashlib.sha256(serial.encode()).hexdigest()[:8] if serial else None
    except OSError:
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=12.0)
    p.add_argument("--rest", type=float, default=6.0)
    p.add_argument("--pair-seconds", type=float, default=25.0)
    p.add_argument("--latent", type=int, default=128)
    p.add_argument("--tag", default="host")
    args = p.parse_args()

    devices = [f"neuron:{i}" for i in range(torch.neuron.device_count())]
    sd = cp2.strip_state_dict_prefix(load_file(MODEL))
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 16, 1, args.latent, args.latent, generator=g)
    t = torch.full((2,), 0.7)
    ctx = torch.randn(2, 512, 1024, generator=g)
    result = {"tag": args.tag, "chip": host_tag(), "devices": devices, "idle_temp": _chip_temps()}

    with torch.inference_mode():
        t0 = time.time()
        multi = MultiCoreDiT(lambda: KernelDiT(cp2.build_model(sd, dtype=torch.bfloat16), chain="block",
                                               compile_edges=True, fused_cross=True), devices)
        result["load_s"] = round(time.time() - t0, 1)
        t0 = time.time()
        result["calibration"] = multi.calibrate(x[:1], t[:1], ctx[:1], seconds=args.seconds, rest=args.rest)
        result["calibration_s"] = round(time.time() - t0, 1)
        print(json.dumps(result["calibration"]), flush=True)

        if len(devices) >= 2:
            result["selected"] = multi.select(2)
            kv = multi.prepare_context(ctx)
            times = []
            multi(x, t, kv)
            t_end = time.time() + args.pair_seconds
            while time.time() < t_end:
                t1 = time.perf_counter()
                multi(x, t, kv)
                times.append((time.perf_counter() - t1) * 1000)
            tail = times[len(times) // 2:]
            result["pair"] = {"first_ms": round(min(times[:5]), 1), "sustained_ms": round(statistics.median(tail), 1),
                              "worst_ms": round(max(tail), 1), "steps": len(times), "temp": _chip_temps()}

    result["fallback_ops"] = sorted(str(op) for op in torch_neuronx.get_fallback_ops())
    print(json.dumps(result, indent=2))
    with open(os.path.expanduser(f"~/nkidnn/out/host_probe_{args.tag}.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
