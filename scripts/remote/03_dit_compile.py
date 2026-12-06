"""자체 DiT 구현을 torch.compile(backend="neuron")으로 통째로 컴파일해 기준선을 잰다. 인스턴스에서 실행한다.

    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/03_dit_compile.py --latent 128 --batch 1

"기본 스택이 주는 성능"의 기준선이다. 직접 짠 커널은 이 숫자와 비교한다.
먼저 같은 --latent/--batch로 02_dit_check.py --stage cpu 를 돌려 기준 출력을 만들어 둔다.
여기서 재는 시간은 호스트에서 본 호출 시간이다. 런타임이 읽은 NEFF가 --out 폴더에
남으므로, 디바이스 시간과 프로파일은 그 NEFF를 kbench.py로 재서 얻는다.
"""

import argparse
import glob
import json
import os
import sys
import time
import traceback

p = argparse.ArgumentParser()
p.add_argument("--latent", type=int, default=128)
p.add_argument("--batch", type=int, default=1)
p.add_argument("--iters", type=int, default=10)
p.add_argument("--mode", choices=["compile", "eager"], default="compile")
p.add_argument("--no-fullgraph", action="store_true")
p.add_argument("--out", default="")
args = p.parse_args()

OUT = os.path.expanduser("~/nkidnn/out")
MODEL = os.path.expanduser("~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")
tag = f"dit_{args.mode}_{args.latent}_b{args.batch}"
neff_dir = os.path.expanduser(args.out) if args.out else os.path.join(OUT, "art", tag)

# 런타임이 읽는 NEFF를 남기게 한다. torch_neuronx를 불러오기 전에 정해야 한다.
os.makedirs(neff_dir, exist_ok=True)
os.environ["NEURON_RT_INSPECT_ENABLE"] = "1"
os.environ["NEURON_RT_INSPECT_DEVICE_PROFILE"] = "1"
os.environ["NEURON_RT_INSPECT_OUTPUT_DIR"] = neff_dir

import torch  # noqa: E402
import torch_neuronx  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))
from nkidnn.models import cosmos_predict2 as cp2  # noqa: E402


def compare(out, ref):
    diff = out.float() - ref.float()
    return {"rel_l2": (diff.norm() / ref.float().norm()).item(), "max_abs": diff.abs().max().item()}


def main():
    ref = torch.load(os.path.join(OUT, f"ref_{args.latent}_b{args.batch}.pt"))
    result = {"mode": args.mode, "latent": args.latent, "batch": args.batch,
              "torch_neuronx": torch_neuronx.__version__, "neff_dir": neff_dir}

    model = cp2.build_model(cp2.strip_state_dict_prefix(load_file(MODEL)), dtype=torch.bfloat16).to("neuron")
    x = ref["x"].to("neuron", torch.bfloat16).contiguous()
    t = ref["t"].to("neuron").contiguous()
    ctx = ref["ctx"].to("neuron", torch.bfloat16).contiguous()

    fn = model
    if args.mode == "compile":
        fullgraph = not args.no_fullgraph
        result["fullgraph"] = fullgraph
        fn = torch.compile(model, backend="neuron", fullgraph=fullgraph, dynamic=False)

    with torch.inference_mode():
        t0 = time.time()
        try:
            out = fn(x, t, ctx)
            torch.neuron.synchronize()
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {str(exc)[:3000]}"
            print(json.dumps(result, indent=2))
            traceback.print_exc()
            raise SystemExit(1)
        result["first_call_s"] = round(time.time() - t0, 1)
        print(f"first call: {result['first_call_s']} s", flush=True)

        times = []
        for _ in range(args.iters):
            t0 = time.time()
            out = fn(x, t, ctx)
            torch.neuron.synchronize()
            times.append(round((time.time() - t0) * 1000, 1))
        out_cpu = out.float().cpu()

    result["call_ms_sorted"] = sorted(times)
    result["vs_fp32"] = compare(out_cpu, ref["out_fp32"])
    result["vs_cpu_bf16"] = compare(out_cpu, ref["out_cpu_bf16"])
    result["fallback_ops"] = sorted(str(op) for op in torch_neuronx.get_fallback_ops())
    neffs = glob.glob(os.path.join(neff_dir, "**", "*.neff"), recursive=True)
    result["neffs"] = sorted(((os.path.getsize(n), n) for n in neffs), reverse=True)[:6]
    print(json.dumps(result, indent=2))
    with open(os.path.join(OUT, f"{tag}.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
