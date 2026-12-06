"""Anima Base DiT를 torch.compile(backend="neuron")으로 통째로 컴파일해 본다. 인스턴스에서 실행한다.

    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/03_dit_compile.py --latent 128 --batch 1

먼저 같은 --latent/--batch로 02_dit_check.py --stage cpu 를 돌려 기준 출력을 만들어 둔다.
여기서 재는 시간은 호스트에서 본 호출 시간이다. 디바이스 실행 시간과 엔진 활용률은
Neuron Explorer 프로파일로 따로 잰다.
"""

import argparse
import importlib.util
import json
import os
import time
import traceback

import torch

OUT = os.path.expanduser("~/nkidnn/out")

_spec = importlib.util.spec_from_file_location(
    "dit_check", os.path.join(os.path.dirname(os.path.abspath(__file__)), "02_dit_check.py"))
dit_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dit_check)


class DitCore(torch.nn.Module):
    """ComfyUI의 패치용 래퍼(WrapperExecutor)를 건너뛰고 DiT 본체만 부른다."""

    def __init__(self, dit):
        super().__init__()
        self.dit = dit

    def forward(self, x, t, ctx):
        return self.dit._forward(x, t, ctx)


def sync():
    fn = getattr(torch.neuron, "synchronize", None)
    if fn is not None:
        fn()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--latent", type=int, default=128)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--no-fullgraph", action="store_true")
    args = p.parse_args()

    import torch_neuronx

    ref_path = os.path.join(OUT, f"ref_{args.latent}_b{args.batch}.pt")
    ref = torch.load(ref_path)
    result = {"latent": args.latent, "batch": args.batch,
              "torch_neuronx": torch_neuronx.__version__}

    dit, info = dit_check.build_dit(torch.bfloat16)
    core = DitCore(dit).to("neuron")
    x = ref["x"].to("neuron", torch.bfloat16).contiguous()
    t = ref["t"].to("neuron").contiguous()
    ctx = ref["ctx"].to("neuron", torch.bfloat16).contiguous()

    fullgraph = not args.no_fullgraph
    compiled = torch.compile(core, backend="neuron", fullgraph=fullgraph, dynamic=False)
    result["fullgraph"] = fullgraph

    with torch.inference_mode():
        t0 = time.time()
        try:
            out = compiled(x, t, ctx)
            sync()
        except Exception as exc:
            result["compile_error"] = f"{type(exc).__name__}: {str(exc)[:3000]}"
            print(json.dumps(result, indent=2))
            traceback.print_exc()
            raise SystemExit(1)
        result["first_call_s"] = round(time.time() - t0, 1)
        print(f"first call (compile + run): {result['first_call_s']} s", flush=True)

        times = []
        for _ in range(args.iters):
            t0 = time.time()
            out = compiled(x, t, ctx)
            sync()
            times.append(time.time() - t0)
        out_cpu = out.float().cpu()

    times_ms = sorted(round(v * 1000, 1) for v in times)
    result["call_ms_sorted"] = times_ms
    result["call_ms_median"] = times_ms[len(times_ms) // 2]
    result["vs_fp32"] = dit_check.compare(out_cpu, ref["out_fp32"])
    result["vs_cpu_bf16"] = dit_check.compare(out_cpu, ref["out_cpu_bf16"])
    try:
        result["fallback_ops"] = sorted(str(op) for op in torch_neuronx.get_fallback_ops())
    except Exception as exc:
        result["fallback_ops_error"] = f"{type(exc).__name__}: {exc}"

    print(json.dumps(result, indent=2))
    with open(os.path.join(OUT, f"neuron_compiled_{args.latent}_b{args.batch}.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
