"""Anima Base DiT를 CPU와 Trn2에서 한 번씩 통과시켜 대조한다. 인스턴스에서 실행한다.

    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/02_dit_check.py --stage cpu
    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/02_dit_check.py --stage neuron

cpu 단계는 FP32 기준 출력과 CPU BF16 출력을 저장한다. neuron 단계는 같은 입력을
Trn2에서 eager 모드로 돌려 기준 출력과 비교한다. 입력은 고정 seed의 난수라서
연산 지원 여부와 수치 일치를 보는 용도이고, 화질 판정용이 아니다.
"""

import argparse
import inspect
import json
import os
import sys
import time

import torch

COMFY = os.path.expanduser("~/ComfyUI")
MODEL = os.path.expanduser("~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")
OUT = os.path.expanduser("~/nkidnn/out")


def build_dit(dtype, cuda=False):
    """ComfyUI의 Anima 클래스를 ModelPatcher 없이 직접 만들고 가중치를 싣는다."""
    sys.path.insert(0, COMFY)
    # ComfyUI는 --cpu 없이 뜨면 CUDA 장치를 찾다가 죽는다. 라이브러리로 쓸 때는
    # model_management를 불러오기 전에 같은 플래그를 직접 켠다. GPU 기준을 뽑을 때만 끈다.
    import comfy.cli_args
    comfy.cli_args.args.cpu = not cuda
    # CPU 모드의 기본 어텐션(sub-quadratic)은 장치의 남은 메모리를 CUDA 방식으로
    # 조회해서 neuron 장치에서 죽는다. PyTorch SDPA를 쓰게 한다.
    comfy.cli_args.args.use_pytorch_cross_attention = True
    import comfy.model_detection
    import comfy.ops
    import comfy.utils
    from comfy.ldm.anima.model import Anima
    from comfy.ldm.cosmos.predict2 import MiniTrainDIT

    sd = comfy.utils.load_torch_file(MODEL)
    prefix = comfy.model_detection.unet_prefix_from_state_dict(sd)
    if prefix:
        sd = comfy.utils.state_dict_prefix_replace(sd, {prefix: ""}, filter_keys=True)
    cfg = comfy.model_detection.detect_unet_config(sd, "")
    if not cfg or cfg.get("image_model") != "anima":
        raise SystemExit(f"unexpected model config: {cfg}; sample keys: {list(sd)[:5]}")

    allowed = set(inspect.signature(MiniTrainDIT.__init__).parameters)
    kwargs = {k: v for k, v in cfg.items() if k in allowed}
    dit = Anima(**kwargs, device="cpu", dtype=dtype, operations=comfy.ops.disable_weight_init)
    missing, unexpected = dit.load_state_dict(sd, strict=False)
    dit.eval()

    n_params = sum(p.numel() for p in dit.parameters())
    info = {
        "config": {k: v for k, v in cfg.items() if isinstance(v, (int, float, str, bool))},
        "params_billion": round(n_params / 1e9, 3),
        "num_blocks": len(dit.blocks),
        "missing_keys": len(missing),
        "unexpected_keys": len(unexpected),
        "weight_dtype_in_file": str(next(iter(sd.values())).dtype),
    }
    if missing or unexpected:
        info["missing_sample"] = list(missing)[:5]
        info["unexpected_sample"] = list(unexpected)[:5]
    return dit, info


def make_inputs(latent_hw, batch, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, 16, 1, latent_hw, latent_hw, generator=g)
    t = torch.full((batch,), 0.7)
    # LLM 어댑터 출력은 RMSNorm을 거치므로 토큰당 크기가 1 근처다.
    ctx = torch.randn(batch, 512, 1024, generator=g)
    return x, t, ctx


def compare(out, ref):
    out = out.float()
    ref = ref.float()
    diff = out - ref
    return {
        "rel_l2": (diff.norm() / ref.norm()).item(),
        "max_abs": diff.abs().max().item(),
        "ref_abs_mean": ref.abs().mean().item(),
        "cosine": torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item(),
        "finite": bool(torch.isfinite(out).all()),
    }


def stage_cpu(args, ref_path):
    x, t, ctx = make_inputs(args.latent, args.batch)
    dit, info = build_dit(torch.float32)
    print(json.dumps(info, indent=2))

    with torch.inference_mode():
        t0 = time.time()
        out32 = dit(x, t, ctx)
        dt32 = time.time() - t0
        print(f"cpu fp32 forward: {dt32:.1f} s, output {tuple(out32.shape)}")

        dit = dit.to(torch.bfloat16)
        t0 = time.time()
        out16 = dit(x.to(torch.bfloat16), t, ctx.to(torch.bfloat16))
        dt16 = time.time() - t0
        print(f"cpu bf16 forward: {dt16:.1f} s")

    result = {"cpu_bf16_vs_fp32": compare(out16, out32), "cpu_fp32_s": dt32, "cpu_bf16_s": dt16}
    print(json.dumps(result, indent=2))
    torch.save({"x": x, "t": t, "ctx": ctx, "out_fp32": out32, "out_cpu_bf16": out16.float(), "info": info}, ref_path)
    print("saved", ref_path)


def stage_gpu(args, ref_path):
    """CPU 단계가 만든 입력을 Nvidia GPU에서 FP32와 BF16으로 통과시킨다. GPU 기준 인스턴스에서 실행한다.

    ref_<latent>_b<batch>.pt 를 Trn2 인스턴스에서 가져다 둔다. 결과는 gpu_<latent>_b<batch>.pt 다.
    """
    ref = torch.load(ref_path)
    dit, info = build_dit(torch.float32, cuda=True)
    name = torch.cuda.get_device_name(0)
    print(f"torch {torch.__version__}, gpu {name}")
    x, t, ctx = ref["x"].cuda(), ref["t"].cuda(), ref["ctx"].cuda()

    def timed(fn):
        fn()                                   # 예열
        torch.cuda.synchronize()
        times = []
        out = None
        for _ in range(args.repeats):
            t0 = time.time()
            out = fn()
            torch.cuda.synchronize()
            times.append(round((time.time() - t0) * 1000, 1))
        return out.float().cpu(), sorted(times)

    with torch.inference_mode():
        dit = dit.cuda()
        out32, ms32 = timed(lambda: dit(x, t, ctx))
        dit = dit.to(torch.bfloat16)
        xb, cb = x.to(torch.bfloat16), ctx.to(torch.bfloat16)
        out16, ms16 = timed(lambda: dit(xb, t, cb))

    result = {
        "gpu": name, "torch": str(torch.__version__), "latent": args.latent, "batch": args.batch,
        "gpu_fp32_vs_cpu_fp32": compare(out32, ref["out_fp32"]),
        "gpu_bf16_vs_gpu_fp32": compare(out16, out32),
        "gpu_bf16_vs_cpu_fp32": compare(out16, ref["out_fp32"]),
        "gpu_bf16_vs_cpu_bf16": compare(out16, ref["out_cpu_bf16"]),
        "cpu_bf16_vs_cpu_fp32": compare(ref["out_cpu_bf16"], ref["out_fp32"]),
        "gpu_fp32_forward_ms": ms32, "gpu_bf16_forward_ms": ms16,
    }
    print(json.dumps(result, indent=2))
    torch.save({"out_gpu_fp32": out32, "out_gpu_bf16": out16, "gpu": name, "torch": str(torch.__version__)},
               os.path.join(OUT, f"gpu_{args.latent}_b{args.batch}.pt"))
    with open(os.path.join(OUT, f"gpu_{args.latent}_b{args.batch}.json"), "w") as f:
        json.dump(result, f, indent=2)


def stage_neuron(args, ref_path):
    import torch_neuronx

    ref = torch.load(ref_path)
    print(f"torch {torch.__version__}, torch-neuronx {torch_neuronx.__version__}, "
          f"neuron devices {torch.neuron.device_count()}")
    print("fallback-related helpers:", [n for n in dir(torch_neuronx) if "fallback" in n.lower()])

    dit, info = build_dit(torch.bfloat16)
    t0 = time.time()
    dit = dit.to("neuron")
    print(f"moved weights to neuron: {time.time() - t0:.1f} s")

    x = ref["x"].to("neuron", torch.bfloat16)
    t = ref["t"].to("neuron")
    ctx = ref["ctx"].to("neuron", torch.bfloat16)

    times = []
    out = None
    with torch.inference_mode():
        for i in range(args.repeats):
            t0 = time.time()
            out = dit(x, t, ctx).float().cpu()
            times.append(time.time() - t0)
            print(f"neuron eager forward #{i}: {times[-1]:.1f} s")

    result = {
        "neuron_bf16_vs_fp32": compare(out, ref["out_fp32"]),
        "neuron_bf16_vs_cpu_bf16": compare(out, ref["out_cpu_bf16"]),
        "forward_s": times,
    }
    try:
        result["fallback_ops"] = sorted(str(op) for op in torch_neuronx.get_fallback_ops())
    except Exception as exc:
        result["fallback_ops_error"] = f"{type(exc).__name__}: {exc}"
    print(json.dumps(result, indent=2))
    with open(os.path.join(OUT, f"neuron_eager_{args.latent}_b{args.batch}.json"), "w") as f:
        json.dump(result, f, indent=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["cpu", "neuron", "gpu"], required=True)
    p.add_argument("--latent", type=int, default=64, help="latent 한 변 길이. 64는 512x512 이미지, 128은 1024x1024")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--repeats", type=int, default=2)
    args = p.parse_args()

    os.makedirs(OUT, exist_ok=True)
    ref_path = os.path.join(OUT, f"ref_{args.latent}_b{args.batch}.pt")
    if args.stage == "cpu":
        stage_cpu(args, ref_path)
    elif args.stage == "gpu":
        stage_gpu(args, ref_path)
    else:
        stage_neuron(args, ref_path)


if __name__ == "__main__":
    main()
