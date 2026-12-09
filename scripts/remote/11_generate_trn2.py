"""Anima Base 이미지를 Trn2에서 생성해 CPU 기준 이미지와 비교한다. 인스턴스에서 실행한다.

    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/11_generate_trn2.py --mode compile

샘플러, 텍스트 인코더, VAE는 04_capture_reference.py와 똑같이 ComfyUI의 노드 함수를
CPU에서 쓴다. DiT만 우리 구현(nkidnn.models.cosmos_predict2)을 neuron 장치에서 BF16으로
돌린다. 그래서 기준 이미지와의 차이는 DiT의 계산 차이에서만 나온다.
먼저 04_capture_reference.py --stage all 로 기준 이미지와 latent를 만들어 둔다.
"""

import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch
import torch_neuronx  # noqa: F401
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("capture_reference", os.path.join(HERE, "04_capture_reference.py"))
ref04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref04)

# NKIDNN_SRC로 다른 사본을 쓸 수 있다(ComfyUI 노드 검증이 같은 트리의 실행기와 대조한다).
sys.path.insert(0, os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/src")))
from nkidnn.models import cosmos_predict2 as cp2  # noqa: E402

MODEL = os.path.join(ref04.MODELS, "diffusion_models", ref04.UNET_NAME)


def rel_l2(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm()).item()


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)


def load_png(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["compile", "eager"], default="compile")
    p.add_argument("--tag", default="")
    p.add_argument("--runner", action="store_true",
                   help="커널만으로 도는 실행기(KernelDiT)를 쓴다. 잔차 스트림이 특징 우선으로 유지된다")
    p.add_argument("--devices", default="neuron",
                   help="--runner가 쓸 장치 목록. 둘 이상이면 배치를 장치에 나눠 동시에 돌린다. "
                        "die가 다른 코어 둘은 NEURON_RT_VISIBLE_CORES=1-2 에서 neuron:0,neuron:1 이다")
    p.add_argument("--chain", choices=["none", "half", "block"], default="block",
                   help="--runner가 커널을 몇 개씩 한 NEFF로 묶어 부를지. block이면 블록 하나가 커널 하나다")
    p.add_argument("--no-fused-cross", action="store_true",
                   help="--runner의 크로스 어텐션 절반을 융합 커널 대신 세 커널(앞단·어텐션·뒷단)로 한다")
    p.add_argument("--no-compile-edges", action="store_true",
                   help="--runner의 블록 앞뒤 단계(임베딩·변조, 마지막 층)를 컴파일하지 않고 eager로 둔다")
    p.add_argument("--kernels", default="", help="NKI 커널로 바꿀 절반: mlp,self_attn,cross_attn")
    p.add_argument("--general-path", choices=["kernel", "stock"], default="kernel",
                   help="점수 상한이 넓은 블록의 어텐션을 커널 일반 경로로 할지 기준 구현으로 둘지")
    p.add_argument("--constants", choices=["block", "shared"], default="block",
                   help="어텐션 빠른 경로 상수를 블록별로 둘지 종류당 하나로 둘지")
    p.add_argument("--window", type=float, default=59.0, help="상수가 이 값을 넘는 블록은 일반 경로를 쓴다")
    p.add_argument("--check-attention", action="store_true",
                   help="빠른 경로의 softmax 분모 범위를 모든 호출에서 기록한다(상수의 여유 검증)")
    p.add_argument("--prompt", default=None, help="기본값은 기준 이미지의 프롬프트다. 바꾸면 기준 비교는 건너뛴다")
    p.add_argument("--negative", default=None)
    p.add_argument("--compare-reference", action="store_true",
                   help="--prompt를 바꿨어도 <out-root>/reference 의 기준과 비교한다(같은 프롬프트·seed로 만든 기준일 때)")
    p.add_argument("--images", type=int, default=1,
                   help="한 번에 뽑을 이미지 수. DiT 배치는 그 두 배다(CFG). 코어 넷에 통과를 하나씩 주려면 2")
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--width", type=int, default=0, help="0이면 --size")
    p.add_argument("--height", type=int, default=0, help="0이면 --size")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--cfg", type=float, default=4.5)
    p.add_argument("--sampler", default="euler")
    p.add_argument("--scheduler", default="simple")
    p.add_argument("--out-root", default=os.path.expanduser("~/nkidnn/out"))
    p.add_argument("--kernel-edges", action="store_true", help="--runner: 블록 앞뒤 단계도 커널로 한다(forward_cpu)")
    p.add_argument("--residual", choices=["bf16", "fp32"], default="bf16",
                   help="--runner: 잔차 스트림의 HBM dtype. fp32는 --kernel-edges와 같이 쓴다(KernelDiT(residual=...))")
    p.add_argument("--fp8-ffn", action="store_true", help="--runner: FFN 절반을 FP8 행렬곱 커널로 한다")
    p.add_argument("--fp8-importance", default="",
                   help="FP8Sim.save_importance 파일. 주면 그 중요도 순으로 모델의 특징 순서를 바꾼다(보호 특징이 앞에 온다)")
    p.add_argument("--fp8-rank-layers", default="mlp.layer1", help="잔차 특징의 순서를 정할 때 볼 층(접미사, 쉼표로 구분)")
    p.add_argument("--fp8-nprot1", type=int, default=0, help="FFN 첫 층에서 활성값을 보호할 잔차 특징 수(256의 배수)")
    p.add_argument("--fp8-center", action="store_true", help="직전 스텝의 토큰 평균을 빼고 반올림한다(평균의 몫은 CPU에서 계산)")
    args = p.parse_args()

    args.width = args.width or args.size
    args.height = args.height or args.size
    devices = args.devices.split(",")
    if len(devices) > 1 and not args.runner:
        p.error("--devices with more than one device needs --runner")
    runner_tag = "trn2_runner" + (f"_{len(devices)}core" if len(devices) > 1 else "")
    tag = args.tag or (runner_tag if args.runner else f"trn2_{args.mode}" + ("_kernels" if args.kernels else ""))
    out_dir = os.path.join(args.out_root, "trn2")
    ref_dir = os.path.join(args.out_root, "reference")
    os.makedirs(out_dir, exist_ok=True)

    nodes = ref04.import_comfy()
    times = {}
    call_ms = []
    with torch.inference_mode():
        # 샘플러가 쓰는 ComfyUI 모델 객체. 안의 DiT forward만 아래에서 바꿔 끼운다.
        (model,) = nodes.UNETLoader().load_unet(ref04.UNET_NAME, "default")
        (clip,) = nodes.CLIPLoader().load_clip(ref04.CLIP_NAME, "stable_diffusion")
        (vae,) = nodes.VAELoader().load_vae(ref04.VAE_NAME)
        prompt = ref04.PROMPT if args.prompt is None else args.prompt
        neg_prompt = ref04.NEGATIVE if args.negative is None else args.negative
        (positive,) = nodes.CLIPTextEncode().encode(clip, prompt)
        (negative,) = nodes.CLIPTextEncode().encode(clip, neg_prompt)
        (latent,) = nodes.EmptyLatentImage().generate(args.width, args.height, args.images)

        t0 = time.time()
        sd = cp2.strip_state_dict_prefix(load_file(MODEL))
        kernels = {}
        kv_cache = {}
        if args.runner:
            from nkidnn.models.multicore import ContextCache, MultiCoreDiT
            from nkidnn.models.runner import KernelDiT
            orders = (None, None)
            if args.fp8_importance:
                from nkidnn.quant.permute import orders_from_importance
                orders = orders_from_importance(
                    torch.load(os.path.expanduser(args.fp8_importance), weights_only=True),
                    residual_layers=args.fp8_rank_layers.split(",") if args.fp8_rank_layers else None)
            fp8_ffn = None
            if args.fp8_ffn:
                fp8_ffn = {"n_prot1": args.fp8_nprot1, "prot_mode": "x", "center": args.fp8_center}

            def make_runner():
                from nkidnn.quant.permute import apply_orders
                ref_model = apply_orders(cp2.build_model(sd, dtype=torch.bfloat16), *orders)
                return KernelDiT(ref_model, constants=args.constants, window=args.window, chain=args.chain,
                                 compile_edges=not args.no_compile_edges, fused_cross=not args.no_fused_cross,
                                 kernel_edges=args.kernel_edges, fp8_ffn=fp8_ffn, residual=args.residual)

            multi = MultiCoreDiT(make_runner, devices)
            contexts = ContextCache(multi)
            cross_paths = set()
            kernels = {"runner": True, "devices": devices, "chain": args.chain,
                       "fused_cross": not args.no_fused_cross,
                       "compile_edges": not args.no_compile_edges, "kernel_edges": args.kernel_edges,
                       "residual": args.residual,
                       "fp8_ffn": fp8_ffn, "fp8_permuted": bool(args.fp8_importance), **multi.runners[0].summary()}
        else:
            ours = cp2.build_model(sd, dtype=torch.bfloat16).to("neuron")
            if args.kernels:
                from nkidnn.models.kernelized import attach_kernels, kernel_summary
                ours = attach_kernels(ours, halves=tuple(args.kernels.split(",")), general_path=args.general_path,
                                      constants=args.constants, window=args.window, check=args.check_attention)
                kernels = {"halves": args.kernels, **kernel_summary(ours)}
            fn = ours
            if args.mode == "compile":
                fn = torch.compile(ours, backend="neuron", fullgraph=True, dynamic=False)
        times["build_s"] = round(time.time() - t0, 1)

        def trn2_forward(x, timesteps, context=None, **kwargs):
            t_call = time.time()
            if args.runner:
                # 크로스 어텐션의 K/V는 프롬프트에만 의존한다. context가 같으면 다시 만들지 않는다.
                out = multi(x, timesteps, contexts.get(context))
                cross_paths.add(getattr(multi.runners[multi.prefer[0]], "last_cross_path", None))
            else:
                xn = x.to("neuron", torch.bfloat16).contiguous()
                tn = timesteps.to("neuron", torch.float32).contiguous()
                out = fn(xn, tn, context.to("neuron", torch.bfloat16).contiguous()).float().cpu()
            call_ms.append(round((time.time() - t_call) * 1000, 1))
            return out

        model.model.diffusion_model.forward = trn2_forward

        t0 = time.time()
        (samples,) = nodes.KSampler().sample(model, args.seed, args.steps, args.cfg, args.sampler, args.scheduler,
                                             positive, negative, latent, denoise=1.0)
        times["sample_s"] = round(time.time() - t0, 1)
        t0 = time.time()
        (images,) = nodes.VAEDecode().decode(vae, samples)
        times["vae_decode_s"] = round(time.time() - t0, 1)

    all_samples = samples["samples"].detach().float().clone()
    final = all_samples[:1]          # 기준과 비교하는 것은 첫 이미지다(같은 seed의 첫 잡음)
    png = os.path.join(out_dir, f"anima_{tag}.png")
    how = f"kernel runner on {len(devices)} core(s)" if args.runner else args.mode
    settings = {"dit": f"nkidnn on neuron, bf16, {how}", "width": args.width, "height": args.height,
                "seed": args.seed, "steps": args.steps, "cfg": args.cfg, "sampler": args.sampler,
                "scheduler": args.scheduler}
    ref04.save_png(images[0], png, settings)
    for i in range(1, images.shape[0]):
        ref04.save_png(images[i], os.path.join(out_dir, f"anima_{tag}_{i}.png"), settings)
    torch.save({"samples": all_samples, "settings": settings}, os.path.join(out_dir, f"anima_{tag}_latent.pt"))

    if args.runner:
        # context shape이 둘 이상이면 샘플러가 조건·비조건을 한 배치로 묶지 못해 따로 부른 것이다.
        kernels["context_shapes"] = contexts.shapes
        kernels["context_builds"] = contexts.misses
        kernels["cross_paths"] = sorted(str(p) for p in cross_paths)
        # 이 프로세스가 만들어 둔 상태(타임스텝 변조, RoPE 표, 프롬프트 K/V)의 sha256. 같은 입력의 두 실행이 다른
        # latent를 냈을 때 달랐던 것이 이 상태인지 커널 실행인지 가른다.
        kernels["state_sha256"] = [{k: (f"{v['n']}:{v['sha256'][:16]}" if isinstance(v, dict) else v)
                                    for k, v in d.items()} for d in multi.state_hashes(contexts.entries())]
    result = {"tag": tag, "images": int(images.shape[0]), "settings": settings, "kernels": kernels, "times": times, "png": png,
              "dit_calls": len(call_ms), "dit_call_ms_first3": call_ms[:3],
              "dit_call_ms_steady_median": sorted(call_ms[3:])[len(call_ms[3:]) // 2] if len(call_ms) > 3 else None,
              "fallback_ops": sorted(str(op) for op in torch_neuronx.get_fallback_ops())}

    if args.kernels and args.check_attention and not args.runner:
        from nkidnn.models.kernelized import attention_margins
        result["attention_margins"] = attention_margins(ours)

    # 기준과 비교한다. 같은 프롬프트와 설정으로 만든 기준일 때만 의미가 있다.
    img = load_png(png)
    same_as_reference = (args.prompt is None and args.negative is None) or args.compare_reference
    result["prompt"] = {"positive": prompt, "negative": neg_prompt}
    for name in ("fp32", "bf16") if same_as_reference else ():
        lat_path = os.path.join(ref_dir, f"anima_{name}_latent.pt")
        png_path = os.path.join(ref_dir, f"anima_{name}.png")
        if os.path.exists(lat_path) and os.path.exists(png_path):
            ref_lat = torch.load(lat_path)["samples"]
            result[f"vs_cpu_{name}"] = {
                "latent_rel_l2": rel_l2(final, ref_lat),
                "png_psnr_db": round(psnr(img, load_png(png_path)), 2),
            }
    fp32_lat = os.path.join(ref_dir, "anima_fp32_latent.pt")
    bf16_lat = os.path.join(ref_dir, "anima_bf16_latent.pt")
    if same_as_reference and os.path.exists(fp32_lat) and os.path.exists(bf16_lat):
        result["band_cpu_bf16_vs_fp32"] = {
            "latent_rel_l2": rel_l2(torch.load(bf16_lat)["samples"], torch.load(fp32_lat)["samples"]),
            "png_psnr_db": round(psnr(load_png(os.path.join(ref_dir, "anima_bf16.png")),
                                      load_png(os.path.join(ref_dir, "anima_fp32.png"))), 2),
        }

    print(json.dumps(result, indent=2))
    with open(os.path.join(out_dir, f"anima_{tag}.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
