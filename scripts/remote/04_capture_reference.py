"""ComfyUI로 Anima Base 이미지를 CPU에서 생성해 화질 기준과 커널 테스트 벡터를 만든다. 인스턴스에서 실행한다.

    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/04_capture_reference.py --stage fp32
    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/04_capture_reference.py --stage bf16
    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/04_capture_reference.py --stage summary

fp32 단계: DiT를 FP32로 두고 이미지를 만든다(기준). 지정한 스텝에서 DiT 호출의
입출력을, block-step에서는 블록 내부 텐서까지 hook으로 떠서 capture/에 저장한다.
bf16 단계: 같은 설정으로 DiT만 BF16 가중치·BF16 연산으로 바꿔 다시 만든다.
GPU(Ampere 이상)에서 ComfyUI가 BF16으로 돌리는 경로의 대용이다.
summary 단계: 두 결과의 latent 상대 L2, PNG PSNR, 캡처 텐서 통계를 출력한다.

로더·텍스트 인코딩·샘플러·VAE 디코드는 모두 ComfyUI 노드 함수를 그대로 호출한다.
공식 워크플로(Hugging Face circlestone-labs/Anima의 example.png에 내장)는
UNETLoader(default), CLIPLoader(type stable_diffusion), VAELoader, EmptyLatentImage,
KSampler(scheduler simple)이고 shift 3.0은 ComfyUI 모델 정의(sampling_settings)에서 온다.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

COMFY = os.path.expanduser("~/ComfyUI")
MODELS = os.path.expanduser("~/models/anima/split_files")
UNET_NAME = "anima-base-v1.0.safetensors"
CLIP_NAME = "qwen_3_06b_base.safetensors"
VAE_NAME = "qwen_image_vae.safetensors"

PROMPT = ("masterpiece, best quality, score_7, safe, 1girl, solo, long silver hair, blue eyes, white dress, "
          "standing in a flower field, wind, blue sky, clouds, looking at viewer, smile")
NEGATIVE = ("worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, "
            "chromatic aberration")


def log(msg):
    print(msg, flush=True)


DEVICE = "cpu"   # main()이 --device로 바꾼다. "cuda"면 DiT만 GPU에서 돌린다.


def import_comfy():
    """ComfyUI를 라이브러리로 불러온다. 플래그는 model_management import 전에 켜야 한다."""
    sys.path.insert(0, COMFY)
    import comfy.cli_args
    if DEVICE == "cpu":
        comfy.cli_args.args.cpu = True
    else:
        # GPU 기준: DiT만 GPU에 두고 VAE는 CPU(FP32)에 둔다. 텍스트 인코더도 CPU에 싣는다(run 참고).
        # 그러면 CPU 기준과 조건·복호가 같아서 차이가 DiT 계산에서만 나온다.
        comfy.cli_args.args.cpu_vae = True
    comfy.cli_args.args.use_pytorch_cross_attention = True
    import logging
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s", force=True)

    import folder_paths
    folder_paths.add_model_folder_path("diffusion_models", os.path.join(MODELS, "diffusion_models"))
    folder_paths.add_model_folder_path("text_encoders", os.path.join(MODELS, "text_encoders"))
    folder_paths.add_model_folder_path("vae", os.path.join(MODELS, "vae"))
    import comfy.model_management
    import comfy.sd
    import comfy.utils
    import nodes
    # tqdm 대신 hook에서 호출별 시간을 찍는다.
    comfy.utils.PROGRESS_BAR_ENABLED = False
    return nodes


def load_unet(nodes, precision):
    import comfy.model_management as mm
    import comfy.sd
    import folder_paths

    if DEVICE != "cpu":
        # GPU에서는 기본 dtype이 장치에 따라 달라지므로 둘 다 명시해서 싣는다.
        want_dtype = torch.float32 if precision == "fp32" else torch.bfloat16
        path = folder_paths.get_full_path_or_raise("diffusion_models", UNET_NAME)
        model = comfy.sd.load_diffusion_model(path, model_options={"dtype": want_dtype})
    elif precision == "fp32":
        # 공식 워크플로와 같은 UNETLoader(weight_dtype default). CPU에서는 FP32로 잡힌다.
        (model,) = nodes.UNETLoader().load_unet(UNET_NAME, "default")
    else:
        # UNETLoader에는 bf16 선택지가 없다. --bf16-unet과 같은 dtype override로 싣는다.
        # CPU에서는 ComfyUI가 bf16 미지원으로 보고 FP32 manual cast를 거는데, 그러면
        # 가중치만 bf16이고 연산은 FP32가 된다. GPU처럼 bf16으로 연산하도록 manual cast를 끈다.
        orig = mm.unet_manual_cast

        def no_cast_for_bf16(weight_dtype, *a, **k):
            if weight_dtype == torch.bfloat16:
                return None
            return orig(weight_dtype, *a, **k)

        mm.unet_manual_cast = no_cast_for_bf16
        try:
            path = folder_paths.get_full_path_or_raise("diffusion_models", UNET_NAME)
            model = comfy.sd.load_diffusion_model(path, model_options={"dtype": torch.bfloat16})
        finally:
            mm.unet_manual_cast = orig

    bm = model.model
    info = {
        "weight_dtype": str(bm.get_dtype()),
        "inference_dtype": str(bm.get_dtype_inference()),
        "manual_cast_dtype": str(bm.manual_cast_dtype),
        "model_sampling": type(bm.model_sampling).__name__,
        "shift": float(getattr(bm.model_sampling, "shift", float("nan"))),
        "multiplier": float(getattr(bm.model_sampling, "multiplier", float("nan"))),
        "latent_format": type(bm.latent_format).__name__,
        "num_blocks": len(bm.diffusion_model.blocks),
        "load_device": str(model.load_device),
        "device_name": torch.cuda.get_device_name(0) if DEVICE != "cpu" else "cpu",
    }
    want = torch.float32 if precision == "fp32" else torch.bfloat16
    if bm.get_dtype_inference() != want or bm.manual_cast_dtype is not None:
        raise SystemExit(f"unexpected dtype setup for {precision}: {info}")
    return model, info


# ---------------------------------------------------------------- 통계

def tensor_stats(t, channel_top=0):
    a = t.detach().float().abs().flatten()
    n = a.numel()
    k = min(n, max(1, math.ceil(0.999 * n)))
    s = {
        "abs_mean": a.mean().item(),
        "abs_max": a.max().item(),
        "p999_abs": a.kthvalue(k).values.item(),
        "rms": a.square().mean().sqrt().item(),
        "finite": bool(torch.isfinite(t).all()),
    }
    if channel_top:
        # 잔차 스트림의 큰 값이 특정 채널에 몰리는지 본다.
        cmax = t.detach().float().abs().reshape(-1, t.shape[-1]).amax(0)
        v, i = cmax.topk(channel_top)
        s["top_channels"] = [[int(c), round(float(x), 3)] for c, x in zip(i, v)]
        s["median_channel_absmax"] = cmax.median().item()
    return s


def describe(obj):
    if torch.is_tensor(obj):
        return f"{tuple(obj.shape)} {str(obj.dtype).replace('torch.', '')}"
    return repr(obj)[:80]


def summarize_options(to):
    out = {}
    for k, v in to.items():
        if torch.is_tensor(v):
            out[k] = v.detach().float().cpu().tolist() if v.numel() <= 64 else describe(v)
        elif isinstance(v, (int, float, str, bool)) or v is None:
            out[k] = v
        elif isinstance(v, (list, tuple)) and all(isinstance(x, (int, float, str, bool)) for x in v):
            out[k] = list(v)
        elif isinstance(v, (list, tuple)):
            out[k] = [str(x) for x in v]
        else:
            out[k] = type(v).__name__
    return out


# ---------------------------------------------------------------- hook

class Capture:
    """DiT(Anima 모듈)에 hook을 걸어 호출 기록과 캡처 텐서를 모은다."""

    def __init__(self, tag, capture_steps, block_step, block_ids, capture):
        self.tag = tag
        self.capture_steps = set(capture_steps)
        self.block_step = block_step
        self.block_ids = block_ids
        self.capture = capture
        self.calls = []
        self.step_data = {}
        self.block_calls = []
        self.adapter_calls = []
        self.sample_sigmas = None
        self._entry = None
        self._block = None
        self._stats = None
        self._t0 = 0.0

    def step_index(self, to):
        ss, s = to.get("sample_sigmas"), to.get("sigmas")
        if ss is None or s is None:
            return None
        ss = ss.detach().float().cpu()
        if self.sample_sigmas is None:
            self.sample_sigmas = ss.clone()
        return int(torch.argmin((ss[:-1] - s.detach().flatten()[0].float().cpu()).abs()))

    def attach(self, dm):
        dm.register_forward_pre_hook(self.dm_pre, with_kwargs=True)
        dm.register_forward_hook(self.dm_post, with_kwargs=True)
        if not self.capture:
            return
        dm.llm_adapter.register_forward_pre_hook(self.adapter_pre, with_kwargs=True)
        dm.llm_adapter.register_forward_hook(self.adapter_post, with_kwargs=True)
        for i, blk in enumerate(dm.blocks):
            blk.register_forward_hook(self.make_block_post(i))
            if i not in self.block_ids:
                continue
            blk.register_forward_pre_hook(self.make_block_pre(i), with_kwargs=True)
            for name in ("self_attn", "cross_attn", "mlp"):
                sub = getattr(blk, name)
                sub.register_forward_pre_hook(self.make_sub_pre(i, name), with_kwargs=True)
                sub.register_forward_hook(self.make_sub_post(i, name))
            for name in ("self_attn", "cross_attn", "mlp"):
                mod = getattr(blk, f"adaln_modulation_{name}")
                mod.register_forward_hook(self.make_adaln_post(i, name))

    # DiT 호출 단위
    def dm_pre(self, mod, args, kwargs):
        x, t = args[0], args[1]
        to = kwargs.get("transformer_options") or {}
        step = self.step_index(to)
        ctx = kwargs.get("context")
        rec = {
            "call": len(self.calls),
            "step": step,
            "batch": int(x.shape[0]),
            "cond_or_uncond": list(to.get("cond_or_uncond", [])),
            "x": describe(x),
            "timesteps": [float(v) for v in t.detach().flatten()],
            "timesteps_dtype": str(t.dtype),
            "context": describe(ctx),
            "kwargs": sorted(kwargs.keys()),
            "args": len(args),
        }
        self.calls.append(rec)
        self._entry = None
        self._block = None
        self._stats = None
        if self.capture and step in self.capture_steps:
            e = {
                "x": x.detach().clone(),
                "timesteps": t.detach().clone(),
                "context": ctx.detach().clone() if torch.is_tensor(ctx) else ctx,
                "cond_or_uncond": rec["cond_or_uncond"],
                "other_kwargs": {k: (v.detach().clone() if torch.is_tensor(v) else repr(v))
                                 for k, v in kwargs.items() if k not in ("context", "transformer_options")},
                "extra_args": [describe(a) for a in args[2:]],
                "transformer_options": summarize_options(to),
            }
            self.step_data.setdefault(step, []).append(e)
            self._entry = e
            self._stats = []
        if self.capture and step == self.block_step:
            self._block = {}
            self.block_calls.append(self._block)
        self._t0 = time.time()

    def dm_post(self, mod, args, kwargs, out):
        dt = time.time() - self._t0
        rec = self.calls[-1]
        rec["seconds"] = round(dt, 2)
        rec["output"] = describe(out)
        if self._entry is not None:
            self._entry["output"] = out.detach().clone()
            self._entry["block_out_stats"] = self._stats
        log(f"[{self.tag}] step {rec['step']} call {rec['call']} batch {rec['batch']} "
            f"cond_or_uncond {rec['cond_or_uncond']} t {['%.4f' % v for v in rec['timesteps']]} {dt:.1f} s")

    # LLM 어댑터: 샘플링 시작 시 조건마다 한 번 돈다(inference mode의 extra_conds).
    def adapter_pre(self, mod, args, kwargs):
        self.adapter_calls.append({
            "source_hidden_states": args[0].detach().clone(),
            "target_input_ids": args[1].detach().clone(),
            "other": {k: describe(v) for k, v in kwargs.items()},
        })

    def adapter_post(self, mod, args, kwargs, out):
        self.adapter_calls[-1]["output"] = out.detach().clone()

    # 블록
    def make_block_pre(self, i):
        def hook(mod, args, kwargs):
            e = self._block
            if e is None:
                return
            p = f"block{i:02d}."
            e[p + "x_in"] = args[0].detach().clone()
            e[p + "emb"] = args[1].detach().clone()
            e[p + "crossattn_emb"] = args[2].detach().clone()
            lora = kwargs.get("adaln_lora_B_T_3D")
            if torch.is_tensor(lora):
                e[p + "adaln_lora"] = lora.detach().clone()
            if "rope_emb" not in e:
                e["rope_emb"] = kwargs["rope_emb_L_1_1_D"].detach().clone()
            e[p + "extra_per_block_pos_emb"] = describe(kwargs.get("extra_per_block_pos_emb"))
        return hook

    def make_block_post(self, i):
        def hook(mod, args, out):
            if self._stats is not None:
                self._stats.append(tensor_stats(out, channel_top=4))
            if self._block is not None and i in self.block_ids:
                self._block[f"block{i:02d}.x_out"] = out.detach().clone()
        return hook

    def make_sub_pre(self, i, name):
        def hook(mod, args, kwargs):
            e = self._block
            if e is None:
                return
            p = f"block{i:02d}.{name}."
            e[p + "in"] = args[0].detach().clone()
            if name == "cross_attn":
                # cross-attention의 K/V 입력은 블록이 받은 crossattn_emb 그대로인지 확인만 한다.
                e[p + "context_is_crossattn_emb"] = bool(torch.equal(args[1], e[f"block{i:02d}.crossattn_emb"]))
        return hook

    def make_sub_post(self, i, name):
        def hook(mod, args, out):
            if self._block is not None:
                self._block[f"block{i:02d}.{name}.out"] = out.detach().clone()
        return hook

    def make_adaln_post(self, i, name):
        def hook(mod, args, out):
            if self._block is not None:
                self._block[f"block{i:02d}.adaln_mod.{name}"] = out.detach().clone()
        return hook


# ---------------------------------------------------------------- 실행

def cond_to_dict(cond, prefix):
    """CLIPTextEncode 출력([[tensor, dict]])을 저장용 dict로 푼다."""
    out, meta = {}, {}
    for j, (t, d) in enumerate(cond):
        p = f"{prefix}{'' if j == 0 else j}."
        out[p + "cond"] = t.detach().clone()
        for k, v in d.items():
            if torch.is_tensor(v):
                out[p + k] = v.detach().clone()
            else:
                meta[p + k] = describe(v)
    return out, meta


def save_png(image, path, settings):
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo
    # SaveImage 노드와 같은 변환
    arr = np.clip(255.0 * image.cpu().numpy(), 0, 255).astype(np.uint8)
    info = PngInfo()
    info.add_text("nkidnn_settings", json.dumps(settings))
    Image.fromarray(arr).save(path, pnginfo=info, compress_level=4)


def run(args, precision):
    nodes = import_comfy()
    ref_dir = os.path.join(args.out_root, "reference")
    cap_dir = os.path.join(args.out_root, "capture")
    os.makedirs(ref_dir, exist_ok=True)
    capture = precision == "fp32" and not args.no_capture and not args.fp8
    if capture:
        os.makedirs(cap_dir, exist_ok=True)

    settings = {
        "device_dit": DEVICE, "precision_dit": precision, "fp8_sets": args.fp8, "fp8_format": args.fp8_format,
        "width": args.width, "height": args.height, "seed": args.seed,
        "steps": args.steps, "cfg": args.cfg, "sampler": args.sampler, "scheduler": args.scheduler,
        "denoise": 1.0, "prompt": PROMPT, "negative": NEGATIVE, "unet": UNET_NAME,
        "clip": CLIP_NAME, "clip_type": "stable_diffusion", "vae": VAE_NAME,
    }
    times = {}
    log(f"torch {torch.__version__}, threads {torch.get_num_threads()}, settings {json.dumps(settings)}")
    t_all = time.time()
    with torch.inference_mode():  # ComfyUI의 execution.py와 같다
        t0 = time.time()
        model, model_info = load_unet(nodes, precision)
        times["load_unet_s"] = time.time() - t0
        log(f"model: {json.dumps(model_info)}")

        t0 = time.time()
        if DEVICE == "cpu":
            (clip,) = nodes.CLIPLoader().load_clip(CLIP_NAME, "stable_diffusion")
        else:
            (clip,) = nodes.CLIPLoader().load_clip(CLIP_NAME, "stable_diffusion", device="cpu")
        (vae,) = nodes.VAELoader().load_vae(VAE_NAME)
        times["load_clip_vae_s"] = time.time() - t0

        t0 = time.time()
        (positive,) = nodes.CLIPTextEncode().encode(clip, PROMPT)
        (negative,) = nodes.CLIPTextEncode().encode(clip, NEGATIVE)
        times["text_encode_s"] = time.time() - t0
        te_dtype = {}
        for prm in clip.cond_stage_model.parameters():
            te_dtype[str(prm.dtype)] = te_dtype.get(str(prm.dtype), 0) + prm.numel()

        (latent,) = nodes.EmptyLatentImage().generate(args.width, args.height, 1)

        cap = Capture(precision, args.capture_steps, args.block_step, args.blocks, capture)
        cap.attach(model.model.diffusion_model)

        if args.residual_fp32:
            # 잔차 스트림만 FP32로 둔다(가중치와 행렬곱 입력은 그대로). 기준 구현은 FP16일 때만 이렇게 한다.
            # 첫 블록에 들어가는 잔차를 FP32로 바꾸면 블록들이 그 dtype을 유지한다.
            def residual_to_fp32(mod, a, kw):
                if a:
                    return (a[0].float(),) + tuple(a[1:]), kw
                key = next(iter(kw))
                return a, dict(kw, **{key: kw[key].float()})

            model.model.diffusion_model.blocks[0].register_forward_pre_hook(residual_to_fp32, with_kwargs=True)

        fp8_sim = None
        if args.fp8:
            # 고른 행렬곱의 입력을 FP8 격자로 반올림하는 모의(nkidnn/quant/fp8.py). 가중치가 장치에 올라간
            # 뒤에 걸어야 하므로 DiT의 첫 호출 때 건다. VAE 복호 전에 푼다.
            sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))
            from nkidnn.quant.fp8 import FP8Sim
            fp8_sim = FP8Sim(model.model.diffusion_model)
            fp8_state = {"applied": False, "calls": 0}
            # --fp8-steps a:b면 DiT 호출 a번째부터 b번째 앞까지만 FP8로 돌린다(스텝마다 호출 하나). 나머지는 BF16이다.
            lo, _, hi = args.fp8_steps.partition(":")
            lo, hi = int(lo or 0), int(hi or 10 ** 9)

            def fp8_lazy(mod, a, kw):
                n = fp8_state["calls"]
                fp8_state["calls"] += 1
                on = lo <= n < hi
                if on and not fp8_state["applied"]:
                    fp8_sim.apply(sets=args.fp8.split(","), w=args.fp8_format, a=args.fp8_format,
                                  collect=bool(args.fp8_collect), **json.loads(args.fp8_opts))
                    fp8_state["applied"] = True
                elif not on and fp8_state["applied"]:
                    fp8_sim.restore()
                    fp8_state["applied"] = False

            model.model.diffusion_model.register_forward_pre_hook(fp8_lazy, with_kwargs=True)

        gram = None
        if args.gram:
            # 선형층 입력의 XᵀX를 쌓는다(GPTQ 보정용, nkidnn/quant/gptq.py). gram_every번째 DiT 호출마다 센다.
            sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))
            from nkidnn.quant.fp8 import LINEAR_SETS
            from nkidnn.quant.gptq import GramCollector
            gram = GramCollector(model.model.diffusion_model,
                                 [suffix for name in args.gram_sets.split(",") for suffix in LINEAR_SETS[name]])
            gram_state = {"calls": 0}

            def gram_gate(mod, a, kw):
                gram.enabled = gram_state["calls"] % args.gram_every == 0
                gram_state["calls"] += 1

            model.model.diffusion_model.register_forward_pre_hook(gram_gate, with_kwargs=True)

        t0 = time.time()
        (samples,) = nodes.KSampler().sample(model, args.seed, args.steps, args.cfg, args.sampler, args.scheduler,
                                             positive, negative, latent, denoise=1.0)
        times["sample_s"] = time.time() - t0
        if gram is not None:
            gram.enabled = False
            gram.remove()
            t0 = time.time()
            gram.save(args.gram, source=f"{PROMPT[:48]} / seed {args.seed} / every {args.gram_every}")
            times["gram_save_s"] = time.time() - t0
            log(f"gram: {len(gram.gram)} matrices, rows {max(gram.rows.values())}, saved in {times['gram_save_s']:.0f} s")
        if fp8_sim is not None:
            if args.fp8_collect:
                fp8_sim.save_importance(args.fp8_collect)
            fp8_sim.restore()

        t0 = time.time()
        (images,) = nodes.VAEDecode().decode(vae, samples)
        times["vae_decode_s"] = time.time() - t0
    times["total_s"] = time.time() - t_all

    final = samples["samples"].detach().float().clone()
    variant = args.fp8_name or args.fp8.replace(",", "+") or ("r32" if args.residual_fp32 else "")
    label = precision + (f"_fp8-{variant}" if variant else "")
    png = os.path.join(ref_dir, f"anima_{label}.png")
    save_png(images[0], png, settings)
    torch.save({"samples": final, "settings": settings, "model": model_info}, os.path.join(ref_dir, f"anima_{label}_latent.pt"))

    n_calls = len(cap.calls)
    batches = sorted({c["batch"] for c in cap.calls})
    run_info = {
        "settings": settings, "model": model_info, "text_encoder_weight_dtype": te_dtype,
        "times": {k: round(v, 1) for k, v in times.items()},
        "dit_calls": n_calls, "dit_call_batches": batches,
        "dit_calls_per_step": n_calls / max(1, args.steps),
        "dit_call_seconds_mean": round(sum(c.get("seconds", 0) for c in cap.calls) / max(1, n_calls), 2),
        "sample_sigmas": cap.sample_sigmas.tolist() if cap.sample_sigmas is not None else None,
        "image": describe(images), "final_latent": describe(final),
        "final_latent_stats": tensor_stats(final),
        "calls": cap.calls,
    }
    with open(os.path.join(ref_dir, f"anima_{label}_run.json"), "w") as f:
        json.dump(run_info, f, indent=1)
    log(f"saved {png}; times {json.dumps(run_info['times'])}; dit calls {n_calls} batches {batches}")

    if not capture:
        return

    ss = cap.sample_sigmas
    for step, entries in sorted(cap.step_data.items()):
        path = os.path.join(cap_dir, f"step{step:02d}.pt")
        torch.save({
            "step": step,
            "sigma": float(ss[step]) if ss is not None else None,
            "sample_sigmas": ss,
            "settings": settings,
            "note": "calls[i]: one diffusion_model(x, timesteps, context=..., **kwargs) call; "
                    "row j of the batch is positive if cond_or_uncond[j]==0 else negative",
            "calls": entries,
        }, path)
        log(f"saved {path}")

    if cap.block_calls:
        path = os.path.join(cap_dir, f"step{args.block_step:02d}_blocks.pt")
        torch.save({
            "step": args.block_step,
            "sigma": float(ss[args.block_step]) if ss is not None else None,
            "blocks": args.blocks,
            "settings": settings,
            "note": "blockNN.x_in/x_out: residual stream in/out of Block NN. emb: t_embedding_B_T_D after "
                    "t_embedding_norm, adaln_lora: adaln_lora_B_T_3D, adaln_mod.<sub>: output of "
                    "adaln_modulation_<sub> before adding adaln_lora (shift, scale, gate = (mod + lora).chunk(3)). "
                    "<sub>.in/out: input and output of self_attn/cross_attn/mlp. rope_emb: rope_emb_L_1_1_D "
                    "as passed to blocks. Batch row order follows cond_or_uncond of the step file.",
            "calls": cap.block_calls,
        }, path)
        log(f"saved {path}")

    tc, meta = {}, {}
    for name, cond in (("positive", positive), ("negative", negative)):
        d, m = cond_to_dict(cond, name)
        tc.update(d)
        meta.update(m)
    tc["adapter_calls"] = cap.adapter_calls
    tc["meta"] = meta
    tc["prompts"] = {"positive": PROMPT, "negative": NEGATIVE}
    tc["note"] = ("<name>.cond: Qwen3-0.6B hidden states from CLIPTextEncode (before the LLM adapter); "
                  "<name>.t5xxl_ids / t5xxl_weights: T5 token ids and weights. adapter_calls: in call order, "
                  "the adapter input (after cast to the DiT dtype) and output before t5xxl_weights and "
                  "zero padding to 512 tokens.")
    path = os.path.join(cap_dir, "text_cond.pt")
    torch.save(tc, path)
    log(f"saved {path}")


# ---------------------------------------------------------------- 요약

def fmt_stats(s):
    return f"abs_mean {s['abs_mean']:.4g}  abs_max {s['abs_max']:.4g}  p99.9 {s['p999_abs']:.4g}"


def walk(prefix, obj, rows):
    if torch.is_tensor(obj):
        rows.append((prefix, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            walk(f"{prefix}.{k}" if prefix else str(k), v, rows)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            walk(f"{prefix}[{i}]", v, rows)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse)


def summary(args):
    from PIL import Image
    ref_dir = os.path.join(args.out_root, "reference")
    cap_dir = os.path.join(args.out_root, "capture")
    result = {}

    log("== runs")
    for p in ("fp32", "bf16"):
        path = os.path.join(ref_dir, f"anima_{p}_run.json")
        if not os.path.exists(path):
            log(f"{p}: missing")
            continue
        r = json.load(open(path))
        result[p] = {k: r[k] for k in ("times", "dit_calls", "dit_call_batches", "dit_call_seconds_mean", "model",
                                       "text_encoder_weight_dtype")}
        log(f"{p}: times {r['times']}  dit calls {r['dit_calls']} batches {r['dit_call_batches']} "
            f"mean {r['dit_call_seconds_mean']} s/call  model {r['model']}  te {r['text_encoder_weight_dtype']}")
        c0 = r["calls"][0]
        log(f"  first call: x {c0['x']} timesteps {c0['timesteps']} ({c0['timesteps_dtype']}) context {c0['context']} "
            f"kwargs {c0['kwargs']} cond_or_uncond {c0['cond_or_uncond']} output {c0.get('output')}")

    lat = {p: os.path.join(ref_dir, f"anima_{p}_latent.pt") for p in ("fp32", "bf16")}
    png = {p: os.path.join(ref_dir, f"anima_{p}.png") for p in ("fp32", "bf16")}
    if all(os.path.exists(v) for v in list(lat.values()) + list(png.values())):
        a = torch.load(lat["fp32"])["samples"].double()
        b = torch.load(lat["bf16"])["samples"].double()
        ia = np.asarray(Image.open(png["fp32"]).convert("RGB"))
        ib = np.asarray(Image.open(png["bf16"]).convert("RGB"))
        d = np.abs(ia.astype(np.int16) - ib.astype(np.int16))
        q = {
            "latent_rel_l2": ((b - a).norm() / a.norm()).item(),
            "latent_cosine": torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item(),
            "latent_max_abs_diff": (b - a).abs().max().item(),
            "png_psnr_db": psnr(ia, ib),
            "png_mean_abs_diff": float(d.mean()),
            "png_max_abs_diff": int(d.max()),
            "png_frac_pixels_diff_gt_16": float((d.max(-1) > 16).mean()),
        }
        result["fp32_vs_bf16"] = q
        log("== fp32 vs bf16 (final)")
        log(json.dumps(q, indent=1))

    if os.path.isdir(cap_dir):
        log("== capture files")
        for name in sorted(os.listdir(cap_dir)):
            if not name.endswith(".pt"):
                continue
            path = os.path.join(cap_dir, name)
            d = torch.load(path, weights_only=False)
            log(f"-- {path} ({os.path.getsize(path) / 2**20:.0f} MiB)")
            if name.startswith("step") and "calls" in d and not name.endswith("_blocks.pt"):
                log(f"  step {d['step']} sigma {d['sigma']:.5f}  calls {len(d['calls'])}")
                for ci, c in enumerate(d["calls"]):
                    log(f"  calls[{ci}] cond_or_uncond {c['cond_or_uncond']} timesteps {c['timesteps'].tolist()} "
                        f"other_kwargs {c['other_kwargs']}")
                    for k in ("x", "context", "output"):
                        v = c[k]
                        log(f"    {k:8s} {describe(v):28s} {fmt_stats(tensor_stats(v))}")
                    bs = c.get("block_out_stats") or []
                    if bs:
                        log("    block output (residual) stats per block: abs_mean / abs_max / p99.9")
                        for bi, s in enumerate(bs):
                            log(f"      block{bi:02d} {s['abs_mean']:9.4g} {s['abs_max']:10.4g} {s['p999_abs']:9.4g}  "
                                f"top channels {s['top_channels'][:3]}")
            elif name.endswith("_blocks.pt"):
                log(f"  step {d['step']} sigma {d['sigma']:.5f}  blocks {d['blocks']}  calls {len(d['calls'])}")
                for ci, c in enumerate(d["calls"]):
                    for k, v in c.items():
                        if torch.is_tensor(v):
                            extra = ""
                            if v.is_floating_point() and (k.endswith(("x_in", "x_out", ".in", ".out"))):
                                s = tensor_stats(v, channel_top=4 if k.endswith(("x_in", "x_out")) else 0)
                                extra = fmt_stats(s)
                                if "top_channels" in s:
                                    extra += f"  top ch {s['top_channels'][:3]} median ch absmax {s['median_channel_absmax']:.3g}"
                            log(f"  calls[{ci}].{k:34s} {describe(v):30s} {extra}")
                        else:
                            log(f"  calls[{ci}].{k:34s} {v}")
            else:
                rows = []
                walk("", {k: v for k, v in d.items() if k != "meta"}, rows)
                for k, v in rows:
                    log(f"  {k:48s} {describe(v)}")
                if "meta" in d:
                    log(f"  meta {d['meta']}")
                for k, v in d.items():
                    if k.endswith("t5xxl_ids"):
                        log(f"  {k}: {v.tolist()}")

    with open(os.path.join(ref_dir, "summary.json"), "w") as f:
        json.dump(result, f, indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["fp32", "bf16", "summary", "all"], required=True)
    p.add_argument("--out-root", default=os.path.expanduser("~/nkidnn/out"))
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--width", type=int, default=0, help="0이면 --size")
    p.add_argument("--height", type=int, default=0, help="0이면 --size")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--cfg", type=float, default=4.5)
    p.add_argument("--sampler", default="euler")
    p.add_argument("--scheduler", default="simple")
    p.add_argument("--capture-steps", default="0,10,20,29")
    p.add_argument("--block-step", type=int, default=10)
    p.add_argument("--blocks", default="0,13,27")
    p.add_argument("--no-capture", action="store_true")
    p.add_argument("--prompt", default=None, help="다른 프롬프트로 기준을 만들 때. --out-root도 바꿔 기본 기준을 덮어쓰지 않게 한다")
    p.add_argument("--negative", default=None)
    p.add_argument("--threads", type=int, default=0, help="CPU 스레드 수 제한(0이면 기본값)")
    p.add_argument("--fp8", default="",
                   help="이 행렬곱 묶음의 입력을 FP8로 모의한다(쉼표 구분: ffn,sproj,cproj,spv,cpv,sqk,cqk). "
                        "결과 파일 이름에 붙는다. 캡처는 하지 않는다")
    p.add_argument("--fp8-format", choices=["e4m3", "e5m2"], default="e4m3")
    p.add_argument("--fp8-opts", default="{}",
                   help="FP8Sim.apply에 넘길 나머지 인자(JSON). 예: {\"center\": \"prev\", \"protect\": 0.0625}")
    p.add_argument("--fp8-collect", default="", help="층별 특징 중요도를 이 파일에 저장한다(보호 특징을 미리 정하는 용도)")
    p.add_argument("--fp8-name", default="", help="결과 파일 이름에 붙일 짧은 이름(비우면 묶음 목록)")
    p.add_argument("--residual-fp32", action="store_true",
                   help="잔차 스트림만 FP32로 둔다. --fp8 없이 주면 결과 이름은 <정밀도>_fp8-r32 (또는 --fp8-name)")
    p.add_argument("--fp8-steps", default="", help="a:b. DiT 호출 a번째부터 b번째 앞까지만 FP8 모의를 건다(0부터). 비우면 전부")
    p.add_argument("--gram", default="", help="선형층 입력의 XᵀX를 이 파일에 쌓는다(GPTQ 보정용). 파일이 있으면 더한다")
    p.add_argument("--gram-every", type=int, default=3, help="몇 번째 DiT 호출마다 쌓을지")
    p.add_argument("--gram-sets", default="ffn,sproj,cproj")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                   help="DiT를 돌릴 장치. cuda면 GPU 기준이다(텍스트 인코더와 VAE는 CPU에 둔다)")
    args = p.parse_args()
    global PROMPT, NEGATIVE, DEVICE
    DEVICE = args.device
    if args.prompt is not None or args.negative is not None:
        if os.path.abspath(args.out_root) == os.path.abspath(os.path.expanduser("~/nkidnn/out")):
            p.error("--prompt/--negative need a different --out-root (the default reference must not be overwritten)")
        PROMPT = PROMPT if args.prompt is None else args.prompt
        NEGATIVE = NEGATIVE if args.negative is None else args.negative
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    args.width = args.width or args.size
    args.height = args.height or args.size
    args.capture_steps = [int(s) for s in args.capture_steps.split(",") if s]
    args.blocks = [int(s) for s in args.blocks.split(",") if s]

    if args.stage in ("fp32", "all"):
        run(args, "fp32")
    if args.stage in ("bf16", "all"):
        run(args, "bf16")
    if args.stage in ("summary", "all"):
        summary(args)


if __name__ == "__main__":
    main()
