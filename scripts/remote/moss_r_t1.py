"""R-T1: GPU 환경에서 MOSS-Image 공식 파이프라인을 텍스트 인코더·VAE 없이 저장한 조건·잡음으로 돌린다.

GPU 인스턴스에서 실행한다(작업 트리의 scripts/remote/를 ~/nkidnn/moss-ref/remote/에 올린 뒤):

    cd ~/nkidnn/moss-ref/remote
    ~/venvs/moss/bin/python moss_r_t1.py --stage encode     # 텍스트 조건(GPU BF16 텍스트 인코더)
    ~/venvs/moss/bin/python moss_r_t1.py --stage noise      # 초기 잡음(CPU 난수)
    ~/venvs/moss/bin/python moss_r_t1.py --stage dit --dtype fp32
    ~/venvs/moss/bin/python moss_r_t1.py --stage dit --dtype bf16
    ~/venvs/moss/bin/python moss_r_t1.py --stage memory     # FP32 한 번 통과의 메모리, SDPA 백엔드, TF32 확인
    ~/venvs/moss/bin/python moss_r_t1.py --stage decode     # VAE(FP32)로 latent -> PNG
    ~/venvs/moss/bin/python moss_r_t1.py --stage pilcheck   # 공식 BF16 파이프라인(VAE 포함) PNG와 우리 복호가 같은지
    ~/venvs/moss/bin/python moss_r_t1.py --stage summary

결과는 ~/nkidnn/out/moss_ref/r_t1/에 쌓인다. 단계마다 JSON 하나(<단계>.json)를 남긴다.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moss_common as mc  # noqa: E402

import torch  # noqa: E402

R = mc.OUT / "r_t1"
SEED = 42
SIZE = 1024
# 우리가 쓴 짧은 프롬프트(조건). 부정 프롬프트는 공식 기본값인 빈 문자열.
PROMPT = ("A small red fox curled up asleep on a moss-covered stone beside a clear forest stream, "
          "early morning mist drifting between tall pine trees, soft golden sunlight, detailed fur, "
          "nature photograph")
NEGATIVE = ""


def cond_path(name):
    return R / f"cond_{name}.pt"


def noise_path(seed, h, w):
    return R / f"noise_s{seed}_{w}x{h}.pt"


# --------------------------------------------------------------------------- SDPA 백엔드 기록


class SdpaProbe:
    """F.scaled_dot_product_attention을 감싸 (dtype, shape)별로 PyTorch가 고르는 백엔드를 기록한다.

    계산은 원래 함수가 한다. 고르는 백엔드는 torch._fused_sdp_choice(같은 입력)로 묻는다.
    """

    def __init__(self):
        import torch.nn.functional as F
        self.F = F
        self.orig = F.scaled_dot_product_attention
        self.seen = {}

    def __enter__(self):
        def wrapped(q, k, v, *a, **kw):
            key = (str(q.dtype), tuple(q.shape), tuple(k.shape))
            if key not in self.seen:
                try:
                    from torch.nn.attention import SDPBackend
                    choice = torch._fused_sdp_choice(q, k, v, *a, **kw)
                    self.seen[key] = SDPBackend(choice).name
                except Exception as e:  # noqa: BLE001
                    self.seen[key] = f"unknown ({type(e).__name__}: {e})"
            return self.orig(q, k, v, *a, **kw)
        self.F.scaled_dot_product_attention = wrapped
        return self

    def __exit__(self, *exc):
        self.F.scaled_dot_product_attention = self.orig

    def report(self):
        return [{"dtype": k[0], "q": list(k[1]), "k": list(k[2]), "backend": v} for k, v in self.seen.items()]


# --------------------------------------------------------------------------- 단계


def stage_encode(args):
    """공식 encode_prompt(A10 BF16 텍스트 인코더)로 C16 두 개: cond_pos.pt, cond_neg.pt."""
    info = mc.encode_prompts({"cond_pos": PROMPT, "cond_neg": NEGATIVE}, R)
    out = {"prompts": {"pos": PROMPT, "neg": NEGATIVE}, "conds": info, "env": mc.env_info()}
    mc.write_json(R / "encode.json", out)
    mc.log(out)


def stage_noise(args):
    info = mc.save_noise(noise_path(SEED, SIZE, SIZE), SEED, SIZE, SIZE)
    mc.write_json(R / "noise.json", info)
    mc.log(info)


def _conds(device):
    pos = mc.load_cond(R / "cond_pos.pt")
    neg = mc.load_cond(R / "cond_neg.pt")
    return pos, neg


@torch.no_grad()
def stage_dit(args):
    flags = mc.strict_fp32()
    mc.assert_no_tf32()
    mc.log("precision flags:", flags)
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    pos, neg = _conds("cuda")
    noise = mc.load_noise(noise_path(SEED, SIZE, SIZE))
    model = mc.load_official_transformer(dtype)
    pipe = mc.official_pipeline(model)
    rec = mc.CallRecorder(model, keep_inputs=False)
    torch.cuda.reset_peak_memory_stats()
    with SdpaProbe() as probe:
        t0 = time.perf_counter()
        out = pipe(prompt_embeds=pos["embeds"], prompt_attention_mask=pos["mask"],
                   negative_prompt_embeds=neg["embeds"], negative_prompt_attention_mask=neg["mask"],
                   latents=noise, height=SIZE, width=SIZE, num_inference_steps=mc.DEFAULT_STEPS,
                   guidance_scale=mc.DEFAULT_CFG, uncond_skip_layers=mc.DEFAULT_UNCOND_SKIP, output_type="latent")
        torch.cuda.synchronize()
        total = time.perf_counter() - t0
    rec.remove()
    lat = out.images.detach().float().cpu()
    path = R / f"latent_{args.dtype}.pt"
    torch.save({"latent": lat, "content_sha256": mc.tensor_sha256(lat)}, path)
    res = {
        "dtype": args.dtype, "latent": str(path), "latent_sha256": mc.tensor_sha256(lat),
        "finite": bool(torch.isfinite(lat).all()), "latent_rms": float(lat.pow(2).mean().sqrt()),
        "sampling_seconds": total, "timing": rec.summary(),
        "step_seconds": [round(s, 4) for s in rec.step_seconds()],
        "max_memory_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30,
        "sdpa": probe.report(), "precision_flags": mc.precision_flags(),
        "L_pos": pos["L"], "L_neg": neg["L"], "cond_pos_sha256": pos["content_sha256"],
        "cond_neg_sha256": neg["content_sha256"], "env": mc.env_info(),
        "pipeline_sha256": mc.official().__nkidnn_sha256__,
        "text_encoder_loaded": pipe.text_encoder is not None, "vae_loaded": pipe.vae is not None,
    }
    mc.write_json(R / f"dit_{args.dtype}.json", res)
    mc.log({k: v for k, v in res.items() if k != "step_seconds"})


def _tile_cond(embeds, L):
    """실제 텍스트 조건의 행을 되풀이해 길이 L로(메모리 측정용. 값의 크기를 실제와 비슷하게)."""
    reps = -(-L // embeds.shape[1])
    e = embeds.repeat(1, reps, 1)[:, :L]
    return e, torch.ones(1, L, dtype=torch.bool)


@torch.no_grad()
def _tf32_probe():
    """FP32 행렬곱과 SDPA가 TF32로 내려가지 않는지 fp64 기준과 비교한다. 대조로 TF32를 켠 값도 잰다."""
    g = torch.Generator("cpu").manual_seed(0)
    a = torch.randn(2048, 3072, generator=g)
    b = torch.randn(3072, 3072, generator=g)
    q = torch.randn(1, 24, 1024, 128, generator=g)
    k = torch.randn(1, 24, 1024, 128, generator=g)
    v = torch.randn(1, 24, 1024, 128, generator=g)
    ref_mm = a.double() @ b.double()
    ref_at = torch.nn.functional.scaled_dot_product_attention(q.double(), k.double(), v.double())
    res = {}
    for label, tf32 in (("tf32_off", False), ("tf32_on_control", True)):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        torch.set_float32_matmul_precision("high" if tf32 else "highest")
        mm = (a.cuda() @ b.cuda()).cpu()
        at = torch.nn.functional.scaled_dot_product_attention(q.cuda(), k.cuda(), v.cuda()).cpu()
        res[label] = {"matmul_rel_l2": mc.rel_l2(mm, ref_mm), "sdpa_rel_l2": mc.rel_l2(at, ref_at)}
    mc.strict_fp32()
    mc.assert_no_tf32()
    return res


@torch.no_grad()
def stage_memory(args):
    mc.strict_fp32()
    mc.assert_no_tf32()
    pos, _ = _conds("cuda")
    cases = [(1024, 4096), (2048, 62)] + [tuple(map(int, c.split(":"))) for c in args.extra_cases]
    free0, total = torch.cuda.mem_get_info()
    rows = []
    model = None
    for size, L in cases:
        embeds, mask = _tile_cond(pos["embeds"], L)
        x = mc.make_noise(SEED, size, size).cuda()
        attempts = [("default", [])] + [(f"offload{n}", list(range(42 - n, 42))) for n in (4, 8, 16)]
        for label, offload in attempts:
            if model is not None:
                del model
                torch.cuda.empty_cache()
            model = mc.load_official_transformer(torch.float32, device=None)
            off = mc.BlockOffload(model, offload)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            weights = torch.cuda.memory_allocated()
            row = {"size": size, "L": L, "N": (size // 16) ** 2 + L, "attempt": label,
                   "offloaded_blocks": len(offload), "weights_on_gpu_GiB": weights / 2**30}
            try:
                with SdpaProbe() as probe:
                    t0 = time.perf_counter()
                    y = model(x, torch.tensor(500.0), embeds.cuda(), mask.cuda()).sample
                    torch.cuda.synchronize()
                    row["pass_seconds"] = time.perf_counter() - t0
                row["ok"] = bool(torch.isfinite(y).all())
                row["sdpa"] = probe.report()
                del y
            except torch.OutOfMemoryError as e:
                row["ok"] = False
                row["oom"] = str(e).split("\n")[0][:300]
            row["max_memory_allocated_GiB"] = torch.cuda.max_memory_allocated() / 2**30
            row["max_memory_reserved_GiB"] = torch.cuda.max_memory_reserved() / 2**30
            row["activation_peak_GiB"] = (torch.cuda.max_memory_allocated() - weights) / 2**30
            off.remove()
            rows.append(row)
            mc.log(row)
            if row["ok"]:
                break
    del model
    torch.cuda.empty_cache()
    res = {"gpu_total_GiB": total / 2**30, "gpu_free_at_start_GiB": free0 / 2**30, "cases": rows,
           "tf32_probe": _tf32_probe(), "precision_flags": mc.precision_flags(), "env": mc.env_info()}
    mc.write_json(R / "memory.json", res)
    mc.log(res["tf32_probe"])


@torch.no_grad()
def stage_decode(args):
    vae = mc.load_vae()
    res = {}
    for name in ("fp32", "bf16"):
        p = R / f"latent_{name}.pt"
        if not p.exists():
            continue
        lat = torch.load(p, weights_only=True)["latent"]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        img = mc.decode_to_pil(vae, lat)
        torch.cuda.synchronize()
        sec = time.perf_counter() - t0
        img.save(R / f"{name}.png")
        res[name] = {"png": str(R / f"{name}.png"), "decode_seconds": sec}
    if "fp32" in res and "bf16" in res:
        res["psnr_bf16_vs_fp32_dB"] = mc.png_psnr(R / "bf16.png", R / "fp32.png")
    mc.write_json(R / "decode.json", res)
    mc.log(res)


@torch.no_grad()
def stage_pilcheck(args):
    """공식 파이프라인을 VAE까지 넣고 output_type='pil'로 BF16 한 장을 다시 만든다.
    우리 복호(decode_to_pil)가 공식 경로와 같은 PNG를 내는지 확인한다."""
    mc.strict_fp32()
    torch.backends.cudnn.deterministic = True  # decode_to_pil과 같은 합성곱 설정
    torch.backends.cudnn.benchmark = False
    pos, neg = _conds("cuda")
    noise = mc.load_noise(noise_path(SEED, SIZE, SIZE))
    model = mc.load_official_transformer(torch.bfloat16)
    vae = mc.load_vae()
    pipe = mc.official_pipeline(model, vae=vae)
    img = pipe(prompt_embeds=pos["embeds"], prompt_attention_mask=pos["mask"],
               negative_prompt_embeds=neg["embeds"], negative_prompt_attention_mask=neg["mask"],
               latents=noise, height=SIZE, width=SIZE, num_inference_steps=mc.DEFAULT_STEPS,
               guidance_scale=mc.DEFAULT_CFG, uncond_skip_layers=mc.DEFAULT_UNCOND_SKIP,
               output_type="pil").images[0]
    img.save(R / "bf16_official_pil.png")
    import numpy as np
    from PIL import Image
    a = np.asarray(Image.open(R / "bf16_official_pil.png"))
    b = np.asarray(Image.open(R / "bf16.png"))
    res = {"identical_pixels": bool((a == b).all()), "max_abs_diff": int(np.abs(a.astype(int) - b.astype(int)).max()),
           "psnr_dB": mc.png_psnr(R / "bf16_official_pil.png", R / "bf16.png")}
    mc.write_json(R / "pilcheck.json", res)
    mc.log(res)


def stage_summary(args):
    a = torch.load(R / "latent_bf16.pt", weights_only=True)["latent"]
    b = torch.load(R / "latent_fp32.pt", weights_only=True)["latent"]
    res = {"latent_rel_l2_bf16_vs_fp32": mc.rel_l2(a, b)}
    if (R / "fp32.png").exists() and (R / "bf16.png").exists():
        res["png_psnr_bf16_vs_fp32_dB"] = mc.png_psnr(R / "bf16.png", R / "fp32.png")
    for name in ("encode", "noise", "dit_fp32", "dit_bf16", "memory", "decode", "pilcheck"):
        p = R / f"{name}.json"
        if p.exists():
            import json
            res[name] = json.loads(p.read_text())
    mc.write_json(R / "summary.json", res)
    mc.log({k: v for k, v in res.items() if not isinstance(v, dict)})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True,
                   choices=["encode", "noise", "dit", "memory", "decode", "pilcheck", "summary"])
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--extra-cases", nargs="*", default=[], help="memory 단계에 더할 '<한 변>:<L>' 목록")
    args = p.parse_args()
    R.mkdir(parents=True, exist_ok=True)
    globals()[f"stage_{args.stage}"](args)


if __name__ == "__main__":
    main()
