"""R-T3: 우리 샘플러(moss_image.sample_euler_cfg)가 공식 파이프라인의 샘플링을 그대로 재현하는지 본다.

GPU 인스턴스에서 실행한다:

    cd ~/nkidnn/moss-ref/remote
    NKIDNN_SRC=~/nkidnn/moss-ref/src ~/venvs/moss/bin/python moss_sampler_check.py --dtype bf16
    NKIDNN_SRC=~/nkidnn/moss-ref/src ~/venvs/moss/bin/python moss_sampler_check.py --dtype fp32 --cases fox
    NKIDNN_SRC=~/nkidnn/moss-ref/src ~/venvs/moss/bin/python moss_sampler_check.py --dtype bf16 --wrong

경우(1024², 50스텝, CFG 3, 비조건 블록 22 건너뛰기):
  fox   R-T1의 조건(공식 encode_prompt, C16)과 잡음(seed 42)
  p512  묶음의 p512(C16)와 빈 부정 프롬프트(C16), 잡음 seed 1006
경로마다 최종 latent:
  (a) 공식 파이프라인(MOSSImagePipeline, output_type='latent')
  (b) 우리 샘플러 + 공식 트랜스포머     <- 판정: (a)와 바이트 동일
  (c) 우리 샘플러 + 우리 트랜스포머(공식 파라미터를 복사 없이 같이 씀)   <- 참고
스케줄: 공식 scheduler.set_timesteps(50)의 timesteps·sigmas와 moss_schedule(50)이 바이트 동일한지.
--wrong: 학습 격자 맞춤을 뺀 스케줄, 비조건 블록 건너뛰기를 끈 샘플링이 (a)와 달라지는지(검증의 검증).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moss_common as mc  # noqa: E402

mc.add_src_path()
import torch  # noqa: E402

from nkidnn.models import moss_image as mi  # noqa: E402

R = mc.OUT / "r_t3"


def case_inputs(name):
    if name == "fox":
        pos = mc.load_cond(mc.OUT / "r_t1" / "cond_pos.pt")
        neg = mc.load_cond(mc.OUT / "r_t1" / "cond_neg.pt")
        noise = mc.load_noise(mc.OUT / "r_t1" / "noise_s42_1024x1024.pt")
        return pos, neg, noise, 42
    pos = mc.load_cond(mc.OUT / "cond" / "c16" / f"{name}.pt")
    neg = mc.load_cond(mc.OUT / "cond" / "c16" / "neg_empty.pt")
    seed = 1006
    return pos, neg, mc.make_noise(seed, 1024, 1024), seed


def same(a, b):
    return bool(a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b))


def diff(a, b):
    return {"bit_identical": same(a, b), "rel_l2": mc.rel_l2(a, b),
            "max_abs": float((a.double() - b.double()).abs().max())}


@torch.no_grad()
def official_latent(model, pos, neg, noise):
    pipe = mc.official_pipeline(model)
    out = pipe(prompt_embeds=pos["embeds"], prompt_attention_mask=pos["mask"],
               negative_prompt_embeds=neg["embeds"], negative_prompt_attention_mask=neg["mask"],
               latents=noise, height=1024, width=1024, num_inference_steps=50, guidance_scale=3.0,
               uncond_skip_layers=(22,), output_type="latent")
    return out.images.float().cpu()


@torch.no_grad()
def our_latent(model_fn, pos, neg, noise, **kw):
    cond = (pos["embeds"].cuda(), pos["mask"].cuda())
    unc = (neg["embeds"].cuda(), neg["mask"].cuda())
    return mi.sample_euler_cfg(model_fn, noise.cuda(), cond, unc, num_steps=50, guidance=3.0,
                               uncond_skip_layers=(22,), **kw).cpu()


def official_fn(model):
    return lambda x, t, c, m, skip: model(x, t, c, m, skip_layers=list(skip) or None).sample


def ours_fn(model):
    return lambda x, t, c, m, skip: model(x, t, c, m, skip_layers=skip)


def schedule_check():
    sch = mc.load_official_scheduler()
    sch.set_timesteps(50, device="cuda")
    ts, sg = mi.moss_schedule(50, device="cuda")
    raw = mi._shifted_grid(50, 5.0, 1000)
    res = {"official_len": len(sch.timesteps), "timesteps_identical": same(sch.timesteps.cpu(), ts.cpu()),
           "sigmas_identical": same(sch.sigmas.cpu(), sg.cpu()),
           "first_last_timestep": [float(ts[0]), float(ts[-1])],
           "timesteps": [float(v) for v in ts.cpu()],
           # 대조: 격자 맞춤 없는 σ, shift 4는 달라야 한다
           "wrong_no_snap_identical": same(sch.sigmas[:-1].cpu(), raw),
           "wrong_shift4_identical": same(sch.sigmas[:-1].cpu(), mi.moss_sigmas(50, shift=4.0))}
    mc.log({k: v for k, v in res.items() if k != "timesteps"})
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="bf16")
    p.add_argument("--cases", nargs="*", default=["fox", "p512"])
    p.add_argument("--wrong", action="store_true")
    args = p.parse_args()
    mc.strict_fp32()
    flags = mc.assert_no_tf32()
    R.mkdir(parents=True, exist_ok=True)
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    res = {"dtype": args.dtype, "schedule": schedule_check(), "precision_flags": flags, "env": mc.env_info(),
           "moss_image_sha256": mc.file_sha256(mi.__file__), "cases": {}}
    off = mc.load_official_transformer(dtype)
    cfg = mi.config_from_state_dict(off.state_dict())
    ours = mi.build_model(cfg, device="meta")
    ours.load_official_state_dict(off.state_dict(), assign=True)
    for name in args.cases:
        pos, neg, noise, seed = case_inputs(name)
        row = {"L_pos": pos["L"], "L_neg": neg["L"], "seed": seed, "cond_pos_sha256": pos["content_sha256"],
               "cond_neg_sha256": neg["content_sha256"], "noise_sha256": mc.tensor_sha256(noise)}
        ref_path = mc.OUT / "r_t1" / f"latent_{args.dtype}.pt"
        t0 = time.perf_counter()
        if name == "fox" and ref_path.exists() and args.dtype == "fp32":
            a = torch.load(ref_path, weights_only=True)["latent"]  # R-T1에서 같은 설정으로 만든 공식 출력
            row["a_source"] = str(ref_path)
        else:
            a = official_latent(off, pos, neg, noise)
            row["a_source"] = "official pipeline (this run)"
        row["a_seconds"] = round(time.perf_counter() - t0, 1)
        if name == "fox" and ref_path.exists() and row["a_source"] != str(ref_path):
            # 같은 설정의 R-T1 출력과 같은지(공식 경로의 실행 간 재현성)
            row["a_vs_r_t1"] = diff(a, torch.load(ref_path, weights_only=True)["latent"])
        torch.save({"latent": a}, R / f"{name}_{args.dtype}_a.pt")
        if args.wrong:
            orig = mi.moss_sigmas
            mi.moss_sigmas = lambda n=50, shift=5.0, training_shift=1.0, train_steps=1000: \
                mi._shifted_grid(n, shift, train_steps)
            try:
                w1 = our_latent(official_fn(off), pos, neg, noise)
            finally:
                mi.moss_sigmas = orig
            w2 = mi.sample_euler_cfg(official_fn(off), noise.cuda(), (pos["embeds"].cuda(), pos["mask"].cuda()),
                                     (neg["embeds"].cuda(), neg["mask"].cuda()), num_steps=50, guidance=3.0,
                                     uncond_skip_layers=()).cpu()
            b = our_latent(official_fn(off), pos, neg, noise)
            row["wrong_no_snap_vs_a"] = diff(w1, a)
            row["wrong_no_uncond_skip_vs_a"] = diff(w2, a)
            row["restored_b_vs_a"] = diff(b, a)
            row["caught"] = (not row["wrong_no_snap_vs_a"]["bit_identical"]
                             and not row["wrong_no_uncond_skip_vs_a"]["bit_identical"])
        else:
            t0 = time.perf_counter()
            b = our_latent(official_fn(off), pos, neg, noise)
            row["b_seconds"] = round(time.perf_counter() - t0, 1)
            t0 = time.perf_counter()
            c = our_latent(ours_fn(ours), pos, neg, noise)
            row["c_seconds"] = round(time.perf_counter() - t0, 1)
            torch.save({"latent": b}, R / f"{name}_{args.dtype}_b.pt")
            torch.save({"latent": c}, R / f"{name}_{args.dtype}_c.pt")
            row["b_vs_a"] = diff(b, a)
            row["c_vs_a"] = diff(c, a)
            row["c_vs_b"] = diff(c, b)
        res["cases"][name] = row
        mc.log(name, {k: v for k, v in row.items() if "sha256" not in k})
    tag = "wrong_" if args.wrong else ""
    mc.write_json(R / f"sampler_{tag}{args.dtype}.json", res)
    if args.wrong:
        ok = all(r["caught"] and r["restored_b_vs_a"]["bit_identical"] for r in res["cases"].values())
    else:
        ok = res["schedule"]["timesteps_identical"] and res["schedule"]["sigmas_identical"] and \
            all(r["b_vs_a"]["bit_identical"] for r in res["cases"].values())
    mc.log("PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
