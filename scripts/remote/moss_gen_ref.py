"""R-T5: MOSS-Image GPU 기준 생성. GPU 인스턴스의 ~/venvs/moss에서 실행한다(오래 걸린다. gpu.sh job으로).

    cd ~/nkidnn/moss-ref/remote
    ~/venvs/moss/bin/python moss_gen_ref.py gen [--only <이미지 id>...] [--subset] [--res 1024]
    ~/venvs/moss/bin/python moss_gen_ref.py summary

이미지 목록과 순서는 moss_prompts.json의 images다(첫 6장 = 1024² 부분 묶음). 이미지마다 세 묶음을
공식 파이프라인(MOSSImagePipeline, 50스텝, CFG 3, 비조건 블록 22 건너뛰기, 1024²·1456²·2048²)으로 만든다:

  fp32_c32  (가) C32 + FP32 DiT: 정답
  bf16_c32  (나) C32 + BF16 DiT: DiT만의 판정에 쓰는 분모
  bf16_c16  (다) C16 + BF16 DiT: 공식 파이프라인 그대로(텍스트 인코더까지 합친 판정의 분모)

C32·C16은 moss_te_cond.py가 만든 ~/nkidnn/out/moss_ref/cond/{c32,c16}/<id>.pt(부정 프롬프트는 neg_empty).
초기 잡음은 CPU generator(seed)로 만든 fp32다(noise.pt). FP32 DiT는 해상도에 따라 블록 몇 개를 CPU에
두고 돈다(moss_common.fp32_offload_blocks, 결과는 그대로).

통과 캡처(capture=true인 이미지): (가)의 궤적에서 스텝 0, 25, 49의 입력 latent와 timestep을 잡고,
같은 입력으로 조건(긍정, 블록 전부)·비조건(빈 부정, 블록 22 건너뜀) 출력을 네 가지로 남긴다:
fp32_c32(정답), bf16_c32(DiT 판정 분모), bf16_c16(전체 판정 분모), fp32_c16(텍스트 인코더만의 차이).

이미지 폴더 ~/nkidnn/out/moss_ref/img/<프롬프트>_<W>x<H>_s<seed>/:
  noise.pt                 {"noise": [1,128,h,w] fp32, "seed", "content_sha256"}
  fp32_c32.pt, bf16_c32.pt, bf16_c16.pt   {"latent": [1,128,h,w] fp32, "content_sha256", ...}
  fp32_c32.png, bf16_c32.png, bf16_c16.png
  traj_fp32_c32.pt         {"x": [S,1,128,h,w] fp32 스텝마다 DiT 입력 latent, "timesteps": [S] fp32}
  capture.pt               {"steps", "timesteps" [3], "x" [3,1,128,h,w], "out": {set: {"cond", "uncond"}}, ...}
  meta.json                조건 해시, 시간, 지표(latent 상대 L2, PNG PSNR, 캡처 상대 L2)
이미 있는 결과는 건너뛴다(같은 명령을 다시 부르면 이어서 한다).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moss_common as mc  # noqa: E402

import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = mc.OUT / "img"
SETS = {"fp32_c32": (torch.float32, "c32"), "bf16_c32": (torch.bfloat16, "c32"), "bf16_c16": (torch.bfloat16, "c16")}
CAPTURE_OUTS = {"fp32_c32": (torch.float32, "c32"), "bf16_c32": (torch.bfloat16, "c32"),
                "bf16_c16": (torch.bfloat16, "c16"), "fp32_c16": (torch.float32, "c16")}


def image_id(im):
    return f"{im['prompt']}_{im['width']}x{im['height']}_s{im['seed']}"


def cond_file(kind, pid):
    return mc.OUT / "cond" / kind / f"{pid}.pt"


class Models:
    """GPU에 DiT 하나만 둔다. 필요한 (dtype, 해상도의 offload)가 바뀔 때만 다시 싣는다."""

    def __init__(self):
        self.key = None
        self.model = None
        self.off = None

    def get(self, dtype, height, width):
        n_off = mc.fp32_offload_blocks(height, width) if dtype == torch.float32 else 0
        key = (dtype, n_off)
        if key != self.key:
            self.free()
            if dtype == torch.float32:
                self.model, self.off = mc.load_official_fp32_for(height, width)
            else:
                self.model, self.off = mc.load_official_transformer(dtype), None
            self.key = key
        return self.model

    def free(self):
        if self.off is not None:
            self.off.remove()
        self.model = self.off = self.key = None
        gc.collect()
        torch.cuda.empty_cache()
        left = torch.cuda.memory_allocated() / 2**30
        if left > 0.5:  # 다른 참조(파이프라인 등)가 남아 DiT가 GPU에서 내려가지 않았다
            raise RuntimeError(f"DiT still holds {left:.2f} GiB on the GPU after free()")


def load_latent(path):
    return torch.load(path, weights_only=True)["latent"]


@torch.no_grad()
def run_set(models, name, im, d, pos, neg, noise, capture_steps):
    """세트 하나를 공식 파이프라인으로. 최종 latent와 시간, (fp32_c32면) 궤적과 캡처를 쓴다."""
    dtype, _ = SETS[name]
    model = models.get(dtype, im["height"], im["width"])
    pipe = mc.official_pipeline(model)
    is_ref = name == "fp32_c32"
    rec = mc.CallRecorder(model, capture_steps=capture_steps if is_ref else (), keep_inputs=is_ref)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        out = pipe(prompt_embeds=pos["embeds"], prompt_attention_mask=pos["mask"],
                   negative_prompt_embeds=neg["embeds"], negative_prompt_attention_mask=neg["mask"],
                   latents=noise, height=im["height"], width=im["width"], num_inference_steps=mc.DEFAULT_STEPS,
                   guidance_scale=mc.DEFAULT_CFG, uncond_skip_layers=mc.DEFAULT_UNCOND_SKIP, output_type="latent")
    finally:
        rec.remove()
    torch.cuda.synchronize()
    total = time.perf_counter() - t0
    lat = out.images.detach().float().cpu()
    if not torch.isfinite(lat).all():
        raise RuntimeError(f"{name}: non-finite latent")
    info = {"seconds": round(total, 1), "timing": rec.summary(),
            "max_memory_allocated_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "offloaded_blocks": len(models.off.indices) if models.off is not None else 0,
            "latent_sha256": mc.tensor_sha256(lat)}
    if is_ref:
        torch.save({"x": torch.stack(rec.inputs), "timesteps": torch.stack(rec.timesteps)}, d / "traj_fp32_c32.pt")
        if capture_steps:
            caps = rec.captures
            steps = sorted(capture_steps)
            torch.save({
                "steps": steps,
                "timesteps": torch.stack([caps[(s, "cond")]["t"] for s in steps]),
                "x": torch.stack([caps[(s, "cond")]["x"] for s in steps]),
                "x_uncond_same": all(torch.equal(caps[(s, "cond")]["x"], caps[(s, "uncond")]["x"]) for s in steps),
                "out_fp32_c32": {k: torch.stack([caps[(s, k)]["out"].float() for s in steps])
                                 for k in ("cond", "uncond")},
            }, d / "capture_fp32_c32.pt")
    torch.save({"latent": lat, "content_sha256": mc.tensor_sha256(lat), "set": name}, d / f"{name}.pt")
    return info


@torch.no_grad()
def capture_part(models, im, d, conds, names):
    """캡처 입력(가 궤적의 스텝 0, 25, 49)에 대해 names의 출력(조건·비조건)을 cap_<이름>.pt로."""
    base = torch.load(d / "capture_fp32_c32.pt", weights_only=True)
    if not base["x_uncond_same"]:
        raise RuntimeError("cond/uncond inputs differ at a capture step")
    checks = {}
    for name in names:
        if (d / f"cap_{name}.pt").exists():
            continue
        dtype, kind = CAPTURE_OUTS[name]
        model = models.get(dtype, im["height"], im["width"])
        pos, neg = conds[kind]
        res = {"cond": [], "uncond": []}
        for i in range(len(base["steps"])):
            x = base["x"][i].cuda()
            t = base["timesteps"][i]
            res["cond"].append(model(x, t, pos["embeds"].cuda(), pos["mask"].cuda()).sample.float().cpu())
            res["uncond"].append(model(x, t, neg["embeds"].cuda(), neg["mask"].cuda(),
                                       skip_layers=list(mc.DEFAULT_UNCOND_SKIP)).sample.float().cpu())
        torch.save({k: torch.stack(v) for k, v in res.items()}, d / f"cap_{name}.pt")
        if name == "fp32_c16":
            # 재현성 확인: 파이프라인 밖에서 다시 부른 (FP32, C32) 출력이 파이프라인 안에서 잡은 값과 같은가
            p32, _ = conds["c32"]
            again = model(base["x"][0].cuda(), base["timesteps"][0], p32["embeds"].cuda(),
                          p32["mask"].cuda()).sample.float().cpu()
            checks["fp32_c32_recompute_bit_identical"] = bool(torch.equal(again, base["out_fp32_c32"]["cond"][0]))
    return checks


def capture_assemble(im, d, conds):
    base = torch.load(d / "capture_fp32_c32.pt", weights_only=True)
    out = {"fp32_c32": base["out_fp32_c32"]}
    for name in ("bf16_c32", "bf16_c16", "fp32_c16"):
        out[name] = torch.load(d / f"cap_{name}.pt", weights_only=True)
    torch.save({
        "steps": base["steps"], "timesteps": base["timesteps"], "x": base["x"],
        "skip_layers_uncond": list(mc.DEFAULT_UNCOND_SKIP), "out": out,
        "conds": {k: {"pos": str(cond_file(k, im["prompt"])), "neg": str(cond_file(k, "neg_empty")),
                      "pos_sha256": conds[k][0]["content_sha256"], "neg_sha256": conds[k][1]["content_sha256"]}
                  for k in ("c32", "c16")},
        "about": "out[set][cond|uncond] = [steps, 1, 128, h, w] fp32 DiT outputs on the FP32+C32 trajectory "
                 "inputs x[steps, 1, 128, h, w] at timesteps[steps]; cond = positive prompt, all blocks; "
                 "uncond = empty negative prompt, block 22 skipped. set = <DiT dtype>_<text condition>.",
    }, d / "capture.pt")
    metrics = {}
    for name in ("bf16_c32", "bf16_c16", "fp32_c16"):
        for k in ("cond", "uncond"):
            for i, s in enumerate(base["steps"]):
                metrics[f"{name}/{k}/step{s}"] = mc.rel_l2(out[name][k][i], out["fp32_c32"][k][i])
    for f in ["capture_fp32_c32.pt"] + [f"cap_{n}.pt" for n in ("bf16_c32", "bf16_c16", "fp32_c16")]:
        (d / f).unlink()
    return metrics


@torch.no_grad()
def decode_all(d):
    vae = mc.load_vae()
    res = {}
    for name in SETS:
        if (d / f"{name}.png").exists():
            continue
        t0 = time.perf_counter()
        mc.decode_to_pil(vae, load_latent(d / f"{name}.pt")).save(d / f"{name}.png")
        torch.cuda.synchronize()
        res[name] = round(time.perf_counter() - t0, 2)
    del vae
    gc.collect()
    torch.cuda.empty_cache()
    return res


def image_metrics(d):
    a = {n: load_latent(d / f"{n}.pt") for n in SETS}
    m = {"latent_rel_l2": {"bf16_c32_vs_fp32_c32": mc.rel_l2(a["bf16_c32"], a["fp32_c32"]),
                           "bf16_c16_vs_fp32_c32": mc.rel_l2(a["bf16_c16"], a["fp32_c32"]),
                           "bf16_c16_vs_bf16_c32": mc.rel_l2(a["bf16_c16"], a["bf16_c32"])}}
    if all((d / f"{n}.png").exists() for n in SETS):
        m["png_psnr_dB"] = {"bf16_c32_vs_fp32_c32": mc.png_psnr(d / "bf16_c32.png", d / "fp32_c32.png"),
                            "bf16_c16_vs_fp32_c32": mc.png_psnr(d / "bf16_c16.png", d / "fp32_c32.png"),
                            "bf16_c16_vs_bf16_c32": mc.png_psnr(d / "bf16_c16.png", d / "bf16_c32.png")}
    return m


def gen(args):
    mc.strict_fp32()
    flags = mc.assert_no_tf32()
    doc = json.loads(open(args.prompts, encoding="utf-8").read())
    images = doc["images"]
    if args.subset:
        images = [im for im in images if im.get("subset")]
    if args.res:
        images = [im for im in images if im["width"] in args.res]
    if args.only:
        images = [im for im in images if image_id(im) in set(args.only)]
    capture_steps = tuple(doc["capture_steps"])
    models = Models()
    t_start = time.time()
    for n, im in enumerate(images):
        iid = image_id(im)
        d = IMG / iid
        d.mkdir(parents=True, exist_ok=True)
        meta_path = d / "meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        if meta.get("done"):
            mc.log(f"[{n + 1}/{len(images)}] {iid}: done, skip")
            continue
        mc.log(f"[{n + 1}/{len(images)}] {iid} (elapsed {(time.time() - t_start) / 60:.1f} min)")
        meta.update({"image": im, "id": iid, "env": mc.env_info(), "precision_flags": flags,
                     "pipeline_sha256": mc.official().__nkidnn_sha256__,
                     "sampling": doc["sampling"], "capture_steps": list(capture_steps)})
        if not (d / "noise.pt").exists():
            meta["noise"] = mc.save_noise(d / "noise.pt", im["seed"], im["height"], im["width"])
        noise = mc.load_noise(d / "noise.pt")
        conds = {k: (mc.load_cond(cond_file(k, im["prompt"])), mc.load_cond(cond_file(k, "neg_empty")))
                 for k in ("c32", "c16")}
        meta["conds"] = {k: {"pos_L": v[0]["L"], "neg_L": v[1]["L"], "pos_sha256": v[0]["content_sha256"],
                             "neg_sha256": v[1]["content_sha256"],
                             "pos_token_sha256": v[0].get("token_sha256")} for k, v in conds.items()}
        meta.setdefault("sets", {})
        capture = bool(im.get("capture"))
        need_cap = capture and not (d / "capture.pt").exists()
        # 순서: (가) -> FP32 캡처 출력 -> (나), (다) -> BF16 캡처 출력. DiT를 다시 싣는 횟수를 줄인다.
        for name in SETS:
            if not ((d / f"{name}.pt").exists() and name in meta["sets"]):
                pos, neg = conds[SETS[name][1]]
                steps = capture_steps if (name == "fp32_c32" and capture) else ()
                meta["sets"][name] = run_set(models, name, im, d, pos, neg, noise, steps)
                mc.write_json(meta_path, meta)
                mc.log(f"   {name}: {meta['sets'][name]['seconds']}s, step median "
                       f"{meta['sets'][name]['timing']['step_median_s']:.2f}s")
            if need_cap and name == "fp32_c32":
                meta.setdefault("capture_checks", {}).update(capture_part(models, im, d, conds, ["fp32_c16"]))
                mc.write_json(meta_path, meta)
        if need_cap:
            meta["capture_checks"].update(capture_part(models, im, d, conds, ["bf16_c32", "bf16_c16"]))
            meta["capture_rel_l2"] = capture_assemble(im, d, conds)
            mc.write_json(meta_path, meta)
        models.free()
        meta["decode_seconds"] = decode_all(d)
        meta["metrics"] = image_metrics(d)
        meta["done"] = True
        mc.write_json(meta_path, meta)
        lm = meta["metrics"]["latent_rel_l2"]
        mc.log(f"   latent rel L2: (나)/(가) {lm['bf16_c32_vs_fp32_c32']:.4f}  (다)/(가) {lm['bf16_c16_vs_fp32_c32']:.4f}"
               f"  PSNR (나) {meta['metrics']['png_psnr_dB']['bf16_c32_vs_fp32_c32']:.2f} dB")
    models.free()
    mc.log(f"gen finished in {(time.time() - t_start) / 60:.1f} min")
    summary(args)


def summary(args):
    import math
    rows = []
    for d in sorted(IMG.iterdir()) if IMG.exists() else []:
        mp = d / "meta.json"
        if not mp.exists():
            continue
        m = json.loads(mp.read_text())
        if not m.get("done"):
            continue
        im = m["image"]
        rows.append({
            "id": m["id"], "prompt": im["prompt"], "res": f"{im['width']}x{im['height']}", "seed": im["seed"],
            "subset": im.get("subset", False), "L_pos": m["conds"]["c32"]["pos_L"],
            "latent_rel_l2": m["metrics"]["latent_rel_l2"], "png_psnr_dB": m["metrics"].get("png_psnr_dB"),
            "step_median_s": {k: v["timing"]["step_median_s"] for k, v in m["sets"].items()},
            "capture_rel_l2": m.get("capture_rel_l2"),
        })
    res = {"images": rows}
    for key in ("bf16_c32_vs_fp32_c32", "bf16_c16_vs_fp32_c32", "bf16_c16_vs_bf16_c32"):
        for res_name in sorted({r["res"] for r in rows}):
            v = [r["latent_rel_l2"][key] for r in rows if r["res"] == res_name]
            res.setdefault("by_res", {}).setdefault(res_name, {})[key] = {
                "n": len(v), "min": min(v), "max": max(v), "mean": sum(v) / len(v),
                "geomean": math.exp(sum(math.log(x) for x in v) / len(v))}
    mc.write_json(IMG / "summary.json", res)
    mc.log(f"{'image':>26} {'L':>5} {'(나)/(가)':>9} {'(다)/(가)':>9} {'(다)/(나)':>9} {'PSNR나':>7} {'PSNR다':>7}"
           f" {'fp32 s/step':>11} {'bf16 s/step':>11}")
    for r in rows:
        lr, ps = r["latent_rel_l2"], r["png_psnr_dB"] or {}
        mc.log(f"{r['id']:>26} {r['L_pos']:>5} {lr['bf16_c32_vs_fp32_c32']:9.4f} {lr['bf16_c16_vs_fp32_c32']:9.4f}"
               f" {lr['bf16_c16_vs_bf16_c32']:9.4f} {ps.get('bf16_c32_vs_fp32_c32', float('nan')):7.2f}"
               f" {ps.get('bf16_c16_vs_fp32_c32', float('nan')):7.2f}"
               f" {r['step_median_s']['fp32_c32']:11.2f} {r['step_median_s']['bf16_c32']:11.2f}")
    return res


@torch.no_grad()
def smoke(args):
    """긴 작업 전에 큰 해상도 경로(FP32 블록 오프로드 + 파이프라인, BF16)를 1스텝으로 확인한다."""
    mc.strict_fp32()
    models = Models()
    for size, pid in ((1456, "p4096"), (2048, "p4096")):
        im = {"prompt": pid, "width": size, "height": size, "seed": 1}
        noise = mc.make_noise(1, size, size)
        pos, neg = mc.load_cond(cond_file("c32", pid)), mc.load_cond(cond_file("c32", "neg_empty"))
        for dtype in (torch.float32, torch.bfloat16):
            model = models.get(dtype, size, size)
            pipe = mc.official_pipeline(model)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            out = pipe(prompt_embeds=pos["embeds"], prompt_attention_mask=pos["mask"],
                       negative_prompt_embeds=neg["embeds"], negative_prompt_attention_mask=neg["mask"],
                       latents=noise, height=size, width=size, num_inference_steps=1, guidance_scale=3.0,
                       uncond_skip_layers=(22,), output_type="latent").images
            torch.cuda.synchronize()
            mc.log(f"smoke {size}² {pid} {dtype}: device {pipe._execution_device}, finite "
                   f"{bool(torch.isfinite(out).all())}, {time.perf_counter() - t0:.1f}s, max "
                   f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, offloaded "
                   f"{len(models.off.indices) if models.off is not None else 0}")
            if not torch.isfinite(out).all():
                raise SystemExit(1)
            del pipe, model, out
    models.free()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["gen", "summary", "smoke"])
    p.add_argument("--prompts", default=os.path.join(HERE, "moss_prompts.json"))
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--subset", action="store_true", help="1024² 부분 묶음(6장)만")
    p.add_argument("--res", nargs="*", type=int, default=None, help="이 해상도(한 변)만")
    args = p.parse_args()
    {"gen": gen, "summary": summary, "smoke": smoke}[args.cmd](args)


if __name__ == "__main__":
    main()
