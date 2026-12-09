"""ComfyUI 노드(comfyui/nkidnn_trn2)의 MOSS-Image 검증 드라이버. Trn2 인스턴스에서 실행한다.

기준이 둘이다. (1) ComfyUI 네이티브 MOSS-Image를 CPU FP32로 돈 출력: 노드는 그 forward를 대신하므로 같은 입력에서
같은 함수여야 한다. (2) GPU 기준 자료(~/nkidnn/out/moss/ref: 공식 파이프라인의 FP32·BF16 통과 캡처와 최종 latent).

    merge      공식 transformer/ 샤드를 UNETLoader가 읽는 파일 하나로 합친다
    keys       칩 없이: ComfyUI가 그 파일을 MOSS-Image로 읽는지, state dict 이름·값이 공식과 같은지, 가중치 지문,
               qkv 융합 파일 풀기, 토큰화(GPU 쪽 토큰 열과 대조), 잡음(seed -> 기준 noise.pt), 환경 오류 메시지
    native     칩 없이: 네이티브 CPU FP32 통과(캡처의 x, t, C32 조건) -> native.pt. 공식 FP32 캡처와의 차이도 적는다
    node       칩: 같은 통과를 노드로(라이브러리 방식, 서버 없음) -> node_<tag>.pt
    judge      node 대 native·캡처: (노드 오차 ÷ GPU BF16 오차)가 --max-ratio 이하, 바이트 동일 항목, 재빌드 없음.
               --expect-fail이면 실패해야 pass(변이 검사)
    make-lora  MOSS용 합성 LoRA(거부 경로 확인용)
    run        서버(HTTP API)로 워크플로를 넣어 최종 latent를 GPU 기준과 대조한다
    summarize  50_comfy_node_check.py의 summarize(같은 jsonl 형식)

통과 하나는 실제 샘플링 경로로 부른다: CFGGuider.sample에 넣은 샘플러 함수가 정한 (x, sigma)에서 모델을 부르고,
diffusion_model의 forward hook이 입력과 출력을 잡는다(노드의 래퍼, cond_or_uncond, 가중치 적재가 서버와 같은 길로 돈다).
"""

import argparse
import hashlib
import importlib.util
import json
import logging
import os
import sys
import time
import uuid
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
COMFY = os.path.expanduser(os.environ.get("NKIDNN_COMFYUI", "~/ComfyUI"))
MOSS = os.path.expanduser(os.environ.get("NKIDNN_MOSS_DIR", "~/models/moss_image"))
REF = os.path.expanduser(os.environ.get("NKIDNN_MOSS_REF", "~/nkidnn/out/moss/ref"))
UNET_NAME = "moss_image_base_bf16.safetensors"
DEFAULT_WORKFLOW = os.path.join(REPO, "comfyui", "workflows", "moss_trn2.json")
DEFAULT_PROMPTS = os.path.expanduser("~/nkidnn/out/te/prompts.json")


def _c50():
    spec = importlib.util.spec_from_file_location("comfy_node_check", os.path.join(HERE, "50_comfy_node_check.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def log(msg):
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())}] {msg}", file=sys.stderr, flush=True)


def rel_l2(a, b):
    a, b = a.double(), b.double()
    n = b.norm().item()
    return (a - b).norm().item() / n if n else float("inf")


def sha256_tensor(t):
    import torch
    t = t.detach().contiguous().cpu()
    return hashlib.sha256(t.view(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def finish(args, out):
    out["pass"] = bool(out.pop("pass_", False))
    out["time"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    line = json.dumps(out)
    print(line, flush=True)
    if getattr(args, "jsonl", None):
        os.makedirs(os.path.dirname(os.path.abspath(args.jsonl)), exist_ok=True)
        with open(args.jsonl, "a") as f:
            f.write(line + "\n")
    return 0 if out["pass"] else 1


# ---------------------------------------------------------------- ComfyUI를 라이브러리로

def import_comfy(models_dir):
    """플래그는 model_management import 전에 켠다(서버의 --cpu --use-pytorch-cross-attention과 같게)."""
    sys.path.insert(0, COMFY)
    import comfy.cli_args
    comfy.cli_args.args.cpu = True
    comfy.cli_args.args.use_pytorch_cross_attention = True
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s", force=True)
    import folder_paths
    folder_paths.add_model_folder_path("diffusion_models", os.path.join(models_dir, "diffusion_models"))
    import comfy.model_management  # noqa: F401
    import comfy.sd
    import comfy.utils
    comfy.utils.PROGRESS_BAR_ENABLED = False
    return comfy


def import_pack(pack_parent):
    """노드 팩(nkidnn_trn2 폴더가 든 폴더)을 import한다. nkidnn 패키지는 NKIDNN_SRC의 것을 쓴다."""
    sys.path.insert(0, os.path.abspath(pack_parent))
    import nkidnn_trn2  # noqa: F401
    return nkidnn_trn2


def load_unet(comfy, models_dir):
    path = os.path.join(models_dir, "diffusion_models", UNET_NAME)
    return comfy.sd.load_diffusion_model(path), path


def load_embeds(pid):
    import torch
    rec = torch.load(os.path.join(REF, "cond", "c32", f"{pid}.pt"), map_location="cpu", weights_only=False)
    return rec["embeds"].float().contiguous(), rec


def load_capture(image):
    import torch
    return torch.load(os.path.join(REF, "img", image, "capture.pt"), map_location="cpu", weights_only=False)


def run_evals(model, evals, cfg, positive, negative):
    """evals [(이름, x [1, C, H, W], sigma)]를 CFGGuider의 실제 경로로 부른다 -> 잡은 forward 호출 목록(순서대로).

    cfg가 1이면 조건만(호출 하나), 아니면 조건(cond_or_uncond [0]) 뒤에 비조건([1])이 따로 불린다(길이가 달라서)."""
    import torch
    import comfy.samplers

    captured = []
    dm = model.model.diffusion_model

    def hook(module, a, kw, output):
        to = kw.get("transformer_options") or {}
        ctx = kw.get("context")
        captured.append({"x": a[0].detach().float().clone(), "t": a[1].detach().float().clone(),
                         "ctx_shape": list(ctx.shape), "flags": list(to.get("cond_or_uncond", [])),
                         "out": output.detach().float().clone(), "done": time.time()})
    handle = dm.register_forward_hook(hook, with_kwargs=True)

    def sampler_fn(model_k, x, sigmas, extra_args=None, callback=None, disable=None):
        for name, xs, sigma in evals:
            n0, t0 = len(captured), time.time()
            model_k(xs.to(x), torch.full((xs.shape[0],), float(sigma), dtype=x.dtype), **(extra_args or {}))
            for c in captured[n0:]:
                c["eval"] = name
                c["eval_s"] = round(time.time() - t0, 3)
        return x
    try:
        guider = comfy.samplers.CFGGuider(model)
        guider.set_conds([[positive, {}]], [[negative, {}]])
        guider.set_cfg(cfg)
        z = torch.zeros_like(evals[0][1])
        guider.sample(z, z.clone(), comfy.samplers.KSAMPLER(sampler_fn), torch.tensor([1.0, 0.0]),
                      denoise_mask=None, callback=None, disable_pbar=True, seed=0)
    finally:
        handle.remove()
    return captured


def name_calls(captured, cases):
    """잡은 호출에 이름을 붙인다: eval 이름 + 조건(c)·비조건(u). cases[이름] = {"x", "t", "out"}."""
    for c in captured:
        kind = "u" if c["flags"] == [1] else "c"
        cases[f"{c['eval']}:{kind}"] = {"x": c["x"], "t": c["t"], "out": c["out"], "ctx_shape": c["ctx_shape"],
                                        "flags": c["flags"], "eval_s": c["eval_s"]}


def eval_points(cap, steps):
    pts = {}
    for s in steps:
        si = cap["steps"].index(s)
        pts[s] = (cap["x"][si].float().contiguous(), float(cap["timesteps"][si]) / 1000.0)
    return pts


def skip_patch(blocks):
    """네이티브 모델에서 블록을 건너뛰는 patches_replace 함수(공식 파이프라인의 비조건 통과와 같은 것)."""
    def fn(args, extra):
        return {"img": args["img"]}
    return {b: fn for b in blocks}


# ---------------------------------------------------------------- merge / keys

def cmd_merge(a):
    from safetensors.torch import load_file, save_file
    src = Path(os.path.expanduser(a.src))
    out = Path(os.path.expanduser(a.out))
    if out.exists() and not a.force:
        print(json.dumps({"out": str(out), "exists": True, "bytes": out.stat().st_size}))
        return 0
    index = src / "diffusion_pytorch_model.safetensors.index.json"
    files = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() \
        else ["diffusion_pytorch_model.safetensors"]
    sd = {}
    for f in files:
        sd.update(load_file(str(src / f)))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    save_file(sd, str(tmp))
    os.replace(tmp, out)
    print(json.dumps({"out": str(out), "tensors": len(sd), "bytes": out.stat().st_size, "shards": files}))
    return 0


def cmd_keys(a):
    import torch
    out = {"case": a.case, "stage": a.stage or a.case, "checks": {}}
    ck = out["checks"]
    comfy = import_comfy(a.models)
    pack = import_pack(a.pack)
    from nkidnn_trn2 import env, moss, moss_te, registry
    from nkidnn.models import moss_image as mi

    # 1. ComfyUI가 MOSS-Image로 읽고 레지스트리가 알아본다
    model, path = load_unet(comfy, a.models)
    entry = registry.find(model.model)
    out["model"] = registry.describe_model(model.model)
    ck["registry_finds_moss"] = entry is not None and entry.name == "MOSS-Image"

    class Fake:
        diffusion_model = object()
    ck["registry_rejects_other"] = registry.find(Fake()) is None

    # 2. state dict: 이름·모양·값이 공식 체크포인트와 같다(rope.bands 제외)
    raw = {k: v.detach() for k, v in model.model.diffusion_model.state_dict().items()}
    out["dit_dtype"] = str(raw["video_embedder.weight"].dtype)
    out["comfy_has_rope_bands"] = "rope.bands" in raw
    sd = moss.normalize_state_dict(raw)
    off = mi.load_official_checkpoint(os.path.join(MOSS, "transformer"))
    off.pop("rope.bands", None)
    ck["keys_equal"] = sorted(sd) == sorted(off)
    out["keys_only_comfy"] = sorted(set(sd) - set(off))[:8]
    out["keys_only_official"] = sorted(set(off) - set(sd))[:8]
    bad = [k for k in off if k in sd and (sd[k].shape != off[k].shape
                                         or not torch.equal(sd[k].to(torch.bfloat16), off[k].to(torch.bfloat16)))]
    ck["values_equal_bf16"] = not bad
    out["values_differ"] = bad[:8]

    # 3. 가중치 지문(공식 파일에서 바로 낸 값과 ComfyUI를 거친 값이 같아야 한다)
    bf = {k: v.to(torch.bfloat16) for k, v in sd.items()}
    fp_comfy = moss.weights_fingerprint(bf)
    fp_off = moss.weights_fingerprint({k: v.to(torch.bfloat16) for k, v in off.items()})
    out["weights_fingerprint"] = fp_off
    ck["fingerprint_same_through_comfy"] = fp_comfy == fp_off
    ck["fingerprint_registered"] = fp_off in moss.BASE_WEIGHTS
    one = dict(bf)
    k0 = "layers.0.proj.ffn_down.weight"
    one[k0] = one[k0].clone()
    one[k0].view(torch.int16)[0, 0] ^= 1                     # 한 원소의 끝자리 하나
    ck["fingerprint_changes_on_one_bit"] = moss.weights_fingerprint(one) != fp_off

    # 4. q/k/v를 합친 파일(repack)을 푼다
    fused = dict(bf)
    for i in range(2):
        q, k, v = (fused.pop(f"layers.{i}.proj.{n}.weight") for n in "qkv")
        fused[f"layers.{i}.proj.qkv.weight"] = torch.cat([q, k, v], dim=0)
    back = moss.normalize_state_dict(fused)
    ck["fused_qkv_split"] = sorted(back) == sorted(bf) and all(torch.equal(back[k], bf[k]) for k in bf)

    # 5. 토큰화: GPU 쪽(HF AutoTokenizer.apply_chat_template)이 남긴 토큰 열과 같다
    tok = moss_te.load_tokenizer(MOSS)
    recs = json.load(open(a.prompts, encoding="utf-8"))["prompts"]
    miss = []
    for r in recs:
        ids, full = moss_te.tokenize(tok, r["text"])
        if ids != [int(i) for i in r["ids"]] or full != int(r["L_untruncated"]):
            miss.append(r["id"])
    out["tokenize_prompts"] = len(recs)
    out["tokenize_mismatch"] = miss
    ck["tokenize_matches_reference"] = not miss and len(recs) >= 10

    # 6. 잡음: ComfyUI RandomNoise(seed)가 기준의 noise.pt와 같다
    import comfy.sample
    noise_bad = []
    for image in a.image:
        rec = torch.load(os.path.join(REF, "img", image, "noise.pt"), map_location="cpu", weights_only=False)
        n = comfy.sample.prepare_noise(torch.zeros_like(rec["noise"]), int(rec["seed"]))
        if not torch.equal(n, rec["noise"]):
            noise_bad.append(image)
    out["noise_mismatch"] = noise_bad
    ck["noise_matches_reference"] = not noise_bad and len(a.image) > 0

    # 7. 공식 스케줄 노드, 옵션 해석, 환경 오류 메시지
    from nkidnn_trn2 import nodes as nk_nodes, runtime
    (sig,) = nk_nodes.NkidnnMossSigmas().sigmas(50, 5.0)
    ts, ref_sig = mi.moss_schedule(50, 5.0)
    ck["sigmas_node"] = torch.equal(sig, ref_sig) and float(sig[0]) == 1.0 and float(sig[-1]) == 0.0
    out["sigmas"] = {"n": int(sig.numel()), "first": float(sig[0]), "second": float(sig[1]), "last": float(sig[-2])}
    ck["parse_blocks"] = nk_nodes.parse_blocks("22, 30") == (22, 30) and nk_nodes.parse_blocks("") == ()
    try:
        entry.resolve_options(runtime.Options(residual="bf16"))
        ck["moss_rejects_bf16_residual"] = False
    except ValueError:
        ck["moss_rejects_bf16_residual"] = True
    ck["moss_auto_is_fp32"] = entry.resolve_options(runtime.Options()).residual == "fp32"
    saved = dict(os.environ)
    try:
        for k in ("NEURON_PLATFORM_TARGET_OVERRIDE", "NEURON_LOGICAL_NC_CONFIG"):
            os.environ.pop(k, None)
        probs = env.problems()
        # 래퍼 스크립트 없이 띄운 ComfyUI에서 노드를 쓰면: 무엇이 빠졌는지와 띄우는 법을 밝힌 오류
        try:
            nk_nodes.NkidnnTrn2Accelerate().patch(model, "auto", "auto", "")
            ck["node_refuses_bad_env"] = False
        except runtime.NkidnnTrn2Error as e:
            ck["node_refuses_bad_env"] = all(s in str(e) for s in ("NEURON_PLATFORM_TARGET_OVERRIDE",
                                                                   "NEURON_LOGICAL_NC_CONFIG", "run_comfyui_trn2.sh"))
    finally:
        os.environ.clear()
        os.environ.update(saved)
    ck["env_problems_named"] = any("NEURON_PLATFORM_TARGET_OVERRIDE" in p for p in probs) \
        and any("NEURON_LOGICAL_NC_CONFIG" in p for p in probs)
    ck["devices_auto"] = [moss.auto_device_indices(n) for n in (1, 2, 3, 4)] == [[0], [0, 1], [0, 2], [0, 2]] \
        and [moss.text_encoder_device_index(n) for n in (1, 2, 3, 4)] == [0, 1, 1, 3]
    need = [k for k in ck if k != "fingerprint_registered" or not a.allow_unregistered]
    out["pass_"] = all(ck[k] for k in need)
    return finish(a, out)


# ---------------------------------------------------------------- native / node / judge

def _inputs(a):
    cap = load_capture(a.image)
    pts = eval_points(cap, sorted({0, 25, 49}))
    pos, _ = load_embeds(a.prompt_id)
    neg, _ = load_embeds("neg_empty")
    other, _ = load_embeds(a.other_prompt_id)
    return cap, pts, pos, neg, other


def cmd_native(a):
    import torch
    comfy = import_comfy(a.models)
    cap, pts, pos, neg, other = _inputs(a)
    cases = {}
    t0 = time.time()
    with torch.inference_mode():
        model, _ = load_unet(comfy, a.models)
        dtype = str(model.model.diffusion_model.dtype)
        name_calls(run_evals(model, [("s0", *pts[0]), ("s49", *pts[49])], 1.0, pos, neg), cases)
        log(f"native: s0, s49 cond done ({time.time() - t0:.0f}s)")
        name_calls(run_evals(model, [("s25", *pts[25])], 3.0, pos, neg), cases)
        log(f"native: s25 cond + uncond done ({time.time() - t0:.0f}s)")
        m = model.clone()
        for b, fn in skip_patch(a.skip).items():
            m.set_model_patch_replace(fn, "dit", "single_block", b)
        name_calls(run_evals(m, [("s25skip_as_cond", *pts[25])], 1.0, neg, neg), cases)
        name_calls(run_evals(model, [("s25other", *pts[25])], 1.0, other, neg), cases)
        log(f"native: skip and other-prompt passes done ({time.time() - t0:.0f}s)")
    # 공식 FP32 캡처와의 차이(네이티브 forward가 공식 forward와 같은 함수인지)
    out = {"case": a.case, "stage": a.stage or a.case, "dit_dtype": dtype, "seconds": round(time.time() - t0, 1),
           "pass_seconds": {k: v["eval_s"] for k, v in cases.items()}}
    f32, b16 = cap["out"]["fp32_c32"], cap["out"]["bf16_c32"]
    vs = {}
    for s in (0, 25, 49):
        si = cap["steps"].index(s)
        vs[f"s{s}:c"] = {"native_vs_official_fp32": rel_l2(cases[f"s{s}:c"]["out"], f32["cond"][si]),
                         "gpu_bf16_vs_fp32": rel_l2(b16["cond"][si], f32["cond"][si])}
    si = cap["steps"].index(25)
    vs["s25skip:u"] = {"native_vs_official_fp32": rel_l2(cases["s25skip_as_cond:c"]["out"], f32["uncond"][si]),
                       "gpu_bf16_vs_fp32": rel_l2(b16["uncond"][si], f32["uncond"][si])}
    vs["s25:u"] = {"native_noskip_vs_official_skip": rel_l2(cases["s25:u"]["out"], f32["uncond"][si])}
    out["vs_official"] = vs
    worst = max(v["native_vs_official_fp32"] for v in vs.values() if "native_vs_official_fp32" in v)
    out["native_vs_official_max"] = worst
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save({"cases": cases, "image": a.image, "skip": list(a.skip), "dit_dtype": dtype, "vs_official": vs}, a.out)
    # 같은 함수면 FP32 반올림 수준(1e-4 아래)이어야 한다
    out["pass_"] = dtype == "torch.float32" and worst <= a.max_native_diff
    return finish(a, out)


def cmd_node(a):
    import torch
    comfy = import_comfy(a.models)
    import_pack(a.pack)
    from nkidnn_trn2 import nodes as nk_nodes, runtime
    cap, pts, pos, neg, other = _inputs(a)
    cases, phases = {}, []
    t0 = time.time()

    def phase(name, model, evals, cfg, p, n):
        c0 = runtime.status(0)["calls_total"]
        t1 = time.time()
        name_calls(run_evals(model, evals, cfg, p, n), cases)
        st = runtime.status(c0)
        phases.append({"phase": name, "seconds": round(time.time() - t1, 2),
                       "calls": [{"ms": c["ms"], "mode": c.get("mode"), "flags": c.get("flags")} for c in st["calls"]]})
        log(f"node: {name} done ({time.time() - t0:.0f}s) {[(c['mode'], c['ms']) for c in phases[-1]['calls']]}")

    # 지원하지 않는 모델은 노드에서 이름을 밝힌 오류로 끝난다(환경은 준비된 상태: 이 걸음은 run.sh 아래에서 돈다)
    class OtherBase:
        diffusion_model = object()

    class OtherPatcher:
        model = OtherBase()
    try:
        nk_nodes.NkidnnTrn2Accelerate().patch(OtherPatcher(), "auto", "auto", "")
        unsupported = "no error"
    except runtime.NkidnnTrn2Error as e:
        unsupported = str(e)

    with torch.inference_mode():
        base, _ = load_unet(comfy, a.models)
        (plain,) = nk_nodes.NkidnnTrn2Accelerate().patch(base, a.devices, "auto", "")
        (skip,) = nk_nodes.NkidnnTrn2Accelerate().patch(base, a.devices, "auto", ",".join(str(b) for b in a.skip))
        phase("s0,s49 cond", plain, [("s0", *pts[0]), ("s49", *pts[49])], 1.0, pos, neg)
        phase("s25 cfg", plain, [("s25", *pts[25])], 3.0, pos, neg)
        # 같은 (x, t)를 다시: 두 번째부터는 조건이 들어올 때 비조건을 다른 코어에서 같이 낸다(바이트가 같아야 한다)
        phase("s25 cfg again", plain, [("s25b", *pts[25]), ("s25c", *pts[25])], 3.0, pos, neg)
        phase("s25 other prompt", plain, [("s25other", *pts[25])], 1.0, other, neg)
        phase("s25 first prompt again", plain, [("s25back", *pts[25])], 1.0, pos, neg)
        phase("s25 cfg, uncond skip", skip, [("s25skip", *pts[25]), ("s25skipb", *pts[25])], 3.0, pos, neg)
    st = runtime.status(0, hashes=True)
    eng = st["engine"] or {}
    info = {"builds": st["builds"], "first_calls": st["first_calls"], "engine": eng, "errors": st["errors"],
            "phases": phases, "seconds": round(time.time() - t0, 1), "state_sha256": st["state_sha256"],
            "unsupported_model_error": unsupported}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save({"cases": cases, "image": a.image, "skip": list(a.skip), "info": info}, a.out)
    print(json.dumps({"out": a.out, "cases": sorted(cases), "builds": len(st["builds"]),
                      "stats": eng.get("stats"), "devices": eng.get("devices"),
                      "first_calls": [(f["x"], f["seconds"]) for f in st["first_calls"]],
                      "seconds": info["seconds"]}))
    return 0


def cmd_judge(a):
    import torch
    out = {"case": a.case, "stage": a.stage or a.case, "expect": "fail" if a.expect_fail else "ok"}
    if not os.path.exists(a.node):
        out.update(error="the node run produced no file", criteria_ok=False, pass_=bool(a.expect_fail))
        return finish(a, out)
    nat = torch.load(a.native, map_location="cpu", weights_only=False)
    nod = torch.load(a.node, map_location="cpu", weights_only=False)
    cap = load_capture(nat["image"])
    N, D = nat["cases"], nod["cases"]
    f32, b16 = cap["out"]["fp32_c32"], cap["out"]["bf16_c32"]
    gpu = {}
    for s in (0, 25, 49):
        si = cap["steps"].index(s)
        gpu[f"s{s}:c"] = rel_l2(b16["cond"][si], f32["cond"][si])
    si25 = cap["steps"].index(25)
    gpu["skip:u"] = rel_l2(b16["uncond"][si25], f32["uncond"][si25])
    rows, crit = {}, {}

    def ratio(name, node_case, native_case, denom, official=None):
        if node_case not in D:
            rows[name] = {"missing": node_case}
            crit[f"ratio:{name}"] = False
            return
        e = rel_l2(D[node_case]["out"], N[native_case]["out"])
        r = {"node_vs_native_fp32": e, "gpu_bf16_vs_fp32": gpu[denom], "ratio": e / gpu[denom],
             "inputs_equal": bool(torch.equal(D[node_case]["x"], N[native_case]["x"])
                                  and torch.equal(D[node_case]["t"], N[native_case]["t"]))}
        if official is not None:
            r["node_vs_official_fp32"] = rel_l2(D[node_case]["out"], official)
            r["ratio_official"] = r["node_vs_official_fp32"] / gpu[denom]
        rows[name] = r
        crit[f"ratio:{name}"] = r["inputs_equal"] and max(r["ratio"], r.get("ratio_official", 0.0)) <= a.max_ratio

    for s in (0, 25, 49):
        ratio(f"cond step {s}", f"s{s}:c", f"s{s}:c", f"s{s}:c", f32["cond"][cap["steps"].index(s)])
    ratio("uncond step 25", "s25:u", "s25:u", "skip:u")
    ratio("uncond step 25, skip", "s25skip:u", "s25skip_as_cond:c", "skip:u", f32["uncond"][si25])
    ratio("other prompt step 25", "s25other:c", "s25other:c", "s25:c")

    def same(name, x, y):
        ok = x in D and y in D and bool(torch.equal(D[x]["out"], D[y]["out"]))
        crit[f"bytes:{name}"] = ok
    same("cond repeated", "s25:c", "s25b:c")
    same("cond repeated 2", "s25:c", "s25c:c")
    same("uncond paired = uncond alone", "s25:u", "s25b:u")
    same("uncond paired 2", "s25:u", "s25c:u")
    same("first prompt after another", "s25:c", "s25back:c")
    same("cond through the skip node", "s25:c", "s25skip:c")
    same("skip uncond paired = alone", "s25skip:u", "s25skipb:u")
    crit["skip changes the uncond pass"] = "s25skip:u" in D and "s25:u" in D \
        and not torch.equal(D["s25skip:u"]["out"], D["s25:u"]["out"])
    info = nod["info"]
    eng = info.get("engine") or {}
    stats = eng.get("stats") or {}
    msg = info.get("unsupported_model_error") or ""
    crit["unsupported model refused by name"] = "is not supported" in msg and "OtherBase" in msg and "Supported:" in msg
    out["state_sha256"] = _c50().compact_hashes(info.get("state_sha256"))
    crit["one build (skip option needs no rebuild)"] = len(info["builds"]) == 1
    crit["no fallback"] = all(not f for f in eng.get("fallbacks", [["?"]]))
    crit["pairing used"] = stats.get("paired_hits", 0) >= 3 and stats.get("paired_misses", 1) == 0
    out["rows"] = {k: {kk: (round(vv, 6) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                   for k, v in rows.items()}
    out["criteria"] = crit
    out["stats"] = stats
    out["devices"] = eng.get("devices")
    out["builds"] = [{"seconds": b["seconds"], "reason": b["reason"]} for b in info["builds"]]
    out["first_calls"] = [{"x": f["x"], "seconds": f["seconds"]} for f in info["first_calls"]]
    out["phases"] = info["phases"]
    out["criteria_ok"] = all(crit.values())
    out["failed"] = sorted(k for k, v in crit.items() if not v)
    out["pass_"] = (not out["criteria_ok"]) if a.expect_fail else out["criteria_ok"]
    return finish(a, out)


# ---------------------------------------------------------------- LoRA(거부 경로)

def cmd_make_lora(a):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    name = "layers.0.proj.ffn_down"
    with safe_open(os.path.expanduser(a.checkpoint), framework="pt") as f:
        w = f.get_tensor(name + ".weight").float()
    g = torch.Generator().manual_seed(0)
    up = torch.randn(w.shape[0], a.rank, generator=g)
    down = torch.randn(a.rank, w.shape[1], generator=g) / w.shape[1] ** 0.5
    up = up * (a.rel * w.norm() / (up @ down).norm())
    base = "diffusion_model." + name
    lora = {base + ".lora_up.weight": up.to(torch.bfloat16).contiguous(),
            base + ".lora_down.weight": down.to(torch.bfloat16).contiguous(), base + ".alpha": torch.tensor(float(a.rank))}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    save_file(lora, a.out)
    print(json.dumps({"out": a.out, "layer": name, "rank": a.rank, "rel": a.rel}))
    return 0


# ---------------------------------------------------------------- 서버 경로

def build_workflow(a, c50):
    with open(a.workflow, encoding="utf-8") as f:
        wf = json.load(f)
    for cls in ("SaveImage", "VAEDecode", "VAELoader"):
        for k in [k for k, v in wf.items() if v.get("class_type") == cls]:
            wf.pop(k)
    nk = c50._by_class(wf, "NkidnnTrn2Accelerate")
    guider = c50._by_class(wf, "CFGGuider")
    lat = c50._by_class(wf, "EmptyFlux2LatentImage")
    noise = c50._by_class(wf, "RandomNoise")
    sig = c50._by_class(wf, "NkidnnMossSigmas")
    samp = c50._by_class(wf, "SamplerCustomAdvanced")
    save = c50._by_class(wf, "SaveLatent")
    pos_id = wf[guider]["inputs"]["positive"][0]
    neg_id = wf[guider]["inputs"]["negative"][0]
    text = a.prompt
    if a.prompt_id:
        recs = {r["id"]: r for r in json.load(open(a.prompts, encoding="utf-8"))["prompts"]}
        text = recs[a.prompt_id]["text"]
    if text is not None:
        wf[pos_id]["inputs"]["text"] = text
    if a.negative is not None:
        wf[neg_id]["inputs"]["text"] = a.negative
    for k, v in (("width", a.width), ("height", a.height), ("batch_size", a.batch)):
        if v is not None:
            wf[lat]["inputs"][k] = v
    if a.seed is not None:
        wf[noise]["inputs"]["noise_seed"] = a.seed
    if a.cfg is not None:
        wf[guider]["inputs"]["cfg"] = a.cfg
    for k, v in (("devices", a.devices), ("residual", a.residual), ("uncond_skip_blocks", a.skip)):
        if v is not None:
            wf[nk]["inputs"][k] = v
    for k, v in (("device", a.te_device), ("model_dir", a.model_dir)):
        if v is not None:
            for i in (pos_id, neg_id):
                wf[i]["inputs"][k] = v
    if a.scheduler:
        # ComfyUI의 스케줄러(예: simple)로 바꾼다. 네이티브 MOSS-Image와 같은 그래프다.
        wf[sig] = {"class_type": "BasicScheduler",
                   "inputs": {"model": [nk, 0], "scheduler": a.scheduler, "steps": a.steps or 50, "denoise": 1.0}}
    else:
        if a.steps is not None:
            wf[sig]["inputs"]["steps"] = a.steps
        if a.shift is not None:
            wf[sig]["inputs"]["shift"] = a.shift
    wf[save]["inputs"]["filename_prefix"] = f"latents/{a.case}"
    if a.lora:
        wf["900"] = {"class_type": "LoraLoaderModelOnly",
                     "inputs": {"model": wf[nk]["inputs"]["model"], "lora_name": a.lora, "strength_model": 1.0}}
        wf[nk]["inputs"]["model"] = ["900", 0]
    if a.bypass_nkidnn:
        wf[guider]["inputs"]["model"] = wf[nk]["inputs"]["model"]
        if a.scheduler:
            wf[sig]["inputs"]["model"] = wf[nk]["inputs"]["model"]
        wf.pop(nk)
    assert samp in wf
    return wf, save


def _latent_of(path):
    import torch
    d = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(d, dict):
        for k in ("latent", "samples", "x"):
            if k in d:
                return d[k].float()
    return d.float()


def cmd_run(a):
    import torch
    c50 = _c50()
    out = {"case": a.case, "stage": a.stage or a.case, "expect": a.expect}
    wf, save_id = build_workflow(a, c50)
    st0 = c50.nk_status(a.server, 0) or {}
    calls0 = st0.get("calls_total", 0)
    builds0 = len(st0.get("builds", []))
    first0 = len(st0.get("first_calls", []))
    t0 = time.time()
    code, resp = c50._http(a.server, "/prompt", {"prompt": wf, "client_id": str(uuid.uuid4())}, timeout=120)
    if code != 200 or not resp or "prompt_id" not in resp:
        out.update(status="rejected", http=code, error=json.dumps(resp)[:2000])
        msg = out["error"]
        out["pass_"] = a.expect == "error" and all(s in msg for s in a.error_contains) and c50.server_alive(a.server)
        return finish(a, out)
    pid = resp["prompt_id"]
    hist = None
    while time.time() - t0 < a.timeout:
        code, h = c50._http(a.server, f"/history/{pid}", timeout=60)
        if code == 200 and h and pid in h:
            s = h[pid].get("status") or {}
            if s.get("status_str") in ("success", "error") or s.get("completed"):
                hist = h[pid]
                break
        time.sleep(1.0)
    out["elapsed_s"] = round(time.time() - t0, 2)
    if hist is None:
        out.update(status="timeout", pass_=False)
        return finish(a, out)
    out["status"] = (hist.get("status") or {}).get("status_str")
    out["error"] = c50._messages_error(hist)
    st1 = c50.nk_status(a.server, calls0, hashes=True) or {}
    out["state_sha256"] = c50.compact_hashes(st1.get("state_sha256"))
    calls = [c for c in st1.get("calls", []) if c["i"] >= calls0]
    # 스텝 하나 = 타임스텝이 같은 연속 호출들(조건, 비조건). 스텝 시간은 그 합이다.
    steps = []
    for c in calls:
        if steps and steps[-1]["t"] == c["t"]:
            steps[-1]["ms"] += c["ms"]
            steps[-1]["modes"].append(c.get("mode"))
        else:
            steps.append({"t": c["t"], "ms": c["ms"], "modes": [c.get("mode")]})
    ms = sorted(s["ms"] for s in steps[2:]) or [None]
    modes = {}
    for c in calls:
        modes[c.get("mode")] = modes.get(c.get("mode"), 0) + 1
    out["dit"] = {"calls": len(calls), "steps": len(steps), "first_steps_ms": [round(s["ms"], 1) for s in steps[:3]],
                  "step_median_ms": ms[len(ms) // 2], "step_last10_mean_ms":
                      round(sum(s["ms"] for s in steps[-10:]) / max(1, len(steps[-10:])), 1) if steps else None,
                  "modes": modes, "context_shapes": sorted({str(c["context"]) for c in calls}),
                  "x_shapes": sorted({str(c["x"]) for c in calls})}
    out["builds_new"] = st1.get("builds", [])[builds0:]
    out["first_calls_new"] = st1.get("first_calls", [])[first0:]
    eng = st1.get("engine") or {}
    out["engine"] = {k: eng.get(k) for k in ("devices", "options", "runner", "stats", "pairing", "uncond_skip",
                                              "fallbacks", "weights")} if eng else None
    out["text_encoder"] = st1.get("text_encoder")
    out["server_alive_after"] = c50.server_alive(a.server)

    lat = None
    if out["status"] == "success":
        files = ((hist.get("outputs") or {}).get(save_id) or {}).get("latents") or []
        if files:
            path = os.path.join(a.output_dir, files[0].get("subfolder", ""), files[0]["filename"])
            lat = c50.load_latent_file(path)
            out.update(latent_file=path, shape=list(lat.shape), finite=bool(torch.isfinite(lat).all()),
                       latent_sha256=sha256_tensor(lat))
            if a.save:
                os.makedirs(os.path.dirname(os.path.abspath(a.save)), exist_ok=True)
                torch.save({"samples": lat, "case": a.case}, a.save)
                out["saved"] = a.save
    checks = {}
    ref_files = [os.path.join(REF, "img", a.ref_image, n) for n in ("fp32_c32.pt", "bf16_c16.pt", "bf16_c32.pt")] \
        if a.ref_image else []
    missing = [p for p in ref_files if not os.path.exists(p)]
    if missing:
        out["reference_missing"] = missing
        checks["reference_present"] = False
    elif lat is not None and a.ref_image:
        d = os.path.join(REF, "img", a.ref_image)
        f32 = _latent_of(os.path.join(d, "fp32_c32.pt"))
        g = {"node_vs_fp32": rel_l2(lat, f32), "gpu_bf16_c16_vs_fp32": rel_l2(_latent_of(os.path.join(d, "bf16_c16.pt")), f32),
             "gpu_bf16_c32_vs_fp32": rel_l2(_latent_of(os.path.join(d, "bf16_c32.pt")), f32)}
        g["ratio"] = g["node_vs_fp32"] / g["gpu_bf16_c16_vs_fp32"]
        if a.ref_script and os.path.exists(a.ref_script):
            s = _latent_of(a.ref_script)
            g["script_vs_fp32"] = rel_l2(s, f32)
            g["script_ratio"] = g["script_vs_fp32"] / g["gpu_bf16_c16_vs_fp32"]
            g["node_vs_script"] = rel_l2(lat, s)
        out["gpu"] = {k: round(v, 6) for k, v in g.items()}
        if a.max_ratio is not None:
            checks["ratio_at_most"] = g["ratio"] <= a.max_ratio
        if a.min_ratio is not None:
            checks["ratio_at_least"] = g["ratio"] >= a.min_ratio
    if lat is not None and a.same_as:
        other = _latent_of(a.same_as)
        out["same_as"] = a.same_as
        out["byte_identical"] = bool(tuple(other.shape) == tuple(lat.shape) and torch.equal(other, lat))
        out["rel_l2"] = rel_l2(lat, other) if tuple(other.shape) == tuple(lat.shape) else None
        checks["byte_identical"] = out["byte_identical"]
        checks["sampled_again"] = len(calls) > 0     # not ComfyUI's cached node output
    if a.require_no_build:
        checks["no_build"] = len(out["builds_new"]) == 0
    if a.require_pairing:
        checks["pairing"] = (out["dit"]["modes"].get("paired", 0) >= len(steps) - 2
                             and ((out["engine"] or {}).get("stats") or {}).get("paired_misses", 1) == 0)
    if a.require_no_pairing:
        checks["no_pairing"] = out["dit"]["modes"].get("paired", 0) == 0
    out["checks"] = checks
    if a.expect == "error":
        msg = out.get("error") or ""
        out["error_missing"] = [s for s in a.error_contains if s not in msg]
        ok = out["status"] == "error" and not out["error_missing"] and out["server_alive_after"]
    else:
        ok = out["status"] == "success" and lat is not None and out.get("finite", False) and all(checks.values())
    out["pass_"] = bool(ok)
    return finish(a, out)


def cmd_summarize(a):
    return _c50().cmd_summarize(a)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--jsonl", default=None)
        sp.add_argument("--case", default="case")
        sp.add_argument("--stage", default=None)

    def lib(sp):
        sp.add_argument("--models", default="/mnt/scratch/comfy_models", help="diffusion_models/가 든 폴더")
        sp.add_argument("--pack", default=os.path.join(REPO, "comfyui"), help="nkidnn_trn2 폴더가 든 폴더")
        sp.add_argument("--image", default="p062_1024x1024_s1003", help="GPU 기준 이미지 폴더(capture.pt)")
        sp.add_argument("--prompt-id", default="p062")
        sp.add_argument("--other-prompt-id", default="p012")
        sp.add_argument("--skip", type=lambda s: [int(v) for v in s.split(",") if v], default=[22])

    sp = sub.add_parser("merge")
    sp.add_argument("--src", default=os.path.join(MOSS, "transformer"))
    sp.add_argument("--out", default=f"/mnt/scratch/comfy_models/diffusion_models/{UNET_NAME}")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(fn=cmd_merge)

    sp = sub.add_parser("keys")
    common(sp)
    sp.add_argument("--models", default="/mnt/scratch/comfy_models")
    sp.add_argument("--pack", default=os.path.join(REPO, "comfyui"))
    sp.add_argument("--prompts", default=DEFAULT_PROMPTS)
    sp.add_argument("--image", action="append", default=[])
    sp.add_argument("--allow-unregistered", action="store_true", help="지문이 moss.BASE_WEIGHTS에 없어도 통과")
    sp.set_defaults(fn=cmd_keys)

    sp = sub.add_parser("native")
    common(sp)
    lib(sp)
    sp.add_argument("--out", required=True)
    sp.add_argument("--max-native-diff", type=float, default=1e-3)
    sp.set_defaults(fn=cmd_native)

    sp = sub.add_parser("node")
    lib(sp)
    sp.add_argument("--devices", default="auto")
    sp.add_argument("--out", required=True)
    sp.set_defaults(fn=cmd_node)

    sp = sub.add_parser("judge")
    common(sp)
    sp.add_argument("--native", required=True)
    sp.add_argument("--node", required=True)
    sp.add_argument("--max-ratio", type=float, default=0.4)
    sp.add_argument("--expect-fail", action="store_true")
    sp.set_defaults(fn=cmd_judge)

    sp = sub.add_parser("make-lora")
    sp.add_argument("--checkpoint", default=f"/mnt/scratch/comfy_models/diffusion_models/{UNET_NAME}")
    sp.add_argument("--out", required=True)
    sp.add_argument("--rank", type=int, default=4)
    sp.add_argument("--rel", type=float, default=0.05)
    sp.set_defaults(fn=cmd_make_lora)

    sp = sub.add_parser("run")
    common(sp)
    sp.add_argument("--server", default="http://127.0.0.1:8188")
    sp.add_argument("--workflow", default=DEFAULT_WORKFLOW)
    sp.add_argument("--output-dir", required=True)
    sp.add_argument("--prompts", default=DEFAULT_PROMPTS)
    sp.add_argument("--prompt-id", default=None)
    sp.add_argument("--prompt", default=None)
    sp.add_argument("--negative", default=None)
    sp.add_argument("--seed", type=int, default=None)
    sp.add_argument("--steps", type=int, default=None)
    sp.add_argument("--shift", type=float, default=None)
    sp.add_argument("--cfg", type=float, default=None)
    sp.add_argument("--width", type=int, default=None)
    sp.add_argument("--height", type=int, default=None)
    sp.add_argument("--batch", type=int, default=None)
    sp.add_argument("--devices", default=None)
    sp.add_argument("--te-device", default=None)
    sp.add_argument("--model-dir", default=None, help="텍스트 인코더 노드의 model_dir(같은 폴더를 다른 표기로 주면 "
                    "ComfyUI가 그래프를 다시 실행한다: 캐시된 노드 출력이 아니라 실제 재실행을 보려고 쓴다)")
    sp.add_argument("--residual", default=None)
    sp.add_argument("--skip", default=None, help="uncond_skip_blocks(빈 문자열이면 건너뛰지 않는다)")
    sp.add_argument("--scheduler", default=None, help="공식 스케줄 노드 대신 ComfyUI BasicScheduler(예: simple)")
    sp.add_argument("--lora", default=None)
    sp.add_argument("--bypass-nkidnn", action="store_true")
    sp.add_argument("--ref-image", default=None, help="GPU 기준 이미지 폴더 이름(fp32_c32.pt, bf16_c16.pt)")
    sp.add_argument("--ref-script", default=None, help="스크립트 경로의 최종 latent(참고)")
    sp.add_argument("--same-as", default=None, help="이 latent와 바이트 동일해야 한다")
    sp.add_argument("--max-ratio", type=float, default=None)
    sp.add_argument("--min-ratio", type=float, default=None)
    sp.add_argument("--save", default=None)
    sp.add_argument("--expect", choices=["ok", "error"], default="ok")
    sp.add_argument("--error-contains", action="append", default=[])
    sp.add_argument("--require-no-build", action="store_true")
    sp.add_argument("--require-pairing", action="store_true")
    sp.add_argument("--require-no-pairing", action="store_true")
    sp.add_argument("--timeout", type=float, default=5400)
    sp.set_defaults(fn=cmd_run)

    sp = sub.add_parser("summarize")
    sp.add_argument("--jsonl", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--logs", default=None)
    sp.add_argument("--expect-stage", action="append")
    sp.add_argument("--expect-case", action="append", help="'단계:경우 이름'. 그 경우의 줄이 없으면 단계 실패")
    sp.add_argument("--extra", action="append")
    sp.set_defaults(fn=cmd_summarize)

    a = p.parse_args()
    try:
        rc = a.fn(a)
    except Exception as e:  # noqa: BLE001 - 판정 걸음이 죽으면 줄이 없는 것이 아니라 실패 줄이 남아야 한다
        if not (getattr(a, "jsonl", None) and getattr(a, "case", None)):
            raise
        import traceback
        traceback.print_exc()
        rc = finish(a, {"case": a.case, "stage": getattr(a, "stage", None) or a.case, "pass_": False,
                        "error": f"driver crashed: {type(e).__name__}: {e}"})
    sys.exit(rc)


if __name__ == "__main__":
    main()
