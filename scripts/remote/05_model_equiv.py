"""독립 구현(nkidnn.models.cosmos_predict2)을 ComfyUI의 Anima와 대조한다. 인스턴스에서 실행한다.

    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/05_model_equiv.py --stage cpu
    NEURON_RT_VISIBLE_CORES=1 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/05_model_equiv.py --stage neuron

cpu 단계: 같은 가중치·입력으로 두 구현을 FP32 CPU에서 돌려 최종 출력과 블록 중간값을
비교한다. ComfyUI 쪽도 이 프로세스에서 SDPA 어텐션으로 돌린다. 이어서 LLM 어댑터 경로,
그리고 난수 가중치의 작은 변형 설정(LoRA 없음, 블록별 절대 위치 임베딩, 영상 입력, 시간축
패치 등)으로 다른 분기도 대조한다.

neuron 단계: 독립 구현을 BF16으로 neuron 장치에서 eager로 돌려 저장된 FP32 기준과 비교하고,
호출당 시간과 CPU 폴백 연산 목록을 출력한다.
"""

import argparse
import inspect
import json
import math
import os
import sys
import time

import torch

COMFY = os.path.expanduser("~/ComfyUI")
SRC = os.path.expanduser("~/nkidnn/src")
MODEL = os.path.expanduser("~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")
OUT = os.path.expanduser("~/nkidnn/out")

sys.path.insert(0, SRC)
from nkidnn.models import cosmos_predict2 as cp2  # noqa: E402

TOL = 1e-5


def log(*a):
    print(*a, flush=True)


def load_checkpoint():
    from safetensors.torch import load_file
    return cp2.strip_state_dict_prefix(load_file(MODEL))


def compare(out, ref):
    o = out.detach().cpu().double()
    r = ref.detach().cpu().double()
    d = o - r
    return {
        "rel_l2": (d.norm() / r.norm()).item(),
        "max_abs": d.abs().max().item(),
        "ref_absmax": r.abs().max().item(),
        "ref_rms": r.pow(2).mean().sqrt().item(),
    }


# --------------------------------------------------------------------------- ComfyUI 기준


def import_comfy():
    sys.path.insert(0, COMFY)
    import comfy.cli_args
    # 라이브러리로 쓸 때는 model_management를 불러오기 전에 켜야 한다(02_dit_check.py 참고)
    comfy.cli_args.args.cpu = True
    comfy.cli_args.args.use_pytorch_cross_attention = True
    import comfy.ldm.modules.attention as attn
    name = getattr(attn.optimized_attention, "__name__", str(attn.optimized_attention))
    if name != "attention_pytorch":
        raise SystemExit(f"ComfyUI attention backend is {name}, expected attention_pytorch (SDPA)")
    log("ComfyUI attention backend:", name)


def build_reference(sd, dtype):
    import comfy.model_detection
    import comfy.ops
    from comfy.ldm.anima.model import Anima
    from comfy.ldm.cosmos.predict2 import MiniTrainDIT

    cfg = comfy.model_detection.detect_unet_config(sd, "")
    if not cfg or cfg.get("image_model") != "anima":
        raise SystemExit(f"unexpected model config: {cfg}")
    allowed = set(inspect.signature(MiniTrainDIT.__init__).parameters)
    kwargs = {k: v for k, v in cfg.items() if k in allowed}
    ref = Anima(**kwargs, device="cpu", dtype=dtype, operations=comfy.ops.disable_weight_init)
    missing, unexpected = ref.load_state_dict(sd, strict=False)
    params = {n for n, _ in ref.named_parameters()}
    missing_params = [k for k in missing if k in params]
    if missing_params or unexpected:
        raise SystemExit(f"reference load: missing params {missing_params[:5]}, unexpected {unexpected[:5]}")
    return ref.eval(), kwargs


def randomize_(module, seed):
    """ComfyUI 모듈은 초기화를 건너뛰므로(빈 텐서) 결정적 난수로 채운다."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            if p.ndim == 1 and "norm" in name:
                p.copy_(1 + 0.1 * torch.randn(p.shape, generator=g))
            elif p.ndim == 1:
                p.copy_(0.02 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(torch.randn(p.shape, generator=g) / math.sqrt(p.shape[-1]))


def param_state_dict(module):
    names = {n for n, _ in module.named_parameters()}
    return {k: v for k, v in module.state_dict().items() if k in names}


# --------------------------------------------------------------------------- 대조 실행


def hook_blocks(blocks, idxs, store):
    handles = []
    for i in idxs:
        def fn(mod, args, out, i=i):
            # ComfyUI는 [B, T, H, W, D], 독립 구현은 [B, L, D]. 같은 (t, h, w) 순서로 편다.
            store[i] = out.detach().reshape(out.shape[0], -1, out.shape[-1]).clone()
        handles.append(blocks[i].register_forward_hook(fn))
    return handles


def run_pair(name, ref, ours, idxs, x, t, ctx, **kw):
    sr, so = {}, {}
    handles = hook_blocks(ref.blocks, idxs, sr) + hook_blocks(ours.blocks, idxs, so)
    try:
        with torch.inference_mode():
            t0 = time.perf_counter()
            out_r = ref(x, t, ctx, **kw)
            t_ref = time.perf_counter() - t0
            t0 = time.perf_counter()
            out_o = ours(x, t, ctx, **kw)
            t_ours = time.perf_counter() - t0
    finally:
        for h in handles:
            h.remove()
    res = {"input": list(x.shape), "comfy_s": round(t_ref, 2), "ours_s": round(t_ours, 2),
           "final": compare(out_o, out_r)}
    for i in idxs:
        res[f"block_{i}"] = compare(so[i], sr[i])
    log(f"[{name}] x={list(x.shape)} comfy {t_ref:.1f}s ours {t_ours:.1f}s  "
        f"final rel_l2={res['final']['rel_l2']:.3e} max_abs={res['final']['max_abs']:.3e}")
    for i in idxs:
        c = res[f"block_{i}"]
        log(f"    after block {i:2d}: rel_l2={c['rel_l2']:.3e} max_abs={c['max_abs']:.3e} "
            f"(residual absmax {c['ref_absmax']:.1f}, rms {c['ref_rms']:.2f})")
    return res, out_o


def modulation_stats(model, t, dtype=torch.float32):
    """블록 변조값 범위. 커널 작성용 참고치."""
    stats = {}
    with torch.inference_mode():
        emb, lora = model.embed_timestep(t, dtype)
        for i in (0, len(model.blocks) // 2 - 1, len(model.blocks) - 1):
            blk = model.blocks[i]
            for half in ("self_attn", "cross_attn", "mlp"):
                shift, scale, gate = getattr(blk, half).modulation(emb, lora)
                stats[f"block{i}.{half}"] = {
                    "shift_absmax": shift.abs().max().item(),
                    "scale_min": scale.min().item(), "scale_max": scale.max().item(),
                    "gate_absmax": gate.abs().max().item(),
                }
    return stats


def check_state_dict(ours, sd):
    res = ours.load_state_dict(sd, strict=True)
    own = ours.state_dict()
    info = {
        "strict_load_missing": list(res.missing_keys),
        "strict_load_unexpected": list(res.unexpected_keys),
        "num_checkpoint_keys": len(sd),
        "state_dict_keys_equal": set(own) == set(sd),
        "state_dict_shapes_equal": all(own[k].shape == sd[k].shape for k in sd if k in own),
        "params_billion": round(sum(p.numel() for p in ours.parameters()) / 1e9, 3),
    }
    log("state dict:", json.dumps(info))
    if info["strict_load_missing"] or info["strict_load_unexpected"] or not info["state_dict_keys_equal"]:
        raise SystemExit("state dict mismatch")
    return info


def variant_dit_tests():
    """난수 가중치의 작은 설정으로 Anima가 쓰지 않는 분기를 대조한다."""
    import comfy.ops
    from comfy.ldm.cosmos.predict2 import MiniTrainDIT

    results = {}
    base = dict(pos_emb_cls="rope3d", pos_emb_learnable=True, pos_emb_interpolation="crop",
                concat_padding_mask=True, out_channels=16, mlp_ratio=4.0, max_img_h=64, max_img_w=64,
                max_frames=16, device="cpu", dtype=torch.float32, operations=comfy.ops.disable_weight_init)
    variants = {
        # 영상(T=3), 프레임별 timestep, LoRA 없음, 블록별 절대 위치 임베딩, fps 변조, 홀수 크기(원형 패딩)
        "video_nolora_extrapos_fps": dict(
            ref=dict(in_channels=17, patch_spatial=2, patch_temporal=1, model_channels=256, num_blocks=3,
                     num_heads=4, crossattn_emb_channels=96, use_adaln_lora=False,
                     rope_h_extrapolation_ratio=2.0, rope_w_extrapolation_ratio=2.0,
                     rope_t_extrapolation_ratio=5.0 / 6.0, extra_per_block_abs_pos_emb=True,
                     rope_enable_fps_modulation=True),
            ours=dict(patch_spatial=2, patch_temporal=1, rope_extrapolation=(2.0, 2.0, 5.0 / 6.0),
                      rope_fps_modulation=True),
            x=(2, 17, 3, 9, 11), t=(2, 3), ctx=(2, 20, 96), fps=16.0),
        # 시간축 패치 2, T=3(시간축 원형 패딩), AdaLN-LoRA
        "patch_t2_lora": dict(
            ref=dict(in_channels=16, patch_spatial=2, patch_temporal=2, model_channels=192, num_blocks=2,
                     num_heads=3, crossattn_emb_channels=64, use_adaln_lora=True, adaln_lora_dim=32,
                     rope_enable_fps_modulation=False),
            ours=dict(patch_spatial=2, patch_temporal=2, rope_extrapolation=(1.0, 1.0, 1.0)),
            x=(2, 16, 3, 8, 6), t=(2,), ctx=(2, 7, 64), fps=None),
    }
    for vi, (name, v) in enumerate(variants.items()):
        ref = MiniTrainDIT(**base, **v["ref"]).eval()
        randomize_(ref, 100 + vi)
        sd = param_state_dict(ref)
        ours = cp2.build_model(sd, dtype=torch.float32, **v["ours"])
        g = torch.Generator().manual_seed(200 + vi)
        x = torch.randn(v["x"], generator=g)
        t = torch.rand(v["t"], generator=g)
        ctx = torch.randn(v["ctx"], generator=g)
        nb = len(ours.blocks)
        res, _ = run_pair(f"variant {name}", ref, ours, list(range(nb)), x, t, ctx, fps=v["fps"])
        res["config"] = {k: (str(val) if k == "llm_adapter" else val)
                         for k, val in ours.cfg.__dict__.items()}
        results[name] = res
    return results


def variant_adapter_tests():
    from comfy.ldm.anima.model import LLMAdapter
    import comfy.ops

    results = {}
    variants = {
        "layernorm_inproj_masks": dict(source_dim=80, target_dim=96, model_dim=128, num_layers=2,
                                       num_heads=4, use_self_attn=True, layer_norm=True),
        "rmsnorm_no_selfattn": dict(source_dim=80, target_dim=128, model_dim=128, num_layers=2,
                                    num_heads=2, use_self_attn=False, layer_norm=False),
    }
    for vi, (name, kw) in enumerate(variants.items()):
        ref = LLMAdapter(**kw, device="cpu", dtype=torch.float32, operations=comfy.ops.disable_weight_init).eval()
        randomize_(ref, 300 + vi)
        sd = {"llm_adapter." + k: v for k, v in param_state_dict(ref).items()}
        acfg = cp2._adapter_config_from_state_dict(sd)
        ours = cp2.LLMAdapter(acfg)
        ours.load_state_dict({k[len("llm_adapter."):]: v for k, v in sd.items()}, strict=True)
        ours.eval()
        g = torch.Generator().manual_seed(400 + vi)
        src = torch.randn(2, 33, kw["source_dim"], generator=g)
        ids = torch.randint(0, 32128, (2, 21), generator=g)
        tmask = smask = None
        if vi == 0:
            tmask = torch.ones(2, 21, dtype=torch.bool)
            tmask[1, 15:] = False
            smask = torch.ones(2, 33, dtype=torch.bool)
            smask[0, 20:] = False
        with torch.inference_mode():
            out_r = ref(src, ids, target_attention_mask=tmask, source_attention_mask=smask)
            out_o = ours(src, ids, target_mask=tmask, source_mask=smask)
        res = {"config": acfg.__dict__, "out": compare(out_o, out_r)}
        log(f"[variant adapter {name}] rel_l2={res['out']['rel_l2']:.3e} max_abs={res['out']['max_abs']:.3e}")
        results[name] = res
    return results


def stage_cpu(args):
    import_comfy()
    log(f"torch {torch.__version__}, threads {torch.get_num_threads()}")
    t0 = time.time()
    sd = load_checkpoint()
    log(f"checkpoint loaded: {len(sd)} tensors, {time.time() - t0:.1f}s")

    t0 = time.time()
    ours = cp2.build_model(sd, dtype=torch.float32)
    log(f"ours built: {time.time() - t0:.1f}s")
    log("ours config:", json.dumps({k: (str(v) if k == "llm_adapter" else v) for k, v in ours.cfg.__dict__.items()}))
    report = {"state_dict": check_state_dict(ours, sd), "config": ours.cfg.__dict__.copy()}
    report["config"]["llm_adapter"] = ours.cfg.llm_adapter.__dict__ if ours.cfg.llm_adapter else None

    t0 = time.time()
    ref, ref_cfg = build_reference(sd, torch.float32)
    log(f"reference built: {time.time() - t0:.1f}s; comfy config {json.dumps(ref_cfg)}")
    del sd

    nb = len(ours.blocks)
    idxs = [0, nb // 2 - 1, nb - 1]
    cases = {}

    # 1) latent 64 batch 1, 2) latent 128 batch 2: 저장된 입력
    for tag in ("64_b1", "128_b2"):
        saved = torch.load(os.path.join(OUT, f"ref_{tag}.pt"))
        res, out_o = run_pair(f"latent {tag}", ref, ours, idxs, saved["x"], saved["t"], saved["ctx"])
        res["ours_vs_saved_out_fp32"] = compare(out_o, saved["out_fp32"])
        log(f"    (info) ours vs saved out_fp32 (other attention backend): "
            f"rel_l2={res['ours_vs_saved_out_fp32']['rel_l2']:.3e}")
        cases[f"latent_{tag}"] = res
        if tag == "64_b1":
            report["modulation_stats_t%.2f" % saved["t"][0].item()] = modulation_stats(ours, saved["t"])

    # 3) 정사각형이 아닌 latent 96x160 batch 1
    g = torch.Generator().manual_seed(1)
    x = torch.randn(1, 16, 1, 96, 160, generator=g)
    t = torch.tensor([0.35])
    ctx = torch.randn(1, 512, 1024, generator=g)
    cases["latent_96x160_b1"], _ = run_pair("latent 96x160 b1", ref, ours, idxs, x, t, ctx)

    # 4) LLM 어댑터 경로: context는 텍스트 인코더 hidden state, t5xxl_ids는 어댑터 query 토큰
    g = torch.Generator().manual_seed(2)
    x = torch.randn(2, 16, 1, 64, 64, generator=g)
    t = torch.tensor([0.9, 0.15])
    src = torch.randn(2, 300, 1024, generator=g)
    ids = torch.randint(0, 32128, (2, 120), generator=g, dtype=torch.int64)
    w = 0.75 + 0.5 * torch.rand(2, 120, 1, generator=g)
    adapter = {}
    with torch.inference_mode():
        for wname, ww in (("no_weights", None), ("with_weights", w)):
            a_r = ref.preprocess_text_embeds(src, ids, t5xxl_weights=ww)
            a_o = ours.encode_context(src, ids, ww)
            adapter[f"adapter_out_{wname}"] = compare(a_o, a_r)
            adapter[f"adapter_out_{wname}"]["shape"] = list(a_o.shape)
            log(f"[adapter only {wname}] out {list(a_o.shape)} rel_l2={adapter[f'adapter_out_{wname}']['rel_l2']:.3e} "
                f"max_abs={adapter[f'adapter_out_{wname}']['max_abs']:.3e}")
    adapter["dit_with_adapter"], _ = run_pair("dit + adapter latent 64 b2", ref, ours, idxs, x, t, src,
                                              t5xxl_ids=ids, t5xxl_weights=w)
    cases["adapter"] = adapter

    del ref, ours
    report["cases"] = cases
    report["variants_dit"] = variant_dit_tests()
    report["variants_adapter"] = variant_adapter_tests()

    worst = max(
        [c["final"]["rel_l2"] for k, c in cases.items() if k != "adapter"]
        + [cases["adapter"]["dit_with_adapter"]["final"]["rel_l2"],
           cases["adapter"]["adapter_out_no_weights"]["rel_l2"],
           cases["adapter"]["adapter_out_with_weights"]["rel_l2"]]
        + [v["final"]["rel_l2"] for v in report["variants_dit"].values()]
        + [v["out"]["rel_l2"] for v in report["variants_adapter"].values()]
    )
    report["worst_rel_l2"] = worst
    report["pass"] = worst <= TOL
    log(f"worst rel_l2 = {worst:.3e} -> {'PASS' if worst <= TOL else 'FAIL'} (tol {TOL:g})")
    with open(os.path.join(OUT, "model_equiv_cpu.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)
    if not report["pass"]:
        sys.exit(1)


def stage_neuron(args):
    import torch_neuronx

    log(f"torch {torch.__version__}, torch-neuronx {torch_neuronx.__version__}, "
        f"neuron devices {torch.neuron.device_count()}, "
        f"NEURON_RT_VISIBLE_CORES={os.environ.get('NEURON_RT_VISIBLE_CORES')}")
    saved = torch.load(os.path.join(OUT, "ref_128_b1.pt"))
    sd = load_checkpoint()
    model = cp2.build_model(sd, dtype=torch.bfloat16)
    del sd
    t0 = time.time()
    model = model.to("neuron")
    log(f"moved weights to neuron: {time.time() - t0:.1f}s")

    x = saved["x"].to("neuron", torch.bfloat16)
    t = saved["t"].to("neuron")
    ctx = saved["ctx"].to("neuron", torch.bfloat16)
    sync = getattr(getattr(torch, "neuron", None), "synchronize", None)

    with torch.inference_mode():
        t0 = time.perf_counter()
        out = model(x, t, ctx).float().cpu()
        warm = time.perf_counter() - t0
        log(f"warm-up call (includes op compilation): {warm:.1f}s")
        ms, ms_with_copy = [], []
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            y = model(x, t, ctx)
            if sync is not None:
                sync()
            t1 = time.perf_counter()
            out = y.float().cpu()
            t2 = time.perf_counter()
            ms.append((t1 - t0) * 1e3)
            ms_with_copy.append((t2 - t0) * 1e3)

    result = {
        "neuron_bf16_vs_fp32": compare(out, saved["out_fp32"]),
        "neuron_bf16_vs_cpu_bf16": compare(out, saved["out_cpu_bf16"]),
        "finite": bool(torch.isfinite(out).all()),
        "warmup_s": warm,
        "sync": "torch.neuron.synchronize" if sync is not None else "none (copy to host is the sync)",
        "ms_per_call": ms,
        "ms_per_call_incl_copy_to_host": ms_with_copy,
        "ms_mean": sum(ms) / len(ms),
        "ms_median": sorted(ms)[len(ms) // 2],
    }
    try:
        result["fallback_ops"] = sorted(str(op) for op in torch_neuronx.get_fallback_ops())
    except Exception as exc:
        result["fallback_ops_error"] = f"{type(exc).__name__}: {exc}"
    log(json.dumps(result, indent=2))
    with open(os.path.join(OUT, "model_equiv_neuron_128_b1.json"), "w") as f:
        json.dump(result, f, indent=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["cpu", "neuron"], required=True)
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.stage == "cpu":
        stage_cpu(args)
    else:
        stage_neuron(args)


if __name__ == "__main__":
    main()
