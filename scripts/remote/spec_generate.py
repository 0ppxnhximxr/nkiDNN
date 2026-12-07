"""L-T4 검증: Anima 기준 프롬프트(seed 42, 30스텝, CFG 4.5, 1024²)를 KernelDiT와 명세 기반 실행기로 각각 뽑아 최종
latent를 바이트 대조한다. 인스턴스에서 돈다.

샘플러·텍스트 인코더는 ComfyUI 노드를 CPU에서 그대로 쓴다(04_capture_reference.py, 11_generate_trn2.py와 같다). DiT만
바꿔 끼운다. CFG의 조건·비조건(배치 2)은 MultiCoreDiT로 장치마다 하나씩 나눈다(--devices. 같은 장치를 두 번 주면 한
논리 코어에 실행기 둘을 올려 같은 나누기를 한다. 통과 하나의 계산은 장치와 무관하다). VAE 복호는 하지 않는다.

    NKIDNN_SRC=~/nkidnn/link/src bash ~/nkidnn/remote/corerun.sh 2 bash ~/nkidnn/remote/run.sh \\
        ~/nkidnn/link/remote/spec_generate.py run --runner spec --residual bf16 --out ~/nkidnn/out/link/l_t4/gen_spec_bf16.pt
    ... compare <a.pt> <b.pt>     최종 latent 바이트 대조(종료 코드 0이면 같다)
"""

import argparse
import importlib.util
import json
import os
import sys
import time

import torch

SRC = os.path.abspath(os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/src")))
sys.path.insert(0, SRC)
HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cmd_run(a):
    import torch_neuronx  # noqa: F401
    from safetensors.torch import load_file

    ref04 = _load("capture_reference", "04_capture_reference.py")
    chk = _load("spec_runner_check", "spec_runner_check.py")
    from nkidnn.models import cosmos_predict2 as cp2
    from nkidnn.models.multicore import ContextCache, MultiCoreDiT

    devices = a.devices.split(",")
    nodes = ref04.import_comfy()
    times, call_ms = {}, []
    with torch.inference_mode():
        (model,) = nodes.UNETLoader().load_unet(ref04.UNET_NAME, "default")
        (clip,) = nodes.CLIPLoader().load_clip(ref04.CLIP_NAME, "stable_diffusion")
        (positive,) = nodes.CLIPTextEncode().encode(clip, ref04.PROMPT)
        (negative,) = nodes.CLIPTextEncode().encode(clip, ref04.NEGATIVE)
        (latent,) = nodes.EmptyLatentImage().generate(a.size, a.size, 1)
        t0 = time.time()
        sd = cp2.strip_state_dict_prefix(load_file(chk.MODEL))
        multi = MultiCoreDiT(lambda: chk.build(a.runner, sd, a.residual), devices)
        contexts = ContextCache(multi)
        times["build_s"] = round(time.time() - t0, 1)

        def forward(x, timesteps, context=None, **kwargs):
            tc = time.time()
            out = multi(x, timesteps, contexts.get(context))
            call_ms.append(round((time.time() - tc) * 1000, 1))
            return out

        model.model.diffusion_model.forward = forward
        t0 = time.time()
        (samples,) = nodes.KSampler().sample(model, a.seed, a.steps, a.cfg, "euler", "simple", positive, negative,
                                             latent, denoise=1.0)
        times["sample_s"] = round(time.time() - t0, 1)
    lat = samples["samples"].detach().float().clone()
    os.makedirs(os.path.dirname(os.path.abspath(os.path.expanduser(a.out))), exist_ok=True)
    torch.save({"samples": lat, "runner": a.runner, "residual": a.residual, "devices": devices, "seed": a.seed,
                "steps": a.steps, "cfg": a.cfg}, os.path.expanduser(a.out))
    r0 = multi.runners[0]
    info = {"runner": a.runner, "residual": a.residual, "devices": devices, "times": times, "dit_calls": len(call_ms),
            "dit_call_ms_first3": call_ms[:3],
            "dit_call_ms_steady_median": sorted(call_ms[3:])[len(call_ms[3:]) // 2] if len(call_ms) > 3 else None,
            "context_shapes": contexts.shapes, "finite": bool(torch.isfinite(lat).all()),
            "summary": r0.summary() if hasattr(r0, "summary") else None,
            "fallback_ops": sorted(str(op) for op in torch_neuronx.get_fallback_ops())}
    ref_dir = os.path.expanduser("~/nkidnn/out/reference")
    for name in ("fp32", "bf16"):
        p = os.path.join(ref_dir, f"anima_{name}_latent.pt")
        if os.path.exists(p):
            ref = torch.load(p)["samples"]
            info[f"vs_cpu_{name}_latent_rel_l2"] = ((lat[:1] - ref).norm() / ref.norm()).item()
    multi.close()
    print(json.dumps(info, indent=1, default=str))
    return 0 if info["finite"] else 1


def cmd_compare(a):
    x = torch.load(os.path.expanduser(a.a))
    y = torch.load(os.path.expanduser(a.b))
    la, lb = x["samples"], y["samples"]
    same = la.dtype == lb.dtype and la.shape == lb.shape and bool(
        torch.equal(la.contiguous().reshape(-1).view(torch.uint8), lb.contiguous().reshape(-1).view(torch.uint8)))
    d = (la.float() - lb.float())
    print(json.dumps({"a": [x["runner"], x["residual"]], "b": [y["runner"], y["residual"]], "bytes_equal": same,
                      "rel_l2": (d.norm() / lb.float().norm()).item(), "max_abs": d.abs().max().item()}))
    return 0 if same else 1


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--runner", choices=["kernel", "spec"], required=True)
    r.add_argument("--residual", choices=["bf16", "fp32"], default="bf16")
    r.add_argument("--devices", default="neuron:0,neuron:0")
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--steps", type=int, default=30)
    r.add_argument("--cfg", type=float, default=4.5)
    r.add_argument("--size", type=int, default=1024)
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    a = p.parse_args()
    return cmd_run(a) if a.cmd == "run" else cmd_compare(a)


if __name__ == "__main__":
    sys.exit(main())
