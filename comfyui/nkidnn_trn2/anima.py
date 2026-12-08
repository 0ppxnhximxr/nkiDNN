"""Anima (circlestone-labs/Anima, Cosmos-Predict2 DiT + LLM adapter) on the nkiDNN kernel runner.

The runner configuration is the final one of scripts/remote/11_generate_trn2.py --runner (its argument defaults):
KernelDiT with per-block attention constants (window 59), one kernel per block, fused cross-attention half, compiled
edge stages. residual="fp32" uses the path that supports an fp32 residual stream (kernel_edges=True), which is
11_generate_trn2.py --runner --kernel-edges --residual fp32. Do not change these here without changing the script:
the node is checked byte for byte against it.
"""

import torch

from .registry import ModelEntry, register

# 11_generate_trn2.py --runner defaults (--constants block --window 59 --chain block, compiled edges, fused cross).
RUNNER_CONFIG = {"constants": "block", "window": 59.0, "chain": "block", "compile_edges": True, "fused_cross": True,
                 "fp8_ffn": None}


def runner_kwargs(opts):
    kw = dict(RUNNER_CONFIG)
    if opts.residual == "fp32":
        kw.update(kernel_edges=True, residual="fp32")
    else:
        kw.update(kernel_edges=False)
    return kw


def runner_factory(state_dict, opts):
    from nkidnn.models import cosmos_predict2 as cp2
    from nkidnn.models.runner import KernelDiT
    from nkidnn.quant.permute import apply_orders

    kw = runner_kwargs(opts)

    def make_runner():
        # KernelDiT moves the block weights out of the reference model, so every device gets a fresh one (as the script).
        ref_model = apply_orders(cp2.build_model(state_dict, dtype=torch.bfloat16), None, None)
        return KernelDiT(ref_model, **kw)
    return make_runner


def calibration_inputs():
    # Same as scripts/remote/24_soak.py --devices auto: one 1024x1024 sample, t=0.7, a 512-token context.
    g = torch.Generator().manual_seed(0)
    return (torch.randn(1, 16, 1, 128, 128, generator=g), torch.full((1,), 0.7),
            torch.randn(1, 512, 1024, generator=g))


def compile_estimate_s(x_shape, per_device_batch):
    # Measured first compiles (CLAUDE.md): 512x512 ~40 s, 832x1216 ~150 s, 1024x1024 ~190 s, 1536x1536 ~600 s at
    # batch 1 per core; batch 2 per core ~500 s at 1024x1024. A rough line through those points.
    tokens = (x_shape[-2] // 2) * (x_shape[-1] // 2)
    est = max(40.0, 0.068 * tokens - 30.0)
    return est * (1.0 + 1.6 * max(0, per_device_batch - 1))


def describe(opts):
    return {"model": "Anima", "runner": "KernelDiT", **runner_kwargs(opts)}


register(ModelEntry(name="Anima", base_model="comfy.model_base.Anima", diffusion_model="comfy.ldm.anima.model.Anima",
                    runner_factory=runner_factory, calibration_inputs=calibration_inputs,
                    compile_estimate_s=compile_estimate_s, describe=describe))
