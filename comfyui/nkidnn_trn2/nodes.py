"""The ComfyUI node: MODEL in, MODEL out (a clone whose DiT runs on Trn2)."""

from . import registry, runtime


class NkidnnTrn2Accelerate:
    DESCRIPTION = ("Run this model's diffusion transformer on AWS Trainium2 with nkiDNN kernels. Put it between the "
                   "model loader (and any LoRA loaders) and the sampler. Text encoder, sampler and VAE stay on the "
                   "CPU. Supported models: Anima. The first image at a new size compiles kernels (minutes, once).")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "devices": ("STRING", {
                    "default": "auto",
                    "tooltip": "'auto': use the visible NeuronCores; with more than two, time them once and keep "
                               "the fastest two on different dies (the CFG pair runs one pass per core). Or a list "
                               "such as 'neuron:0,neuron:1' (indices inside NEURON_RT_VISIBLE_CORES).",
                }),
                "residual": (["bf16", "fp32"], {
                    "default": "bf16",
                    "tooltip": "Residual stream precision in device memory. bf16 matches the reference "
                               "implementation; fp32 halves the per-pass error at almost no cost.",
                }),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "nkiDNN"

    def patch(self, model, devices, residual):
        runtime.check_ready()
        entry = registry.find(model.model)
        if entry is None:
            runtime._fail(f"nkiDNN Trn2: model {registry.describe_model(model.model)} is not supported. "
                          f"Supported: {'; '.join(registry.supported())}. Bypass this node to run it on the CPU.")
        if residual not in ("bf16", "fp32"):
            runtime._fail(f"nkiDNN Trn2: residual must be 'bf16' or 'fp32', not {residual!r}.")
        opts = runtime.Options(devices=runtime.parse_devices(devices), residual=residual)
        return (runtime.attach(model, entry, opts),)


NODE_CLASS_MAPPINGS = {"NkidnnTrn2Accelerate": NkidnnTrn2Accelerate}
NODE_DISPLAY_NAME_MAPPINGS = {"NkidnnTrn2Accelerate": "Trn2 Accelerate (nkiDNN)"}
