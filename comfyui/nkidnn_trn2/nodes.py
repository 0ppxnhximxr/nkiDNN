"""The ComfyUI nodes.

NkidnnTrn2Accelerate        MODEL -> MODEL (a clone whose DiT runs on Trn2). Anima, MOSS-Image.
NkidnnTrn2MossTextEncode    text -> CONDITIONING with the MOSS-Image text encoder (Qwen3.5-9B) on Trn2.
NkidnnMossSigmas            SIGMAS of the official MOSS-Image pipeline (for SamplerCustomAdvanced).
"""

import re

from . import registry, runtime


def parse_blocks(text):
    """'22' or '22, 30' -> (22, 30). Empty -> ()."""
    t = (text or "").strip()
    if not t:
        return ()
    parts = [p for p in re.split(r"[,\s]+", t) if p]
    if not all(p.isdigit() for p in parts):
        runtime._fail(f"nkiDNN Trn2: uncond_skip_blocks '{text}' is not a list of block numbers (e.g. '22').")
    return tuple(sorted({int(p) for p in parts}))


class NkidnnTrn2Accelerate:
    DESCRIPTION = ("Run this model's diffusion transformer on AWS Trainium2 with nkiDNN kernels. Put it between the "
                   "model loader (and any LoRA loaders) and the sampler. The sampler and VAE stay on the CPU. "
                   "Supported models: Anima, MOSS-Image. The first image at a new size compiles kernels (minutes, "
                   "once).")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "devices": ("STRING", {
                    "default": "auto",
                    "tooltip": "'auto': pick two of the visible NeuronCores on different dies (the CFG pair runs one "
                               "pass per core). Anima times the cores once and keeps the fastest two; MOSS-Image "
                               "takes neuron:0 and neuron:2. Or a list such as 'neuron:0,neuron:1' (indices inside "
                               "NEURON_RT_VISIBLE_CORES).",
                }),
                "residual": (["auto", "bf16", "fp32"], {
                    "default": "auto",
                    "tooltip": "Residual stream precision in device memory. auto: the precision the model was "
                               "checked with (Anima bf16, as its reference implementation; MOSS-Image fp32). For "
                               "Anima, fp32 halves the per-pass error at almost no cost.",
                }),
            },
            "optional": {
                "uncond_skip_blocks": ("STRING", {
                    "default": "",
                    "tooltip": "MOSS-Image only. Blocks the unconditional (negative prompt) pass skips. Empty: none, "
                               "which is what ComfyUI's own MOSS-Image does. '22': what the official MOSS-Image "
                               "pipeline does.",
                }),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "nkiDNN"

    def patch(self, model, devices, residual, uncond_skip_blocks=""):
        runtime.check_ready()
        entry = registry.find(model.model)
        if entry is None:
            runtime._fail(f"nkiDNN Trn2: model {registry.describe_model(model.model)} is not supported. "
                          f"Supported: {'; '.join(registry.supported())}. Bypass this node to run it on the CPU.")
        if residual not in ("auto", "bf16", "fp32"):
            runtime._fail(f"nkiDNN Trn2: residual must be 'auto', 'bf16' or 'fp32', not {residual!r}.")
        opts = runtime.Options(devices=runtime.parse_devices(devices), residual=residual,
                               uncond_skip=parse_blocks(uncond_skip_blocks))
        try:
            opts = entry.resolve_options(opts)
        except ValueError as e:
            runtime._fail(f"nkiDNN Trn2: {e}")
        return (runtime.attach(model, entry, opts),)


class NkidnnTrn2MossTextEncode:
    DESCRIPTION = ("Encode a prompt for MOSS-Image with its text encoder (Qwen3.5-9B) on AWS Trainium2. Tokenizes as "
                   "the official pipeline does. The encoder is loaded on first use and stays on its NeuronCore. Use "
                   "one node for the prompt and one (empty text is the official default) for the negative prompt.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"multiline": True, "default": "", "dynamicPrompts": True}),
            },
            "optional": {
                "model_dir": ("STRING", {
                    "default": "",
                    "tooltip": "Folder with the official MOSS-Image download (text_encoder/ and tokenizer/). Empty: "
                               "the NKIDNN_MOSS_DIR environment variable, or ~/models/moss_image.",
                }),
                "device": ("STRING", {
                    "default": "auto",
                    "tooltip": "'auto': a visible NeuronCore the DiT node's 'auto' leaves free (with four visible: "
                               "neuron:3). Or 'neuron:<n>'. The encoder needs about 13 GiB of that core's 24 GiB.",
                }),
            },
        }

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "encode"
    CATEGORY = "nkiDNN"

    def encode(self, text, model_dir="", device="auto"):
        from . import moss_te

        runtime.check_ready()
        cond = moss_te.encode(text, model_dir, device)
        return ([[cond, {}]],)


class NkidnnMossSigmas:
    DESCRIPTION = ("The sigma schedule of the official MOSS-Image pipeline: flow shift, each step snapped to the "
                   "training grid. Connect to SamplerCustomAdvanced with the euler sampler and a CFGGuider (the "
                   "official defaults are 50 steps, shift 5, CFG 3).")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "steps": ("INT", {"default": 50, "min": 1, "max": 1000}),
                "shift": ("FLOAT", {"default": 5.0, "min": 0.01, "max": 100.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("SIGMAS",)
    FUNCTION = "sigmas"
    CATEGORY = "nkiDNN"

    def sigmas(self, steps, shift):
        from nkidnn.models import moss_image as mi

        _, sigmas = mi.moss_schedule(int(steps), float(shift))
        return (sigmas,)


NODE_CLASS_MAPPINGS = {
    "NkidnnTrn2Accelerate": NkidnnTrn2Accelerate,
    "NkidnnTrn2MossTextEncode": NkidnnTrn2MossTextEncode,
    "NkidnnMossSigmas": NkidnnMossSigmas,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "NkidnnTrn2Accelerate": "Trn2 Accelerate (nkiDNN)",
    "NkidnnTrn2MossTextEncode": "MOSS-Image Text Encode on Trn2 (nkiDNN)",
    "NkidnnMossSigmas": "MOSS-Image Official Sigmas (nkiDNN)",
}
