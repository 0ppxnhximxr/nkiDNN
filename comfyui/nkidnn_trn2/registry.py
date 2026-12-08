"""Which ComfyUI models the node can run on Trn2, and how to build the runner for each.

A model is recognised by the exact classes ComfyUI built for it (the BaseModel subclass and its diffusion_model). A
subclass or a look-alike is not accepted: its forward can differ from what our runner computes, and running it anyway
would be silently wrong. Each entry says how to turn the patched CPU weights into a runner (runner_factory) and what
inputs to use when timing devices (calibration_inputs).

To add a model (for example MOSS-Image) write a module like anima.py and call register() from it.
"""

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class ModelEntry:
    name: str
    base_model: str                 # qualified class name of comfy BaseModel subclass, e.g. "comfy.model_base.Anima"
    diffusion_model: str            # qualified class name of base_model.diffusion_model
    runner_factory: Callable        # (state_dict bf16 on CPU, Options) -> zero-arg callable that builds one CPU runner
    calibration_inputs: Callable    # () -> (x, timesteps, context) CPU tensors for MultiCoreDiT.calibrate
    compile_estimate_s: Callable    # (x_shape, per_device_batch) -> rough first-compile seconds for a new size
    describe: Callable              # (Options) -> dict of the runner configuration, for logs and /nkidnn/status


_ENTRIES = []


def qualname(cls):
    return f"{cls.__module__}.{cls.__qualname__}"


def register(entry: ModelEntry):
    for i, e in enumerate(_ENTRIES):
        if e.name == entry.name:
            _ENTRIES[i] = entry
            return
    _ENTRIES.append(entry)


def find(base_model):
    """The entry for this comfy BaseModel, or None."""
    bm = qualname(type(base_model))
    dm = qualname(type(getattr(base_model, "diffusion_model", None)))
    for e in _ENTRIES:
        if e.base_model == bm and e.diffusion_model == dm:
            return e
    return None


def describe_model(base_model):
    return f"{qualname(type(base_model))} / {qualname(type(getattr(base_model, 'diffusion_model', None)))}"


def supported():
    return [f"{e.name} ({e.base_model} / {e.diffusion_model})" for e in _ENTRIES]
