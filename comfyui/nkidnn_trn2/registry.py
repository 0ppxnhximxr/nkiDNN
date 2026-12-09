"""Which ComfyUI models the node can run on Trn2, and how to build the runner for each.

A model is recognised by the exact classes ComfyUI built for it (the BaseModel subclass and its diffusion_model). A
subclass or a look-alike is not accepted: its forward can differ from what our runner computes, and running it anyway
would be silently wrong. Each entry says how to turn the patched CPU weights into a runner (runner_factory), how to
read the arguments ComfyUI passes to that model's forward (bind_call), which node options it takes (resolve_options),
and which engine drives the runner (make_engine; None is runtime.Engine, the batched engine Anima uses).

To add a model write a module like anima.py or moss.py and call register() from it.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Optional


@dataclass
class Call:
    """One call of the diffusion model, as the DIFFUSION_MODEL wrapper received it."""
    x: Any                          # latent, CPU
    timesteps: Any                  # what ComfyUI passes as the model's timestep (after model_sampling.timestep)
    context: Any                    # text conditioning, CPU
    transformer_options: dict = field(default_factory=dict)
    control: Any = None
    rejected: list = field(default_factory=list)   # inputs the Trn2 runner cannot honour, as messages
    options: Any = None             # the Options of the node this call came through (set by the wrapper)


@dataclass(frozen=True)
class ModelEntry:
    name: str
    base_model: str                 # qualified class name of comfy BaseModel subclass, e.g. "comfy.model_base.Anima"
    diffusion_model: str            # qualified class name of base_model.diffusion_model
    runner_factory: Callable        # (state_dict bf16 on CPU, Options) -> zero-arg callable that builds one CPU runner
    describe: Callable              # (Options) -> dict of the runner configuration, for logs and /nkidnn/status
    bind_call: Callable             # (args, kwargs of the model's forward) -> Call
    resolve_options: Callable       # (Options) -> Options with this model's defaults; ValueError on unsupported values
    calibration_inputs: Optional[Callable] = None   # runtime.Engine: () -> (x, timesteps, context) for calibrate
    compile_estimate_s: Optional[Callable] = None   # runtime.Engine: (x_shape, per_device_batch) -> seconds
    # (state_dict, Options) -> anything; raises to refuse the weights. Runs before the loaded runner is released, so a
    # refused graph does not cost the runner that is already there. Its result goes to make_engine as `checked`.
    check_weights: Optional[Callable] = None
    make_engine: Optional[Callable] = None          # (entry, opts, key, base, state_dict, checked) -> engine; None: Engine
    engine_options: Optional[Callable] = None       # (Options) -> the part a runner is built from; None: all of it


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
