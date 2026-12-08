"""Runs the DiT of a ComfyUI model on Trn2 through ModelPatcher wrappers.

How a sampling call reaches Trn2 (ComfyUI commit 237920dc):

    samplers._calc_cond_batch -> BaseModel.apply_model    [APPLY_MODEL wrappers]   <- ours: remember (model, patcher)
      -> BaseModel._apply_model -> diffusion_model(xc, t, context=..., control=..., transformer_options=...)
      -> MiniTrainDIT.forward                              [DIFFUSION_MODEL wrappers] <- ours: run on Trn2, do not call
                                                                                          the CPU _forward

The DIFFUSION_MODEL wrapper gets exactly the arguments scripts/remote/11_generate_trn2.py gets when it replaces
diffusion_model.forward, and calls the runner the same way (ContextCache, then MultiCoreDiT). The APPLY_MODEL wrapper
only makes the ModelPatcher in use (BaseModel.current_patcher) visible to it, because the runner must be built from
that patcher's weights.

Weights: ComfyUI applies LoRA and other weight patches to the CPU weights when it loads the model for sampling
(ModelPatcher.load; on --cpu the load is always a full load, so the patches are added in place, not applied lazily per
forward). The runner is built from those patched weights and kept until the patcher's patches_uuid or the node options
change; then it is rebuilt. If the weights are not in that state (lazy lowvram patches, weight hooks, weight wrappers,
object patches inside the diffusion model) the call fails with a message instead of running stale weights.

Nothing falls back to the CPU: an input the runner cannot honour (DiT patches, attention replacement, ControlNet,
other diffusion-model wrappers, extra model inputs) raises NkidnnTrn2Error naming it. ComfyUI reports it as the
prompt's error and the server keeps running.

One runner is alive at a time (it holds the model weights in the HBM of every device it uses).
"""

import collections
import contextlib
import contextvars
import gc
import logging
import math
import re
import threading
import time
import weakref
from dataclasses import asdict, dataclass

import torch

from . import env, registry

logger = logging.getLogger("nkidnn.comfy")

KEY = "nkidnn"
_CALL = contextvars.ContextVar("nkidnn_call", default=None)
_LOCK = threading.RLock()
_BUILD_LOCK = threading.Lock()
_STATE = {
    "engine": None,
    "builds": [],
    "first_calls": [],
    "calls": collections.deque(maxlen=20000),
    "calls_total": 0,
    "errors": collections.deque(maxlen=50),
    "selection": {},
}


class NkidnnTrn2Error(RuntimeError):
    pass


@dataclass(frozen=True)
class Options:
    devices: str = "auto"      # "auto" or "neuron:0,neuron:2"
    residual: str = "bf16"     # "bf16" or "fp32"


def _fail(msg):
    with _LOCK:
        _STATE["errors"].append({"time": time.time(), "message": msg})
    raise NkidnnTrn2Error(msg)


# ---------------------------------------------------------------- node-time checks

def parse_devices(text):
    t = (text or "").strip().replace(" ", "")
    if t in ("", "auto"):
        return "auto"
    parts = t.split(",")
    for p in parts:
        if not re.fullmatch(r"neuron:\d+", p):
            _fail(f"nkiDNN Trn2: devices entry '{p}' is not 'neuron:<n>'. Use 'auto' or a list such as "
                  "'neuron:0,neuron:1'.")
    if len(set(parts)) != len(parts):
        _fail(f"nkiDNN Trn2: devices '{text}' lists a device twice.")
    return ",".join(parts)


def check_ready():
    """Raise with a list of what is missing if this process cannot run the Trn2 path."""
    probs = env.problems()
    try:
        from comfy.cli_args import args
        if not args.cpu:
            probs.append("ComfyUI was not started with --cpu (ComfyUI does not know the neuron device; everything "
                         "except the DiT must stay on the CPU)")
    except ImportError:
        pass
    if probs:
        _fail("nkiDNN Trn2: the environment is not ready:\n - " + "\n - ".join(probs) + "\n" + env.HINT)
    try:
        import torch_neuronx  # noqa: F401
        n = torch.neuron.device_count()
    except Exception as e:  # noqa: BLE001 - report whatever the runtime says
        _fail(f"nkiDNN Trn2: torch_neuronx cannot open the Neuron device ({type(e).__name__}: {e}). "
              "Another process may hold the NeuronCores (cores are owned by one process). " + env.HINT)
    if n == 0:
        _fail("nkiDNN Trn2: no NeuronCore is visible to this process (NEURON_RT_VISIBLE_CORES). " + env.HINT)
    return n


# ---------------------------------------------------------------- attaching to a ModelPatcher

def attach(model, entry, opts):
    """model.clone() with our two wrappers under key 'nkidnn' (replacing an earlier nkiDNN node's wrappers)."""
    from comfy.patcher_extension import WrappersMP

    m = model.clone()
    m.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, KEY)
    m.remove_wrappers_with_key(WrappersMP.DIFFUSION_MODEL, KEY)

    def apply_model_wrapper(executor, *args, **kwargs):
        base = executor.class_obj
        token = _CALL.set((entry, opts, base, getattr(base, "current_patcher", None)))
        try:
            return executor(*args, **kwargs)
        finally:
            _CALL.reset(token)

    def diffusion_model_wrapper(executor, x, timesteps, context, fps=None, padding_mask=None, **kwargs):
        call = _CALL.get()
        if call is None:
            _fail("nkiDNN Trn2: the diffusion model was called outside BaseModel.apply_model; the nkiDNN node only "
                  "handles calls made by a ComfyUI sampler.")
        entry_, opts_, base, patcher = call
        if executor.class_obj is not getattr(base, "diffusion_model", None):
            _fail("nkiDNN Trn2: the diffusion model being called is not the one of the model being sampled.")
        _check_call(patcher, fps, padding_mask, kwargs)
        engine = _get_engine(entry_, base, patcher, opts_)
        return engine.run(x, timesteps, context)

    apply_model_wrapper._nkidnn = True
    diffusion_model_wrapper._nkidnn = True
    m.add_wrapper_with_key(WrappersMP.APPLY_MODEL, KEY, apply_model_wrapper)
    m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, KEY, diffusion_model_wrapper)
    return m


def _check_call(patcher, fps, padding_mask, kwargs):
    from comfy.patcher_extension import WrappersMP

    to = kwargs.get("transformer_options") or {}
    bad = []
    patches = sorted(k for k, v in (to.get("patches") or {}).items() if v)
    if patches:
        bad.append(f"transformer_options['patches'] has {patches} (a node patches the DiT internals, "
                   "e.g. HyperTile, ToMe, attention or block patches)")
    replace = sorted(k for k, v in (to.get("patches_replace") or {}).items() if v)
    if replace:
        bad.append(f"transformer_options['patches_replace'] has {replace} (attention or block replacement, "
                   "e.g. PAG, SAG, skip-layer guidance)")
    wrappers = to.get("wrappers") or {}
    other_dm = sorted(k for k, v in (wrappers.get(WrappersMP.DIFFUSION_MODEL) or {}).items() if v and k != KEY)
    if other_dm:
        bad.append(f"other diffusion-model wrappers {other_dm} would be skipped by the Trn2 runner")
    if "torch.compile" in (wrappers.get(WrappersMP.APPLY_MODEL) or {}):
        bad.append("TorchCompileModel is applied to the same model (it replaces the diffusion model)")
    if kwargs.get("control") is not None:
        bad.append("a ControlNet / control input is set")
    if fps is not None or padding_mask is not None:
        bad.append("fps / padding_mask inputs are set (the Trn2 runner takes an image latent only)")
    extra = sorted(k for k, v in kwargs.items() if k not in ("control", "transformer_options") and v is not None)
    if extra:
        bad.append(f"extra model inputs {extra} that the Trn2 runner does not take")
    if patcher is None:
        bad.append("the model has no current ModelPatcher (not called from a ComfyUI sampler)")
    if bad:
        _fail("nkiDNN Trn2 cannot run this call on Trn2 (and does not fall back to the CPU):\n - " + "\n - ".join(bad)
              + "\nRemove those nodes/inputs, or bypass the nkiDNN Trn2 node to run this graph on the CPU.")


# ---------------------------------------------------------------- weights

def patched_state_dict(base, patcher):
    """The diffusion model's weights with every ComfyUI patch applied, as bf16 CPU copies."""
    m = patcher.model
    if m is not base:
        _fail("nkiDNN Trn2: the current ModelPatcher does not own the model being sampled.")
    if getattr(m, "current_weight_patches_uuid", None) != patcher.patches_uuid:
        _fail("nkiDNN Trn2: the model's weights are not patched for the ModelPatcher in use (ComfyUI has not loaded "
              "it for sampling); refusing to read stale weights.")
    if getattr(m, "model_lowvram", False) or getattr(m, "lowvram_patch_counter", 0):
        _fail("nkiDNN Trn2: the model is partially loaded (lowvram): weight patches are applied per forward, not in "
              "the weights. Run ComfyUI with --cpu (full load).")
    if getattr(patcher, "hook_patches", None):
        _fail("nkiDNN Trn2: weight hooks (scheduled LoRA / hook keyframes) change the weights during sampling; "
              "they are not supported.")
    if getattr(patcher, "weight_wrapper_patches", None):
        _fail("nkiDNN Trn2: weight wrapper patches (functions applied to weights at forward time) are not supported.")
    obj = sorted(k for k in getattr(patcher, "object_patches", {}) if k.startswith("diffusion_model"))
    if obj:
        _fail(f"nkiDNN Trn2: object patches inside the diffusion model {obj} are not supported.")
    weight_fns = [n for n, mod in base.diffusion_model.named_modules()
                  if getattr(mod, "weight_function", None) or getattr(mod, "bias_function", None)]
    if weight_fns:
        _fail(f"nkiDNN Trn2: modules {weight_fns[:4]} apply weight functions at forward time; not supported.")
    out = {}
    for k, v in base.diffusion_model.state_dict().items():
        if type(v) is not torch.Tensor and not isinstance(v, torch.nn.Parameter):
            _fail(f"nkiDNN Trn2: weight '{k}' is a {type(v).__name__} (quantized checkpoint); load the bf16/fp32 "
                  "checkpoint instead.")
        if not v.dtype.is_floating_point:
            _fail(f"nkiDNN Trn2: weight '{k}' has dtype {v.dtype}; only floating-point checkpoints are supported.")
        out[k] = v.detach().to(device="cpu", dtype=torch.bfloat16, copy=True)
    return out


# ---------------------------------------------------------------- runner cache

class Engine:
    def __init__(self, entry, opts, key, base, multi, devices_info, build_s):
        from nkidnn.models.multicore import ContextCache

        self.entry, self.opts, self.key = entry, opts, key
        self.base_ref = weakref.ref(base)
        self.multi = multi
        self.contexts = ContextCache(multi)
        self.devices_info = devices_info
        self.build_s = build_s
        self.seen = set()
        self.created = time.time()

    def info(self):
        return {"model": self.entry.name, "patches_uuid": self.key[2], "options": asdict(self.opts),
                "runner": self.entry.describe(self.opts), "devices": list(self.multi.devices),
                "prefer": list(self.multi.prefer), "devices_info": self.devices_info, "build_s": self.build_s,
                "seen_shapes": sorted([list(a), list(b) if b else None] for a, b in self.seen),
                "context_builds": self.contexts.misses, "context_shapes": self.contexts.shapes}

    def _call(self, x, timesteps, context):
        kv = self.contexts.get(context)          # cross-attention K/V per prompt (as the script)
        return self.multi(x, timesteps, kv)

    def run(self, x, timesteps, context):
        if context is None:
            _fail("nkiDNN Trn2: the model was called without a text context.")
        shape_key = (tuple(x.shape), tuple(context.shape))
        t0 = time.time()
        if shape_key not in self.seen:
            per_dev = math.ceil(x.shape[0] / len(self.multi.devices))
            est = self.entry.compile_estimate_s(tuple(x.shape), per_dev)
            what = (f"loading kernels for latent {list(x.shape)} with context {list(context.shape)} "
                    f"on {len(self.multi.devices)} device(s)")
            logger.info("nkiDNN Trn2: first call: %s. If this size was never compiled on this machine, compiling "
                        "takes roughly %d min (about %d s; one time, cached on disk afterwards); a cached size takes "
                        "seconds.", what, max(1, round(est / 60)), est)
            with _heartbeat(what):
                out = self._call(x, timesteps, context)
            dt = time.time() - t0
            with _LOCK:
                self.seen.add(shape_key)
                _STATE["first_calls"].append({"time": time.time(), "x": list(x.shape), "context": list(context.shape),
                                              "seconds": round(dt, 2), "estimate_s": round(est)})
            logger.info("nkiDNN Trn2: first call for latent %s done in %.1f s", list(x.shape), dt)
        else:
            out = self._call(x, timesteps, context)
        ms = (time.time() - t0) * 1000.0
        with _LOCK:
            i = _STATE["calls_total"]
            _STATE["calls_total"] = i + 1
            _STATE["calls"].append({"i": i, "time": time.time(), "ms": round(ms, 2), "x": list(x.shape),
                                    "context": list(context.shape),
                                    "t": [round(float(v), 6) for v in timesteps.flatten()[:8].tolist()]})
        return out

    def close(self):
        try:
            self.multi.close()
        except Exception:  # noqa: BLE001
            logger.exception("nkiDNN Trn2: closing the previous runner failed")


@contextlib.contextmanager
def _heartbeat(what, every=30.0):
    stop = threading.Event()
    t0 = time.time()

    def beat():
        while not stop.wait(every):
            logger.info("nkiDNN Trn2: still %s (%d s so far)", what, time.time() - t0)
    th = threading.Thread(target=beat, name="nkidnn-heartbeat", daemon=True)
    th.start()
    try:
        yield
    finally:
        stop.set()
        th.join(timeout=2)


def _make_multi(entry, make_runner, opts):
    import torch_neuronx  # noqa: F401
    from nkidnn.models.multicore import MultiCoreDiT

    n = torch.neuron.device_count()
    if opts.devices != "auto":
        devices = opts.devices.split(",")
        for d in devices:
            if int(d.split(":")[1]) >= n:
                _fail(f"nkiDNN Trn2: device {d} does not exist; this process sees {n} device(s) "
                      f"(neuron:0..neuron:{n - 1}, set by NEURON_RT_VISIBLE_CORES).")
        return MultiCoreDiT(make_runner, devices), {"mode": "list", "devices": devices}
    devices = [f"neuron:{i}" for i in range(n)]
    if n <= 2:
        # Nothing to choose: with NEURON_RT_VISIBLE_CORES=1-2 the two devices are on different dies.
        return MultiCoreDiT(make_runner, devices), {"mode": "auto", "devices": devices, "calibrated": False}
    sel = _STATE["selection"].get(tuple(devices))
    if sel is not None:
        multi = MultiCoreDiT(make_runner, sel["devices"])
        multi.prefer = list(sel["prefer"])
        multi.calibration = sel["calibration"]
        return multi, {"mode": "auto", "calibrated": True, "reused": True, **sel}
    # As scripts/remote/24_soak.py --devices auto: time every device alone, keep the fastest two on different dies.
    multi = MultiCoreDiT(make_runner, devices)
    logger.info("nkiDNN Trn2: devices=auto: timing %d devices alone to keep the fastest two on different dies "
                "(about %d s, once per process)", n, n * 15)
    with _heartbeat("timing devices"):
        multi.calibrate(*entry.calibration_inputs())
        chosen = multi.select(2)
    sel = {"devices": chosen, "prefer": list(multi.prefer), "calibration": multi.calibration}
    with _LOCK:
        _STATE["selection"][tuple(devices)] = sel
    logger.info("nkiDNN Trn2: devices=auto picked %s (%s)", chosen,
                ", ".join(f"{c['device']} {c['sustained_ms']} ms die {c['die']}" for c in multi.calibration))
    return multi, {"mode": "auto", "calibrated": True, "reused": False, **sel}


def _current(key, base):
    eng = _STATE["engine"]
    if eng is not None and eng.key == key and eng.base_ref() is base:
        return eng
    return None


def _get_engine(entry, base, patcher, opts):
    key = (entry.name, id(base), str(patcher.patches_uuid), opts)
    with _LOCK:
        eng = _current(key, base)
    if eng is not None:
        return eng
    # Building takes seconds to a minute. _BUILD_LOCK serializes builds; _LOCK (read by /nkidnn/status on the
    # server's event loop) is only held for the short state changes.
    with _BUILD_LOCK:
        with _LOCK:
            eng = _current(key, base)
            if eng is not None:
                return eng
            old = _STATE["engine"]
            _STATE["engine"] = None
        if old is None:
            reason = "first use"
        elif old.base_ref() is not base:
            reason = "different model"
        elif old.key[2] != key[2]:
            reason = "weight patches changed (patches_uuid)"
        else:
            reason = "node options changed"
        if old is not None:
            logger.info("nkiDNN Trn2: releasing the previous runner (%s)", reason)
            old.close()
            del old
            gc.collect()
        t0 = time.time()
        logger.info("nkiDNN Trn2: building the %s runner (%s; options %s)", entry.name, reason, asdict(opts))
        with _heartbeat(f"building the {entry.name} runner"):
            sd = patched_state_dict(base, patcher)
            make_runner = entry.runner_factory(sd, opts)
            multi, devices_info = _make_multi(entry, make_runner, opts)
            del sd, make_runner
        build_s = round(time.time() - t0, 2)
        eng = Engine(entry, opts, key, base, multi, devices_info, build_s)
        with _LOCK:
            _STATE["engine"] = eng
            _STATE["builds"].append({"time": time.time(), "reason": reason, "model": entry.name,
                                     "patches_uuid": key[2], "options": asdict(opts),
                                     "devices": list(multi.devices), "seconds": build_s})
        logger.info("nkiDNN Trn2: runner ready on %s in %.1f s", list(multi.devices), build_s)
        return eng


def release():
    """Drop the runner (frees its device memory)."""
    with _BUILD_LOCK:
        with _LOCK:
            eng = _STATE["engine"]
            _STATE["engine"] = None
        if eng is not None:
            eng.close()
            del eng
            gc.collect()


def status(since=0):
    with _LOCK:
        eng = _STATE["engine"]
        return {
            "env_problems": env.problems(),
            "env_warnings": env.warnings(),
            "supported_models": registry.supported(),
            "engine": eng.info() if eng is not None else None,
            "builds": list(_STATE["builds"]),
            "first_calls": list(_STATE["first_calls"]),
            "calls_total": _STATE["calls_total"],
            "calls": [c for c in _STATE["calls"] if c["i"] >= since],
            "errors": list(_STATE["errors"]),
            "selection": {",".join(k): {"devices": v["devices"], "prefer": v["prefer"],
                                         "calibration": v["calibration"]}
                          for k, v in _STATE["selection"].items()},
        }
