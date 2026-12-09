"""MOSS-Image (OpenMOSS-Team/MOSS-Image-Base) on the nkiDNN spec runner.

What ComfyUI calls (comfy/ldm/moss_image/model.py, commit 237920dc) and what the runner takes:

    MOSSImage._forward(x [B, 128, H, W], timestep [B], context [B, L, 4096], transformer_options, ...)
    SpecRunner.forward_cpu(x [1, 128, H, W], timesteps [1], TextContext, skip_blocks=())

- The latent layout is the same (tokens are x.flatten(2), row-major; sequence [image | text]; RoPE: the image sits
  at f = text length with centered rows and columns).
- ComfyUI passes the timestep as sigma in 0..1 (model_sampling multiplier 1.0) and the model multiplies by 1000
  inside its sinusoid. The runner takes the official unit (sigma x 1000), so the call is forwarded with t x 1000.
- The text is used at its true length, without padding. A prompt pair of different lengths therefore arrives as two
  calls per step (cond, then uncond), each of batch 1, not as one batch of two.
- The runner configuration is the one the Trn2 path was verified with on 32 reference images
  (scripts/remote/moss_trn2_generate.py): fp32 residual stream, one attention window constant for 40 blocks with
  blocks 40 and 41 on the general path, text length rounded up to a multiple of 128 with a key mask.

Two cores per step. A pass is batch 1 on one logical core, and the two calls of a step come one after the other, so
taken literally a CFG step would cost two passes in a row. The engine pairs them instead: when a call is followed by
another with the same latent and timestep (the uncond pass), it remembers that pair, and from the next step on it
starts the follower on the second core while the leader runs. When the follower call arrives and its inputs are
exactly the ones used (same latent bytes, timestep, context bytes and options) it gets that result; otherwise the
result is dropped and the call runs normally. Outputs are the same bytes either way. NKIDNN_COMFY_PAIRING=0 turns
pairing off (both passes then run in sequence).

Weights. The attention window constant is not derived from the weights: it was measured on MOSS-Image-Base
(scores of 92 passes; margins of about 29 nats on both sides). Outside the window the kernel output is wrong without
an error, so the engine only runs weights it knows the measurement holds for: the checkpoint's weights after ComfyUI
patches must be the MOSS-Image-Base weights (BASE_WEIGHTS). A LoRA, a fine-tune or a re-quantized file is refused.

Not supported (each is an error naming it, never a CPU fallback): reference latents / image edit (ref_latents,
ref_kv), context_attention_bias (prompt weights), control adapters (a widened video_embedder), rope_options
(Scale ROPE), and whatever runtime._check_call refuses for every model.
"""

import collections
import hashlib
import logging
import os
import re
import time
import weakref
from dataclasses import asdict, replace

import torch

from . import runtime
from .registry import Call, ModelEntry, register

logger = logging.getLogger("nkidnn.comfy")

# scripts/remote/moss_trn2_generate.py make_multi (--buckets 128): the configuration the image checks ran with.
RUNNER_CONFIG = {"residual": "fp32", "constants": "shared", "buckets": 128}
TIME_FACTOR = 1000.0            # comfy.ldm.flux.layers.timestep_embedding(time_factor=1000); ours takes sigma x 1000
MAX_CONTEXTS = 8                # prepared text contexts kept (per engine, across devices)
MAX_PAIRS = 8
MAX_MISSES = 3                  # consecutive wrong predictions before pairing pauses (until a pair is seen again)
# Per-timestep modulation vectors and per-(size, text length) RoPE tables the wiring keeps on the device; a
# long-lived server would otherwise grow them without bound (about 1 MB per timestep, 2 to 10 MB per table).
MAX_TIMESTEPS = 256
MAX_ROPE = 8

# weights_fingerprint() -> what it is. The weights the attention window measurement holds for
# (scripts/remote/51_comfy_moss_check.py keys prints the value for a checkpoint).
BASE_WEIGHTS = {
    "5ff20cf2028982c41e0a03f29c52a441fdb7d2d2cc1cc9c88b006183f4c5a875":
        "OpenMOSS-Team/MOSS-Image-Base transformer (bf16, 463 tensors)",
}


# ---------------------------------------------------------------- weights

def normalize_state_dict(sd):
    """ComfyUI's diffusion_model state dict -> official names. Repacked files fuse q/k/v into one matrix
    (layers.N.proj.qkv.weight, rows [q | k | v]); split it back. rope.bands is a constant table every
    implementation rebuilds, not a weight; it is dropped."""
    out = {}
    for k, v in sd.items():
        if k == "rope.bands":
            continue
        m = re.fullmatch(r"layers\.(\d+)\.proj\.qkv\.weight", k)
        if m:
            if v.shape[0] % 3:
                runtime._fail(f"nkiDNN Trn2: '{k}' has {v.shape[0]} rows, not three equal parts.")
            for name, part in zip("qkv", v.chunk(3, dim=0)):
                out[f"layers.{m.group(1)}.proj.{name}.weight"] = part
        else:
            out[k] = v
    return out


def weights_fingerprint(sd):
    """sha256 over (name, shape, sum and sum of squares of the bf16 bit patterns as integers) of every tensor.

    Integer sums are exact and do not depend on summation order or thread count, so the same weights give the same
    value on every machine; any LoRA or fine-tune changes it."""
    h = hashlib.sha256()
    for k in sorted(sd):
        v = sd[k]
        if v.dtype != torch.bfloat16:
            v = v.to(torch.bfloat16)
        bits = v.contiguous().view(torch.int16)
        s1 = int(bits.sum(dtype=torch.int64))
        s2 = int((bits.to(torch.int32) ** 2).sum(dtype=torch.int64))
        h.update(f"{k}|{tuple(v.shape)}|{s1}|{s2}\n".encode())
    return h.hexdigest()


def runner_kwargs(opts):
    kw = dict(RUNNER_CONFIG)
    kw["residual"] = opts.residual
    return kw


def check_weights(state_dict, opts=None):
    """Refuse (NkidnnTrn2Error) weights the runner cannot run -> (state dict in official names, config,
    fingerprint). The runtime calls this before it releases a runner that is already loaded."""
    from nkidnn.models import moss_image as mi

    sd = normalize_state_dict(state_dict)
    try:
        cfg = mi.config_from_state_dict(sd)
        mi.official_to_ours(sd)                      # KeyError on a key the runner does not know
    except KeyError as e:
        runtime._fail(f"nkiDNN Trn2: this is not a MOSS-Image checkpoint the runner knows ({e}).")
    out_ch = sd["final_linear_video.weight"].shape[0]
    if cfg.latent_channels != out_ch:
        runtime._fail(f"nkiDNN Trn2: video_embedder takes {cfg.latent_channels} channels but the model outputs "
                      f"{out_ch}: a control adapter checkpoint (widened embedder) is not supported.")
    fp = weights_fingerprint(sd)
    if fp not in BASE_WEIGHTS:
        runtime._fail(
            "nkiDNN Trn2: these are not the MOSS-Image-Base weights (a LoRA, a fine-tune or another file changed "
            f"them; fingerprint {fp[:16]}). The Trn2 attention kernels use a fixed window constant that was measured "
            "on the base weights, and outside that window their output is wrong without an error, so other weights "
            "are refused until the window is checked at run time. Remove the LoRA, or bypass the nkiDNN Trn2 node.")
    return sd, cfg, fp


def runner_factory(state_dict, opts, checked=None):
    from nkidnn.models import moss_image as mi
    from nkidnn.models.specs.moss_wiring import MossWiring, moss_runner

    sd, cfg, fp = checked if checked is not None else check_weights(state_dict, opts)
    kw = runner_kwargs(opts)

    def make_runner():
        # MossWiring moves the block weights out of the reference model, so every device gets a fresh one.
        ref = mi.build_model(cfg, device="meta")
        ref.load_official_state_dict(sd, assign=True)
        ref = ref.eval().requires_grad_(False)
        return moss_runner(MossWiring(ref, **kw))
    make_runner.cfg = cfg
    make_runner.fingerprint = fp
    return make_runner


# ---------------------------------------------------------------- devices

def auto_device_indices(n):
    """DiT devices for devices='auto' with n visible NeuronCores. No timing run (four MOSS runners are 38 GiB of
    weights to upload): with NEURON_RT_VISIBLE_CORES=0-3 (LNC 2) devices 0 and 2 are on different dies, which is
    what a CFG pair needs; with two visible cores there is nothing to choose."""
    if n <= 1:
        return [0]
    if n == 2:
        return [0, 1]
    return [0, 2]


def text_encoder_device_index(n):
    """The device the Trn2 text encoder node uses for device='auto': one the DiT's auto choice leaves free, if any
    (the text encoder is 12.9 GiB and one DiT runner 9.5 GiB of the 24 GiB a logical core has)."""
    free = [i for i in range(n) if i not in auto_device_indices(n)]
    return free[-1] if free else n - 1


def pick_devices(devices_opt):
    import torch_neuronx  # noqa: F401

    n = torch.neuron.device_count()
    if devices_opt != "auto":
        devices = devices_opt.split(",")
        for d in devices:
            if int(d.split(":")[1]) >= n:
                runtime._fail(f"nkiDNN Trn2: device {d} does not exist; this process sees {n} device(s) "
                              f"(neuron:0..neuron:{n - 1}, set by NEURON_RT_VISIBLE_CORES).")
        return devices, {"mode": "list", "devices": devices}
    devices = [f"neuron:{i}" for i in auto_device_indices(n)]
    return devices, {"mode": "auto", "devices": devices, "calibrated": False, "visible": n}


# ---------------------------------------------------------------- engine

def context_fingerprint(ctx):
    c = ctx.detach()
    return (tuple(c.shape), float(c.sum(dtype=torch.float64)), float(c.abs().max()),
            float(c.reshape(-1)[::97].abs().sum(dtype=torch.float64)))


def compile_estimate_s(tokens):
    """Rough seconds to compile the block kernels of a new sequence length when nothing is cached (two kernels:
    window path and general path; compile-time barrier check plus the first load. Measured on a 12 vCPU host:
    4224 tokens about 520 s each, 6144 about 750 s, 8192 about 1600 s; longer sequences compile as separate
    stage kernels, about 1500 s in all)."""
    if tokens > 8800:
        return 1500.0
    per_kernel = 0.125 * tokens if tokens <= 6144 else 0.2 * tokens
    return 2.0 * per_kernel


class MossEngine:
    def __init__(self, entry, opts, key, base, state_dict, checked=None):
        import torch_neuronx  # noqa: F401
        from nkidnn.models.multicore import MultiCoreDiT

        make_runner = runner_factory(state_dict, opts, checked)
        devices, info = pick_devices(opts.devices)
        self.entry, self.opts, self.key = entry, opts, key
        self.base_ref = weakref.ref(base)
        self.cfg = make_runner.cfg
        self.fingerprint = make_runner.fingerprint
        self.last_skip = ()
        self.multi = MultiCoreDiT(make_runner, devices, dtype=torch.float32)
        self.devices_info = info
        self.build_s = 0.0
        self.created = time.time()
        self.pairing = len(devices) >= 2 and os.environ.get("NKIDNN_COMFY_PAIRING", "1") != "0"
        self._kv = collections.OrderedDict()          # (context fingerprint, device index) -> TextContext
        self._seen = set()                            # (device index, latent shape, text bucket length)
        self._pairs = collections.OrderedDict()       # (leader fingerprint, flag) -> follower
        self._last = None                             # the previous batch-1 call, if it ran as a leader
        self._spec = None                             # a follower result computed ahead of its call
        self._misses = 0
        self.stats = {"calls": 0, "passes": 0, "paired_hits": 0, "paired_started": 0, "paired_misses": 0,
                      "context_builds": 0}
        self.context_shapes = []

    # ---- status

    def device_names(self):
        return [str(d) for d in self.multi.devices]

    def info(self):
        wirings = [r.wiring for r in self.multi.runners]
        return {"model": self.entry.name, "patches_uuid": self.key[2], "options": asdict(self.opts),
                "runner": self.entry.describe(self.opts), "devices": self.device_names(),
                "prefer": list(self.multi.prefer), "devices_info": self.devices_info, "build_s": self.build_s,
                "seen_shapes": sorted([d, list(s), b] for d, s, b in self._seen),
                "context_builds": self.stats["context_builds"], "context_shapes": self.context_shapes,
                "weights": self.fingerprint, "pairing": self.pairing, "stats": dict(self.stats),
                "uncond_skip": list(self.last_skip),
                "timestep_cache": [len(getattr(w, "_tmod_cache", ())) for w in wirings],
                "fallbacks": [[list(map(str, f)) for f in r.fallbacks()] for r in self.multi.runners]}

    def state_hashes(self):
        return self.multi.state_hashes((repr(fp), dev, kv) for (fp, dev), kv in self._kv.items())

    def close(self):
        self._spec = self._last = None
        self._kv.clear()
        self._pairs.clear()
        try:
            self.multi.close()
        except Exception:  # noqa: BLE001
            logger.exception("nkiDNN Trn2: closing the previous runner failed")

    # ---- one call of the model

    def run(self, call):
        x, t, ctx = call.x, call.timesteps, call.context
        self._validate(x, t, ctx)
        B = x.shape[0]
        skip = self._skip(call.options)
        flags = self._flags(call.transformer_options, B, skip)
        t = t.reshape(-1).to(torch.float32)
        if t.shape[0] == 1 and B > 1:
            t = t.expand(B)
        t0 = time.time()
        if B == 1:
            out, mode = self._run_one(x, t, ctx, flags[0], _job_options(flags[0], skip))
        else:
            n = len(self.multi.devices)
            count = collections.Counter()
            jobs = []
            for b in range(B):
                dev = (flags[b] + count[flags[b]]) % n          # rows of one prompt spread over the devices
                count[flags[b]] += 1
                jobs.append((dev, x[b:b + 1], t[b:b + 1], ctx[b:b + 1], context_fingerprint(ctx[b:b + 1]),
                             _job_options(flags[b], skip)))
            self._spec = self._last = None
            out, mode = torch.cat(self._execute(jobs), dim=0), "rows"
        self.stats["calls"] += 1
        self._trim()
        runtime.note_call(t0, x, ctx, t, flags=flags, mode=mode)
        return out

    def _skip(self, options):
        """uncond_skip_blocks of the node this call came through (a run option: it needs no rebuild)."""
        skip = tuple(getattr(options, "uncond_skip", ()) or ())
        bad = [b for b in skip if not 0 <= b < self.cfg.num_layers]
        if bad:
            runtime._fail(f"nkiDNN Trn2: uncond_skip_blocks {bad} are not block numbers of this model "
                          f"(0..{self.cfg.num_layers - 1}).")
        self.last_skip = skip
        return skip

    def _validate(self, x, t, ctx):
        if ctx is None:
            runtime._fail("nkiDNN Trn2: the model was called without a text context.")
        c = self.cfg
        if x.dim() != 4 or x.shape[1] != c.latent_channels:
            runtime._fail(f"nkiDNN Trn2: MOSS-Image takes a latent [B, {c.latent_channels}, H, W]; got "
                          f"{list(x.shape)} (extra channels are a control adapter input, which is not supported).")
        if ctx.dim() != 3 or ctx.shape[-1] != c.text_dim or ctx.shape[0] != x.shape[0] or ctx.shape[1] < 1:
            runtime._fail(f"nkiDNN Trn2: MOSS-Image takes a text context [B, L, {c.text_dim}] with the latent's "
                          f"batch size; got {list(ctx.shape)} for latent {list(x.shape)}.")
        if t.numel() not in (1, x.shape[0]):
            runtime._fail(f"nkiDNN Trn2: {t.numel()} timesteps for a batch of {x.shape[0]}.")

    def _flags(self, transformer_options, batch, skip):
        """Per batch row: the index of its conditioning in the sampler's list (ComfyUI CFG: 0 cond, 1 uncond)."""
        cu = (transformer_options or {}).get("cond_or_uncond")
        ok = isinstance(cu, (list, tuple)) and len(cu) > 0 and batch % len(cu) == 0 \
            and all(isinstance(v, int) for v in cu)
        if not ok:
            if skip:
                runtime._fail("nkiDNN Trn2: uncond_skip_blocks is set, but this sampler does not say which call is "
                              "the unconditional one (transformer_options['cond_or_uncond']).")
            return [0] * batch
        if skip and any(v > 1 for v in cu):
            runtime._fail("nkiDNN Trn2: uncond_skip_blocks is set, but the guider runs more than two conditionings "
                          f"(cond_or_uncond {list(cu)}); which one is unconditional is not defined. Use CFGGuider "
                          "or KSampler, or clear uncond_skip_blocks.")
        per = batch // len(cu)
        return [int(cu[b // per]) for b in range(batch)]

    def _run_one(self, x, t, ctx, flag, opts):
        n = len(self.multi.devices)
        fp = context_fingerprint(ctx)
        tval = float(t[0])
        skip = self.last_skip
        spec, self._spec = self._spec, None
        if spec is not None:
            if spec["flag"] == flag and spec["t"] == tval and spec["fp"] == fp and spec["opts"] == opts \
                    and torch.equal(spec["x"], x) and torch.equal(spec["ctx"], ctx):
                self.stats["paired_hits"] += 1
                self._misses = 0
                self._last = None
                return spec["out"], "paired"
            self.stats["paired_misses"] += 1
            self._misses += 1
        last, self._last = self._last, None
        dev = flag % n
        if last is not None and last["t"] == tval and (last["fp"], last["flag"]) != (fp, flag) \
                and torch.equal(last["x"], x):
            # This call follows the previous one with the same latent and timestep: a pair. Remember it.
            self._pairs[(last["fp"], last["flag"])] = {"ctx": ctx, "fp": fp, "flag": flag}
            self._pairs.move_to_end((last["fp"], last["flag"]))
            while len(self._pairs) > MAX_PAIRS:
                self._pairs.popitem(last=False)
            self._misses = 0
            if dev == last["dev"]:
                dev = (dev + 1) % n
            return self._execute([(dev, x, t, ctx, fp, opts)])[0], "follow"
        follower = self._pairs.get((fp, flag)) if (self.pairing and self._misses < MAX_MISSES) else None
        jobs = [(dev, x, t, ctx, fp, opts)]
        if follower is not None:
            fdev = follower["flag"] % n
            if fdev == dev:
                fdev = (dev + 1) % n
            fopts = _job_options(follower["flag"], skip)
            jobs.append((fdev, x, t, follower["ctx"], follower["fp"], fopts))
        outs = self._execute(jobs)
        kept = x.clone()
        if follower is not None:
            self._spec = {"x": kept, "t": tval, "ctx": follower["ctx"], "fp": follower["fp"],
                          "flag": follower["flag"], "opts": fopts, "out": outs[1]}
            self.stats["paired_started"] += 1
        self._last = {"x": kept, "t": tval, "fp": fp, "flag": flag, "dev": dev}
        return outs[0], ("lead+pair" if follower is not None else "lead")

    def _context(self, dev, fp, ctx):
        key = (fp, dev)
        kv = self._kv.get(key)
        if kv is not None:
            self._kv.move_to_end(key)
            return kv
        kv = self.multi.prepare_context_on(dev, ctx)
        self.stats["context_builds"] += 1
        if list(ctx.shape) not in self.context_shapes:
            self.context_shapes.append(list(ctx.shape))
        self._kv[key] = kv
        while len(self._kv) > MAX_CONTEXTS:
            self._kv.popitem(last=False)
        return kv

    def _execute(self, jobs):
        """jobs: [(device index, x [1, C, H, W], t [1] as ComfyUI passes it, ctx [1, L, D], fingerprint, run
        options)]. Jobs on different devices run at the same time. -> outputs [1, C, H, W] float32, in order."""
        new, tokens = [], 0
        for dev, x, _, ctx, _, _ in jobs:
            bucket = self.multi.runners[dev].wiring.text_bucket(int(ctx.shape[1]))
            k = (dev, tuple(x.shape[1:]), int(bucket.length))
            if k not in self._seen:
                new.append(k)
                tokens = max(tokens, x.shape[2] * x.shape[3] + int(bucket.length))

        def go():
            calls = []
            for dev, x, t, ctx, fp, opts in jobs:
                kv = self._context(dev, fp, ctx)
                calls.append((dev, x, t * TIME_FACTOR, kv, opts))
            return self.multi.run_on(calls)

        if new:
            x0, ctx0 = jobs[0][1], jobs[0][3]
            what = (f"loading MOSS-Image kernels for latent {list(x0.shape)} with {tokens} tokens "
                    f"(text rounded up to a multiple of {RUNNER_CONFIG['buckets']}) on "
                    f"{len({k[0] for k in new})} device(s)")
            with runtime.first_call(what, compile_estimate_s(tokens), x0, ctx0):
                outs = go()
            self._seen.update(new)
        else:
            outs = go()
        self.stats["passes"] += len(jobs)
        return outs

    def _trim(self):
        for r in self.multi.runners:
            w = r.wiring
            for name, cap in (("_tmod_cache", MAX_TIMESTEPS), ("_rope_cache", MAX_ROPE)):
                cache = getattr(w, name, None)
                if isinstance(cache, dict):
                    while len(cache) > cap:
                        cache.pop(next(iter(cache)))        # insertion order: the oldest entry


def _job_options(flag, skip):
    """forward_cpu options of one pass: the unconditional pass (flag 1) skips the blocks in skip."""
    return {"skip_blocks": tuple(skip)} if (skip and flag == 1) else {}


def make_engine(entry, opts, key, base, state_dict, checked=None):
    return MossEngine(entry, opts, key, base, state_dict, checked)


def engine_options(opts):
    """The options a runner is built from. uncond_skip is a per-call option: changing it keeps the runner."""
    return (opts.devices, opts.residual)


# ---------------------------------------------------------------- registry entry

def bind_call(args, kwargs):
    """The arguments of MOSSImage._forward(x, timestep, context, transformer_options, **kwargs)."""
    def bind(x, timestep, context, transformer_options=None, ref_latents=(), ref_latents_method=None, ref_kv=None,
             context_attention_bias=None, control=None, **extra):
        to = transformer_options or {}
        rejected = []
        if ref_kv is not None or (ref_latents is not None and len(ref_latents) > 0):
            rejected.append("reference latents are set (image edit / reference conditioning)")
        if context_attention_bias is not None:
            rejected.append("context_attention_bias is set (prompt or image weights on the text tokens)")
        if to.get("rope_options"):
            rejected.append("transformer_options['rope_options'] is set (Scale ROPE)")
        names = sorted(k for k, v in extra.items() if v is not None)
        if names:
            rejected.append(f"extra model inputs {names} that the Trn2 runner does not take")
        return Call(x=x, timesteps=timestep, context=context, transformer_options=to, control=control,
                    rejected=rejected)
    return bind(*args, **kwargs)


def resolve_options(opts):
    if opts.residual == "bf16":
        raise ValueError("MOSS-Image runs with an fp32 residual stream on Trn2 (the configuration its image checks "
                         "ran with; a bf16 residual loses more on this model). Set residual to 'auto' or 'fp32'.")
    return replace(opts, residual="fp32")


def describe(opts):
    return {"model": "MOSS-Image", "runner": "SpecRunner(MossWiring)", **runner_kwargs(opts)}


register(ModelEntry(name="MOSS-Image", base_model="comfy.model_base.MOSSImage",
                    diffusion_model="comfy.ldm.moss_image.model.MOSSImage", runner_factory=runner_factory,
                    describe=describe, bind_call=bind_call, resolve_options=resolve_options,
                    check_weights=check_weights, make_engine=make_engine, engine_options=engine_options))
