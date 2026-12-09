"""The MOSS-Image text encoder (Qwen3.5-9B, text path only) on one NeuronCore, for the text-encode node.

Text -> tokens as the official pipeline does (chat template with one user turn, generation prompt, thinking on;
truncated on the right at 4096 tokens) -> nkidnn TeRunner -> last_hidden_state [L, 4096], which is what MOSS-Image
takes as its text conditioning. The runner stays loaded (12.9 GiB of device memory, about 2 GiB of host memory for
the embedding table) until the model folder or device changes; it keeps the last few results, and the empty prompt
(the usual negative) is computed once when it loads.

model_dir is the official repository layout (OpenMOSS-Team/MOSS-Image-Base): text_encoder/ and tokenizer/.
"""

import gc
import logging
import os
import threading
import time
from pathlib import Path

import torch

from . import moss, runtime

logger = logging.getLogger("nkidnn.comfy")

MAX_TOKENS = 4096
# tokenizer/chat_template.jinja for [{"role": "user", "content": text}], add_generation_prompt, enable_thinking.
TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n"
DEFAULT_DIR = "~/models/moss_image"

_LOCK = threading.Lock()
_TE = {"key": None, "runner": None, "tokenizer": None, "info": None, "encodes": 0}


def resolve_dir(model_dir):
    d = (model_dir or "").strip() or os.environ.get("NKIDNN_MOSS_DIR") or DEFAULT_DIR
    p = Path(os.path.expanduser(d))
    missing = [s for s in ("text_encoder", "tokenizer/tokenizer.json") if not (p / s).exists()]
    if missing:
        runtime._fail(f"nkiDNN Trn2: {p} does not have {missing}. model_dir must be a download of the official "
                      "MOSS-Image repository (text_encoder/ and tokenizer/); set it on the node or in NKIDNN_MOSS_DIR.")
    return p


def resolve_device(device, n):
    t = (device or "").strip().replace(" ", "")
    if t in ("", "auto"):
        return f"neuron:{moss.text_encoder_device_index(n)}"
    parsed = runtime.parse_devices(t)
    if "," in parsed:
        runtime._fail("nkiDNN Trn2: the text encoder runs on one device; give one 'neuron:<n>' or 'auto'.")
    if int(parsed.split(":")[1]) >= n:
        runtime._fail(f"nkiDNN Trn2: device {parsed} does not exist; this process sees {n} device(s).")
    return parsed


def tokenize(tokenizer, text):
    """-> (token ids, number of tokens before truncation)."""
    ids = tokenizer.encode(TEMPLATE.format(text), add_special_tokens=False).ids
    return ids[:MAX_TOKENS], len(ids)


def load_tokenizer(model_dir):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(Path(model_dir) / "tokenizer" / "tokenizer.json"))


def _get(model_dir, device):
    key = (str(model_dir), device)
    if _TE["key"] == key:
        return _TE["runner"], _TE["tokenizer"]
    from nkidnn.models import qwen35_text as qt
    from nkidnn.models import te_runner as tr

    if _TE["runner"] is not None:
        logger.info("nkiDNN Trn2: releasing the previous text encoder (%s)", _TE["key"])
        _TE.update(key=None, runner=None, tokenizer=None, info=None)
        gc.collect()
    t0 = time.time()
    logger.info("nkiDNN Trn2: loading the MOSS-Image text encoder from %s onto %s (about 13 GiB; a minute or two)",
                model_dir, device)
    tokenizer = load_tokenizer(model_dir)
    empty, _ = tokenize(tokenizer, "")
    with runtime._heartbeat("loading the text encoder"):
        cfg, state = qt.load_weights(Path(model_dir) / "text_encoder", torch.bfloat16)
        runner = tr.TeRunner(Path(model_dir) / "text_encoder", device=device, cfg=cfg, state=state, warm_ids=[empty])
        del state
    info = {"model_dir": str(model_dir), "device": device, "load_s": round(time.time() - t0, 1),
            "buckets": list(runner.buckets)}
    _TE.update(key=key, runner=runner, tokenizer=tokenizer, info=info)
    logger.info("nkiDNN Trn2: text encoder ready on %s in %.1f s", device, info["load_s"])
    return runner, tokenizer


def encode(text, model_dir, device):
    """-> conditioning tensor [1, L, 4096] float32 (CPU)."""
    import torch_neuronx  # noqa: F401

    p = resolve_dir(model_dir)
    dev = resolve_device(device, torch.neuron.device_count())
    with _LOCK:
        runner, tokenizer = _get(p, dev)
        ids, full = tokenize(tokenizer, text)
        if full > len(ids):
            logger.warning("nkiDNN Trn2: the prompt is %d tokens; MOSS-Image reads the first %d (the official "
                           "pipeline truncates the same way)", full, MAX_TOKENS)
        t0 = time.time()
        hits = runner.cache_hits
        y = runner.forward(ids)                                   # [L, 4096] bf16, CPU
        _TE["encodes"] += 1
        _TE["last"] = {"tokens": len(ids), "tokens_untruncated": full, "seconds": round(time.time() - t0, 3),
                       "cached": runner.cache_hits > hits}
    return y[None].to(torch.float32).contiguous()


def release():
    with _LOCK:
        _TE.update(key=None, runner=None, tokenizer=None, info=None)
        gc.collect()


def status():
    return {"loaded": _TE["info"], "encodes": _TE["encodes"], "last": _TE.get("last")}
