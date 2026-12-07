"""MOSS-Image GPU 기준 스크립트들이 같이 쓰는 도우미. GPU 인스턴스의 ~/venvs/moss에서 쓴다.

- 공식 파이프라인 코드는 받은 모델 폴더의 `pipeline_moss_image.py`를 그대로 불러온다(고치지 않는다).
- 텍스트 조건(텍스트 인코더 출력)과 초기 잡음은 파일로 두고 모든 경로(GPU FP32, GPU BF16, Trn2)가
  같은 파일을 읽는다. 그래야 차이가 DiT 계산에서만 나온다.
- FP32 기준은 TF32를 끄고 만든다(`strict_fp32`).

경로는 환경 변수로 바꿀 수 있다: MOSS_MODELS(모델 폴더), MOSS_OUT(결과 폴더), NKIDNN_SRC(우리 코드).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

# 받은 뒤에는 허브에 접속하지 않는다(transformers의 허브 커널 적재기가 커널을 받아 오지 못하게).
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch  # noqa: E402

MODELS = Path(os.path.expanduser(os.environ.get("MOSS_MODELS", "~/models/moss_image")))
OUT = Path(os.path.expanduser(os.environ.get("MOSS_OUT", "~/nkidnn/out/moss_ref")))
SRC = Path(os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/moss-ref/src")))

HF_REPO = "OpenMOSS-Team/MOSS-Image-Base"
HF_REVISION = "85975793d8b3d432f1b6e27f352abaa4c2a4c0d3"

DEFAULT_STEPS = 50
DEFAULT_CFG = 3.0
DEFAULT_UNCOND_SKIP = (22,)


def log(*a):
    print(*a, flush=True)


def add_src_path():
    """우리 코드(nkidnn)를 sys.path 맨 앞에 넣는다."""
    s = str(SRC)
    if s not in sys.path:
        sys.path.insert(0, s)


# --------------------------------------------------------------------------- 정밀도 설정


def strict_fp32() -> dict:
    """FP32 행렬곱·합성곱이 TF32로 내려가지 않게 하고, 지금 값을 돌려준다(로그용)."""
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return precision_flags()


def precision_flags() -> dict:
    f = {
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda.matmul.allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn.allow_tf32": torch.backends.cudnn.allow_tf32,
        "cuda.matmul.allow_bf16_reduced_precision_reduction":
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "cuda.matmul.allow_fp16_reduced_precision_reduction":
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
    }
    for name, obj in (("cuda.matmul.fp32_precision", getattr(torch.backends.cuda.matmul, "fp32_precision", None)),
                      ("cudnn.fp32_precision", getattr(torch.backends.cudnn, "fp32_precision", None))):
        if obj is not None:
            f[name] = obj
    return f


def assert_no_tf32():
    f = precision_flags()
    bad = [k for k in ("cuda.matmul.allow_tf32", "cudnn.allow_tf32") if f[k]]
    if bad or f["float32_matmul_precision"] != "highest":
        raise RuntimeError(f"TF32 is not off: {f}")
    return f


def env_info() -> dict:
    import diffusers
    import transformers
    info = {
        "torch": torch.__version__, "cuda": torch.version.cuda, "diffusers": diffusers.__version__,
        "transformers": transformers.__version__, "python": sys.version.split()[0],
        "hf_repo": HF_REPO, "hf_revision": HF_REVISION,
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


# --------------------------------------------------------------------------- 공식 코드 불러오기

_OFFICIAL = None


def official():
    """받은 모델 폴더의 pipeline_moss_image.py를 모듈로 불러온다(한 번만)."""
    global _OFFICIAL
    if _OFFICIAL is None:
        path = MODELS / "pipeline_moss_image.py"
        spec = importlib.util.spec_from_file_location("pipeline_moss_image", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["pipeline_moss_image"] = mod
        keep = sys.dont_write_bytecode
        sys.dont_write_bytecode = True  # 모델 폴더에 __pycache__를 만들지 않는다
        try:
            spec.loader.exec_module(mod)
        finally:
            sys.dont_write_bytecode = keep
        mod.__nkidnn_sha256__ = file_sha256(path)
        _OFFICIAL = mod
    return _OFFICIAL


def load_official_transformer(dtype: torch.dtype, device="cuda"):
    """공식 MOSSImageTransformer. dtype=float32면 BF16 가중치를 FP32로 올린다(정확한 변환)."""
    off = official()
    t0 = time.time()
    model = off.MOSSImageTransformer.from_pretrained(str(MODELS / "transformer"), torch_dtype=dtype)
    model = model.eval().requires_grad_(False)
    if device is not None:
        model = model.to(device)
    log(f"loaded official transformer {dtype} on {device} in {time.time() - t0:.1f}s")
    return model


def load_official_scheduler():
    off = official()
    sch = off.MOSSImageScheduler.from_pretrained(str(MODELS / "scheduler"))
    cfg = sch.config
    if (cfg.num_train_timesteps, cfg.shift, cfg.training_shift) != (1000, 5.0, 1.0):
        raise RuntimeError(f"unexpected scheduler config {dict(cfg)}")
    return sch


def official_pipeline(transformer, scheduler=None, text_encoder=None, tokenizer=None, vae=None):
    off = official()
    return off.MOSSImagePipeline(transformer=transformer, scheduler=scheduler or load_official_scheduler(),
                                 text_encoder=text_encoder, tokenizer=tokenizer, vae=vae)


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(MODELS / "tokenizer"))


def prompt_token_ids(tokenizer, prompt: str, max_length: int = 4096) -> list:
    """공식 encode_prompt와 같은 토큰 열: 채팅 템플릿(add_generation_prompt=True, enable_thinking=True),
    BOS 없음, max_length에서 오른쪽 자르기."""
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=True)
    return list(tokenizer(text, truncation=True, max_length=max_length)["input_ids"])


def prompt_length(tokenizer, prompt: str, max_length: int = 4096) -> int:
    return len(prompt_token_ids(tokenizer, prompt, max_length))


def token_sha256(ids) -> str:
    """토큰 열 해시 = 쉼표로 이은 10진 토큰 번호 문자열(UTF-8)의 SHA-256."""
    return hashlib.sha256(",".join(str(int(i)) for i in ids).encode()).hexdigest()


def prompt_length_untruncated(tokenizer, prompt: str) -> int:
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=True)
    return len(tokenizer(text)["input_ids"])


# --------------------------------------------------------------------------- 조건·잡음 파일


def tensor_sha256(*tensors: torch.Tensor) -> str:
    h = hashlib.sha256()
    for t in tensors:
        t = t.detach().cpu().contiguous()
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.view(torch.uint8).numpy().tobytes() if t.dtype != torch.bool else t.numpy().tobytes())
    return h.hexdigest()


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def save_cond(path, embeds: torch.Tensor, mask: torch.Tensor, prompt: str, **extra) -> dict:
    """텍스트 조건 하나(배치 1). embeds [1, L, 4096](텍스트 인코더 출력 dtype), mask [1, L] bool.

    파일은 dict: embeds, mask, prompt, L, content_sha256(embeds·mask 바이트의 SHA-256) + extra
    (token_sha256, kind 등). 읽을 때 load_cond가 content_sha256을 다시 확인한다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"embeds": embeds.detach().cpu(), "mask": mask.detach().cpu(), "prompt": prompt,
           "L": int(mask.sum()), "content_sha256": tensor_sha256(embeds, mask)}
    rec.update(extra)
    torch.save(rec, path)
    rec_info = {k: rec[k] for k in ("L", "content_sha256")}
    rec_info.update({k: v for k, v in extra.items() if isinstance(v, (str, int, float))})
    rec_info.update(path=str(path), file_sha256=file_sha256(path), dtype=str(embeds.dtype),
                    shape=list(embeds.shape))
    return rec_info


def load_cond(path) -> dict:
    rec = torch.load(path, map_location="cpu", weights_only=True)
    got = tensor_sha256(rec["embeds"], rec["mask"])
    if got != rec["content_sha256"]:
        raise RuntimeError(f"cond file {path} content hash mismatch")
    return rec


def make_noise(seed: int, height: int, width: int, channels: int = 128) -> torch.Tensor:
    """CPU 난수 생성기로 fp32 [1, C, H/16, W/16]. 공식 파이프라인에 CPU generator를 준 것과 같은 값이다
    (diffusers randn_tensor는 CPU generator면 CPU에서 뽑아 옮긴다)."""
    g = torch.Generator("cpu").manual_seed(int(seed))
    return torch.randn((1, channels, height // 16, width // 16), generator=g, dtype=torch.float32)


def save_noise(path, seed, height, width) -> dict:
    n = make_noise(seed, height, width)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"noise": n, "seed": int(seed), "height": height, "width": width,
                "content_sha256": tensor_sha256(n)}, path)
    return {"path": str(path), "seed": int(seed), "content_sha256": tensor_sha256(n), "file_sha256": file_sha256(path)}


def load_noise(path) -> torch.Tensor:
    rec = torch.load(path, map_location="cpu", weights_only=True)
    if tensor_sha256(rec["noise"]) != rec["content_sha256"]:
        raise RuntimeError(f"noise file {path} content hash mismatch")
    return rec["noise"]


# --------------------------------------------------------------------------- 텍스트 인코더


def encode_prompts(prompts: dict, out_dir, device="cuda") -> dict:
    """{이름: 문장} -> 이름별 조건 파일. 공식 encode_prompt를 프롬프트마다 따로(패딩 없이) 부른다.

    텍스트 인코더는 공식 기본값과 같은 BF16이다. 끝나면 GPU에서 내린다.
    """
    from transformers import AutoModel
    t0 = time.time()
    tok = load_tokenizer()
    te = AutoModel.from_pretrained(str(MODELS / "text_encoder"), dtype=torch.bfloat16).eval().to(device)
    log(f"text encoder loaded in {time.time() - t0:.1f}s, attn impl "
        f"{getattr(te.config, '_attn_implementation', '?')}")
    pipe = official_pipeline(transformer=None, scheduler=load_official_scheduler(), text_encoder=te, tokenizer=tok)
    res = {}
    for name, text in prompts.items():
        t1 = time.time()
        embeds, mask = pipe.encode_prompt(text)
        torch.cuda.synchronize()
        info = save_cond(Path(out_dir) / f"{name}.pt", embeds, mask, text)
        info["seconds"] = round(time.time() - t1, 3)
        res[name] = info
        log(f"  cond {name}: L={info['L']} {info['dtype']} {time.time() - t1:.2f}s sha256={info['content_sha256'][:16]}")
    del pipe, te
    torch.cuda.empty_cache()
    return res


# --------------------------------------------------------------------------- VAE 복호


def load_vae(device="cuda"):
    from diffusers import AutoencoderKLFlux2
    return AutoencoderKLFlux2.from_pretrained(str(MODELS / "vae"), torch_dtype=torch.float32).eval().to(device)


@torch.no_grad()
def decode_to_pil(vae, latents: torch.Tensor):
    """공식 파이프라인의 output_type='pil' 경로와 같은 순서로 latent [1, 128, h, w]를 PIL 이미지로.

    BN 통계로 역정규화 -> 2x2 이웃을 채널에서 공간으로 펼침 -> VAE 복호 -> [-1, 1]로 자르기 -> 후처리.
    """
    from diffusers.image_processor import VaeImageProcessor
    # 합성곱 알고리즘 선택이 실행마다(남은 메모리에 따라) 달라지면 PNG가 1 LSB씩 달라진다. 고정한다.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    z = latents.to(device=vae.device, dtype=vae.dtype)
    bn = vae.bn
    eps = vae.config.batch_norm_eps
    std = (bn.running_var + eps).sqrt().to(z).view(1, -1, 1, 1)
    mean = bn.running_mean.to(z).view(1, -1, 1, 1)
    z = z * std + mean
    b, c, h, w = z.shape
    z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
    img = vae.decode(z, return_dict=False)[0].clamp(-1, 1)
    return VaeImageProcessor(vae_scale_factor=16).postprocess(img, output_type="pil")[0]


# --------------------------------------------------------------------------- FP32 DiT 메모리


class BlockOffload:
    """고른 블록의 가중치를 CPU(고정 메모리)에 두고, 그 블록을 부르기 직전에 GPU로 올렸다가 끝나면 놓는다.

    계산 장치와 값은 그대로라 결과가 바뀌지 않는다(GPU 메모리만 준다). 나머지 모듈은 GPU로 옮긴다.
    """

    def __init__(self, model, indices, device="cuda"):
        self.hooks = []
        self.indices = sorted(indices)
        off = set(self.indices)
        for i, layer in enumerate(model.layers):
            if i in off:
                pairs = []
                for p in layer.parameters():
                    p.data = p.data.cpu().pin_memory()
                    pairs.append((p, p.data))

                def pre(mod, args, pairs=pairs):
                    for p, cpu in pairs:
                        p.data = cpu.to(device, non_blocking=True)

                def post(mod, args, out, pairs=pairs):
                    for p, cpu in pairs:
                        p.data = cpu

                self.hooks.append(layer.register_forward_pre_hook(pre))
                self.hooks.append(layer.register_forward_hook(post))
            else:
                layer.to(device)
        for name, child in model.named_children():
            if name != "layers":
                child.to(device)  # _RoPE의 _apply가 주파수를 다시 만든다(공식 .to()와 같다)

    def remove(self):
        for h in self.hooks:
            h.remove()


def fp32_offload_blocks(height: int, width: int) -> int:
    """A10(22 GiB)에서 FP32 DiT 통과가 들어가게 CPU에 둘 블록 수(R-T1 memory 단계의 측정, L=4096까지).

    1024²: 0(L=4096에서 최대 20.8 GiB), 1456²: 4(L=4096에서 20.5 GiB), 2048²: 8(L=4096에서 20.6 GiB).
    """
    n = height * width
    if n <= 1024 * 1024:
        return 0
    if n <= 1456 * 1456:
        return 4
    if n <= 2048 * 2048:
        return 8
    raise ValueError(f"no measured offload policy for {height}x{width}")


def load_official_fp32_for(height: int, width: int):
    """해상도에 맞춰 일부 블록을 CPU에 둔 FP32 공식 트랜스포머. (model, offload)."""
    n_off = fp32_offload_blocks(height, width)
    if n_off == 0:
        return load_official_transformer(torch.float32), None
    model = load_official_transformer(torch.float32, device=None)
    nl = len(model.layers)
    off = BlockOffload(model, list(range(nl - n_off, nl)))
    log(f"FP32 DiT with blocks {off.indices} offloaded to CPU")
    return model, off


# --------------------------------------------------------------------------- 지표


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    """‖a − b‖ / ‖b‖ (fp64)."""
    a = a.detach().double().cpu()
    b = b.detach().double().cpu()
    return float((a - b).norm() / b.norm())


def png_psnr(path_a, path_b) -> float:
    import numpy as np
    from PIL import Image
    a = np.asarray(Image.open(path_a).convert("RGB"), dtype=np.float64)
    b = np.asarray(Image.open(path_b).convert("RGB"), dtype=np.float64)
    mse = float(((a - b) ** 2).mean())
    return float("inf") if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    tmp.replace(path)


# --------------------------------------------------------------------------- 호출 계측


class CallRecorder:
    """트랜스포머 호출마다 시간(앞뒤로 cuda 동기화)과, 고른 호출의 입출력을 기록하는 훅.

    호출 순서는 공식 파이프라인 그대로다: 스텝마다 조건 호출 하나, 비조건 호출 하나(skip_layers 인자).
    계산은 바꾸지 않는다(입력·출력을 복사만 한다).
    """

    def __init__(self, model, capture_steps=(), keep_inputs=True):
        self.model = model
        self.capture_steps = set(capture_steps)
        self.keep_inputs = keep_inputs
        self.calls = []          # (step, kind, seconds)
        self.inputs = []         # 조건 호출의 입력 latent(스텝마다), CPU fp32
        self.timesteps = []
        self.captures = {}       # (step, kind) -> dict
        self._n = 0
        self._t0 = None
        self._h1 = model.register_forward_pre_hook(self._pre, with_kwargs=True)
        self._h2 = model.register_forward_hook(self._post, with_kwargs=True)

    @staticmethod
    def _args(args, kwargs):
        names = ("hidden_states", "timestep", "encoder_hidden_states", "encoder_attention_mask")
        d = dict(zip(names, args))
        d.update({k: v for k, v in kwargs.items()})
        return d

    def _pre(self, module, args, kwargs):
        torch.cuda.synchronize()
        self._t0 = time.perf_counter()

    def _post(self, module, args, kwargs, output):
        torch.cuda.synchronize()
        sec = time.perf_counter() - self._t0
        d = self._args(args, kwargs)
        step, kind = divmod(self._n, 2)
        kind = "uncond" if kind else "cond"
        if (kind == "uncond") != bool(d.get("skip_layers")):
            raise RuntimeError(f"call {self._n}: unexpected skip_layers={d.get('skip_layers')} for {kind}")
        self._n += 1
        self.calls.append((step, kind, sec))
        if kind == "cond":
            ts = torch.as_tensor(d["timestep"]).detach().float().cpu().reshape(-1)[0]
            self.timesteps.append(ts)
            if self.keep_inputs:
                self.inputs.append(d["hidden_states"].detach().float().cpu())
        if step in self.capture_steps:
            sample = output.sample if hasattr(output, "sample") else output[0]
            self.captures[(step, kind)] = {
                "x": d["hidden_states"].detach().float().cpu(),
                "t": torch.as_tensor(d["timestep"]).detach().float().cpu().reshape(-1)[0],
                "L": int(d["encoder_attention_mask"].sum()) if d.get("encoder_attention_mask") is not None
                else int(d["encoder_hidden_states"].shape[1]),
                "skip_layers": sorted(d.get("skip_layers") or ()),
                "out": sample.detach().cpu(),
            }

    def remove(self):
        self._h1.remove()
        self._h2.remove()

    def step_seconds(self):
        """스텝별 (조건, 비조건) 시간 합."""
        per = {}
        for step, kind, sec in self.calls:
            per[step] = per.get(step, 0.0) + sec
        return [per[k] for k in sorted(per)]

    def summary(self):
        import statistics
        cond = [s for _, k, s in self.calls if k == "cond"]
        unc = [s for _, k, s in self.calls if k == "uncond"]
        steps = self.step_seconds()
        return {
            "calls": len(self.calls), "steps": len(steps),
            "cond_median_s": statistics.median(cond) if cond else None,
            "uncond_median_s": statistics.median(unc) if unc else None,
            "step_median_s": statistics.median(steps) if steps else None,
            "step_sum_s": sum(steps),
        }
