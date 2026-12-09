# nkiDNN Trn2 nodes for ComfyUI

**Trn2 Accelerate (nkiDNN)** runs the diffusion transformer of a supported model (Anima, MOSS-Image) on AWS
Trainium2 (Trn2) with nkiDNN's NKI kernels. Put it between the model loader (and LoRA loaders) and the sampler. The
sampler and the VAE stay on ComfyUI's CPU path.

```
UNETLoader -> [LoraLoaderModelOnly ...] -> Trn2 Accelerate (nkiDNN) -> KSampler -> SaveLatent / VAEDecode
```

Two more nodes are for MOSS-Image (see "MOSS-Image" below): **MOSS-Image Text Encode on Trn2 (nkiDNN)** runs its
text encoder (Qwen3.5-9B) on a NeuronCore, and **MOSS-Image Official Sigmas (nkiDNN)** gives the official
pipeline's schedule.

## Install and start

On a Trn2 instance with the Neuron SDK 2.34.0 venv (torch-neuronx, neuronx-cc, nki 0.8.0) and ComfyUI's requirements:

```bash
git clone https://github.com/0ppxnhximxr/nkiDNN ~/nkiDNN
NKIDNN_COMFY_MODELS=~/models/anima/split_files bash ~/nkiDNN/comfyui/run_comfyui_trn2.sh --port 8188
```

`run_comfyui_trn2.sh` sets what must exist before the process starts (Neuron compiler on `PATH`, runtime library on
`LD_LIBRARY_PATH`, target `trn2`, `NEURON_LOGICAL_NC_CONFIG=2`, `NEURON_RT_VISIBLE_CORES`, NEFF cache), loads this
node pack through an extra-model-paths yaml (the ComfyUI folder is not modified), and starts `main.py --cpu
--use-pytorch-cross-attention`. Paths are set with `NKIDNN_COMFYUI` (default `~/ComfyUI`), `NKIDNN_PYTHON`
(default `~/venvs/anima/bin/python`), `NKIDNN_COMFY_MODELS` (a folder with `diffusion_models/`, `text_encoders/`,
`vae/`, `loras/`), `NKIDNN_COMFY_LORAS`; other arguments go to ComfyUI. Instead of the yaml you can also link
`comfyui/nkidnn_trn2` into `ComfyUI/custom_nodes/` (the script then uses that copy), but start ComfyUI through the
script either way: if the environment is missing, the node refuses to run and says what is missing.

ComfyUI logs "Torch already imported" at start: the node's prestartup script imports `torch_neuronx` before
ComfyUI's model code, the same order as the reference scripts. Set `NKIDNN_PRESTARTUP_IMPORT=0` to skip it.

`workflows/anima_trn2.json` is an API-format graph (Anima, 1024x1024, 30 steps, CFG 4.5): `POST /prompt` it, or load
it in the UI.

ComfyUI listens on `127.0.0.1` of the instance. To use the UI from your own machine, forward the port over SSH
instead of opening it to the network, then browse to `http://127.0.0.1:8188`:

```bash
ssh -N -L 127.0.0.1:8188:127.0.0.1:8188 ubuntu@<instance>     # or, from a checkout set up for scripts/trn2.sh:
bash scripts/trn2.sh tunnel 8188
```

If the instance is on a private overlay network of yours (NetBird, Tailscale, WireGuard), you can add that address
instead of tunnelling: `run_comfyui_trn2.sh --port 8188 --listen 127.0.0.1,<overlay address>`. ComfyUI has no login,
so do not listen on a public address.

Both workflows were run this way from the UI's Run button (the first Anima image of a fresh server took 93 s, 80 s of
it the one-time core timing run; the first MOSS-Image image 73 s).

## Options

| input | default | meaning |
| --- | --- | --- |
| `devices` | `auto` | `auto` uses two visible NeuronCores on different dies; the CFG pair then runs one pass per core. Anima: with more than two visible it times each core once per process (about a minute) and keeps the fastest two. MOSS-Image: `neuron:0` and `neuron:2` (no timing run). Or a list such as `neuron:0,neuron:1` (indices inside `NEURON_RT_VISIBLE_CORES`). |
| `residual` | `auto` | Residual stream precision in device memory. `auto` is what the model was checked with: Anima `bf16` (as its reference implementation; `fp32` halves the per-pass error at about +1% time), MOSS-Image `fp32` (`bf16` is refused). |
| `uncond_skip_blocks` | empty | MOSS-Image only: blocks the unconditional (negative prompt) pass skips. Empty is what ComfyUI's own MOSS-Image does; `22` is what the official MOSS-Image pipeline does. |

`GET /nkidnn/status` returns the runner, its builds, first calls (compiles) and per-call times as JSON.

## MOSS-Image

```
UNETLoader -> Trn2 Accelerate (uncond_skip_blocks 22) -> CFGGuider (cfg 3) ----------------+
MOSS-Image Text Encode on Trn2 (prompt) / (empty negative) -> CFGGuider                    |
EmptyFlux2LatentImage, RandomNoise, KSamplerSelect (euler), MOSS-Image Official Sigmas -> SamplerCustomAdvanced
```

`workflows/moss_trn2.json` is this graph (1024x1024, 50 steps, shift 5, CFG 3): the official pipeline's settings.

- **Checkpoint.** `UNETLoader` reads one file. Merge the official `transformer/` shards once:
  `python scripts/remote/51_comfy_moss_check.py merge --src <MOSS-Image-Base>/transformer --out
  <models>/diffusion_models/moss_image_base_bf16.safetensors`. Only the MOSS-Image-Base weights run: the attention
  kernels use a window constant that was measured on them, so a LoRA or a fine-tune is refused with an error
  (nothing is silently wrong, nothing falls back to the CPU).
- **VAE.** `VAELoader` reads the official repository's `vae/diffusion_pytorch_model.safetensors` (AutoencoderKLFlux2,
  250 MB) as it is; the workflow looks for it as `vae/flux2-vae.safetensors` (a link is enough). A reference latent
  decoded this way matches the PNG the official pipeline made from it (93 dB, at most one level per pixel). The VAE
  runs on the CPU.
- **Trn2 Accelerate** replaces ComfyUI's MOSS-Image forward: same inputs, same function (checked against it on the
  CPU in FP32). The two passes of a CFG step have different text lengths, so ComfyUI calls the model twice per step;
  the node runs the second call on the other NeuronCore while the first one runs (after the first step, when it has
  seen which call follows which), so a step costs one pass, not two. The outputs are the same bytes as running them
  in sequence (`NKIDNN_COMFY_PAIRING=0` turns this off).
- **MOSS-Image Text Encode on Trn2** takes `text`, `model_dir` (the official download with `text_encoder/` and
  `tokenizer/`; default `NKIDNN_MOSS_DIR` or `~/models/moss_image`) and `device` (`auto`: a NeuronCore the DiT's
  `auto` leaves free). It tokenizes as the official pipeline does (chat template, at most 4096 tokens). The encoder
  loads on first use (13 GiB of device memory) and stays loaded. ComfyUI's own text encoder nodes work with the
  DiT node as well (on the CPU).
- **MOSS-Image Official Sigmas** is the official schedule (each step snapped to the training grid). ComfyUI's
  schedulers (`simple`, ...) work too; they are what ComfyUI's own MOSS-Image workflow uses, and give a slightly
  different image than the official pipeline.
- With `NEURON_RT_VISIBLE_CORES=0-3` (the default of `run_comfyui_trn2.sh`) the DiT uses `neuron:0` and `neuron:2`
  and the text encoder `neuron:3`.
- Not supported (each is an error that names it): reference latents / image edit, prompt weights
  (`context_attention_bias`), control adapter checkpoints, Scale ROPE.

Measured on one `trn2.3xlarge` with this graph (DiT on two NeuronCores, text encoder on a third, kernels already
compiled; host time, VAE not included):

| | 1024x1024 | 2048x2048 |
| --- | --- | --- |
| one CFG step (both passes) | 0.39-0.40 s | 2.44 s |
| 50 steps | 21 s | 122 s |
| distance to the FP32 reference image, as a fraction of the official BF16 pipeline's distance on a GPU | 0.12, 0.24, 0.84 (three prompts) | 0.44 (one prompt) |

One pass differs from ComfyUI's own forward in FP32 by 0.3-0.6% (0.22-0.31 of what BF16 on a GPU differs by). A
fresh server spends about 75 s before the first 1024x1024 image is sampled (text encoder load 26 s, runner build
24 s, kernel load); the text encoder takes 0.05 s for a short prompt and 0.7 s for 512 tokens.
`scripts/remote/comfy_moss_chain.sh` is the check that produced these.

## Limits

- Supported models: **Anima** (`circlestone-labs/Anima`, bf16/fp32 checkpoint) and **MOSS-Image**
  (`OpenMOSS-Team/MOSS-Image-Base`, the base weights only). Any other model is refused at the node, by name. Models
  are added through `nkidnn_trn2/registry.py`.
- The first image at a new size compiles kernels. Anima (also a new prompt length above 512 tokens, or a new batch
  per core): roughly 1 min for 512x512, 3 min for 1024x1024, 10 min for 1536x1536. MOSS-Image (also each new text
  length, rounded up to a multiple of 128 tokens): roughly 18 min for 1024x1024, more above. The ComfyUI log says so
  and prints progress every 30 s. Compiled kernels are cached on disk; later runs load them in seconds.
- ComfyUI owns the NeuronCores in `NEURON_RT_VISIBLE_CORES` while it runs (a core belongs to one process).
- Anima: LoRA and model-merge nodes work. The runner is built from ComfyUI's patched weights and rebuilt when the
  patches change (tens of seconds). MOSS-Image refuses changed weights (see above); a refused graph leaves the
  loaded runner in place.
- Weight hooks (scheduled LoRA), DiT-internal patches (HyperTile, ToMe, attention or block patches, PAG/SAG-style
  replacement), ControlNet and other diffusion-model wrappers are refused with an error that names them; nothing
  falls back to the CPU silently. Bypass the node to run such a graph on the CPU.
- The VAE runs on the CPU. So does the text encoder, except MOSS-Image's through its Trn2 node.
- `GET /nkidnn/status?hashes=1` adds a sha256 of each core's per-process state (timestep modulation, RoPE tables,
  key masks, prepared text). Two runs that should give the same bytes have the same hashes; if an output ever
  differs, these say which state differed.
