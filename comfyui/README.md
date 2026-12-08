# nkiDNN Trn2 node for ComfyUI

One node, **Trn2 Accelerate (nkiDNN)**, that runs the diffusion transformer of a supported model on AWS Trainium2
(Trn2) with nkiDNN's NKI kernels. Put it between the model loader (and LoRA loaders) and the sampler. The text encoder,
the sampler and the VAE stay on ComfyUI's CPU path.

```
UNETLoader -> [LoraLoaderModelOnly ...] -> Trn2 Accelerate (nkiDNN) -> KSampler -> SaveLatent / VAEDecode
```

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

## Options

| input | default | meaning |
| --- | --- | --- |
| `devices` | `auto` | `auto` uses the visible NeuronCores. With more than two it times each core once per process (about a minute) and keeps the fastest two on different dies; the CFG pair then runs one pass per core. Or a list such as `neuron:0,neuron:1` (indices inside `NEURON_RT_VISIBLE_CORES`). |
| `residual` | `bf16` | Residual stream precision in device memory. `bf16` matches the reference implementation; `fp32` halves the per-pass error at about +1% time. |

`GET /nkidnn/status` returns the runner, its builds, first calls (compiles) and per-call times as JSON.

## Limits

- Supported models: **Anima** (`circlestone-labs/Anima`, bf16/fp32 checkpoint). Any other model is refused at the
  node. Models are added through `nkidnn_trn2/registry.py`.
- The first image at a new size (or a new prompt length above 512 tokens, or a new batch per core) compiles kernels:
  roughly 1 min for 512x512, 3 min for 1024x1024, 10 min for 1536x1536. The ComfyUI log says so and prints progress
  every 30 s. Compiled kernels are cached on disk; later runs load them in seconds.
- ComfyUI owns the NeuronCores in `NEURON_RT_VISIBLE_CORES` while it runs (a core belongs to one process).
- LoRA and model-merge nodes work: the runner is built from ComfyUI's patched weights and rebuilt when the patches
  change (tens of seconds). Weight hooks (scheduled LoRA), DiT-internal patches (HyperTile, ToMe, attention or block
  patches, PAG/SAG-style replacement), ControlNet and other diffusion-model wrappers are refused with an error that
  names them; nothing falls back to the CPU silently. Bypass the node to run such a graph on the CPU.
- Text encoder and VAE run on the CPU.
