#!/usr/bin/env bash
# Start ComfyUI with the nkiDNN Trn2 node. Run on the Trn2 instance.
#
#   bash comfyui/run_comfyui_trn2.sh [ComfyUI arguments, e.g. --port 8188]
#
# What it does (the same environment as scripts/remote/run.sh, which every nkiDNN script runs under):
#   - Neuron compiler on PATH, runtime library on LD_LIBRARY_PATH, target trn2, LNC 2, NEFF cache, NKI trace cache.
#     These are read when the process starts, so a node cannot set them later.
#   - NEURON_RT_VISIBLE_CORES (default 0-3). ComfyUI owns these NeuronCores while it runs; another process that
#     asks for them fails with "cores busy".
#   - Loads the node pack without touching the ComfyUI tree: a run folder holds a link to comfyui/nkidnn_trn2 and an
#     extra-model-paths yaml whose custom_nodes entry points at it.
#   - Starts ComfyUI with --cpu --use-pytorch-cross-attention (ComfyUI does not know the neuron device; only the DiT
#     is sent to Trn2 by the node; the attention flag matches the reference scripts).
#
# Environment (all optional):
#   NKIDNN_COMFYUI       ComfyUI folder (default ~/ComfyUI)
#   NKIDNN_PYTHON        python of the venv with torch-neuronx and ComfyUI requirements (default ~/venvs/anima/bin/python)
#   NKIDNN_COMFY_MODELS  a folder with diffusion_models/ text_encoders/ vae/ (loras/) to add to ComfyUI's search paths
#   NKIDNN_COMFY_LORAS   an extra LoRA folder
#   NKIDNN_COMFY_RUN     run folder (default ~/.cache/nkidnn/comfyui/<hash of this checkout>): links, yaml, and the
#                        default user/input/output/temp folders (pass --output-directory etc. to override)
#   NKIDNN_SRC           nkidnn package root (default: this repository)
#   NEURON_RT_VISIBLE_CORES, NEURON_LOGICAL_NC_CONFIG, TORCH_NEURONX_NEFF_CACHE_DIR, NKI_ENABLE_TRACE_CACHE
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"
comfy="${NKIDNN_COMFYUI:-$HOME/ComfyUI}"
py="${NKIDNN_PYTHON:-$HOME/venvs/anima/bin/python}"

if [ ! -f "$comfy/main.py" ]; then
    echo "run_comfyui_trn2.sh: no ComfyUI at $comfy (set NKIDNN_COMFYUI)" >&2
    exit 2
fi
if [ ! -x "$py" ]; then
    echo "run_comfyui_trn2.sh: no python at $py (set NKIDNN_PYTHON)" >&2
    exit 2
fi

export PATH="$(dirname "$py"):/opt/aws/neuron/bin:$PATH"
export LD_LIBRARY_PATH="/opt/aws/neuron/lib:${LD_LIBRARY_PATH:-}"
export NEURON_PLATFORM_TARGET_OVERRIDE=trn2
export NEURON_LOGICAL_NC_CONFIG="${NEURON_LOGICAL_NC_CONFIG:-2}"
export NEURON_RT_VISIBLE_CORES="${NEURON_RT_VISIBLE_CORES:-0-3}"
export TORCH_NEURONX_NEFF_CACHE_DIR="${TORCH_NEURONX_NEFF_CACHE_DIR:-$HOME/nkidnn/neff_cache}"
export NKI_ENABLE_TRACE_CACHE="${NKI_ENABLE_TRACE_CACHE:-1}"
export NKIDNN_SRC="${NKIDNN_SRC:-$repo}"

run="${NKIDNN_COMFY_RUN:-$HOME/.cache/nkidnn/comfyui/$(printf '%s' "$here" | sha1sum | cut -c1-12)}"
mkdir -p "$run/custom_nodes" "$run/user" "$run/input" "$run/output" "$run/temp" "$TORCH_NEURONX_NEFF_CACHE_DIR"
ln -sfn "$here/nkidnn_trn2" "$run/custom_nodes/nkidnn_trn2"

yaml="$run/extra_model_paths.yaml"
{
    # If the pack is already installed in ComfyUI/custom_nodes, do not load it a second time.
    if [ -e "$comfy/custom_nodes/nkidnn_trn2" ]; then
        echo "run_comfyui_trn2.sh: using $comfy/custom_nodes/nkidnn_trn2 (already installed there)" >&2
    else
        echo "nkidnn_nodes:"
        echo "  custom_nodes: $run/custom_nodes"
    fi
    if [ -n "${NKIDNN_COMFY_MODELS:-}" ]; then
        echo "nkidnn_models:"
        echo "  base_path: $NKIDNN_COMFY_MODELS"
        for d in checkpoints diffusion_models text_encoders clip vae loras; do
            if [ -d "$NKIDNN_COMFY_MODELS/$d" ]; then
                echo "  $d: $d"
            fi
        done
    fi
    if [ -n "${NKIDNN_COMFY_LORAS:-}" ]; then
        echo "nkidnn_loras:"
        echo "  loras: $NKIDNN_COMFY_LORAS"
    fi
} > "$yaml"

echo "run_comfyui_trn2.sh: NEURON_RT_VISIBLE_CORES=$NEURON_RT_VISIBLE_CORES NKIDNN_SRC=$NKIDNN_SRC run=$run" >&2
cd "$comfy"
# Defaults first; arguments given to this script come later and win (argparse keeps the last value).
exec "$py" main.py --cpu --use-pytorch-cross-attention --disable-auto-launch \
    --extra-model-paths-config "$yaml" \
    --user-directory "$run/user" --input-directory "$run/input" --output-directory "$run/output" \
    --temp-directory "$run/temp" "$@"
