"""The process environment the Trn2 path needs.

The Neuron runtime library path and the compiler PATH are read when the process starts (the dynamic loader reads
LD_LIBRARY_PATH once; NEURON_RT_VISIBLE_CORES is read when torch_neuronx first opens the device). A node cannot fix
them after ComfyUI is up, so comfyui/run_comfyui_trn2.sh sets them and the node only checks them and says what is
missing. This module imports nothing heavy: prestartup_script.py loads it before ComfyUI imports torch.
"""

import os
import shutil

HINT = ("Start ComfyUI with comfyui/run_comfyui_trn2.sh from the nkiDNN repository: it sets these before the "
        "process starts (they cannot be changed from inside a running ComfyUI).")


def _find_on_ld_path(name):
    for d in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        if d and os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    return None


def problems():
    """Missing settings that make the Trn2 path fail or silently use the wrong target. Empty list if ready."""
    out = []
    if os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE") != "trn2":
        out.append("NEURON_PLATFORM_TARGET_OVERRIDE is not 'trn2' (without it the compiler can pick trn3 and "
                   "accept instructions Trn2 does not have)")
    if not os.environ.get("NEURON_LOGICAL_NC_CONFIG"):
        out.append("NEURON_LOGICAL_NC_CONFIG is not set (kernels and neuronx-cc must use the same LNC, "
                   "otherwise compilation fails with NCC_EVRF066)")
    if _find_on_ld_path("libnrt.so.1") is None:
        out.append("libnrt.so.1 is not on LD_LIBRARY_PATH (the Neuron runtime library, /opt/aws/neuron/lib)")
    if shutil.which("neuronx-cc") is None:
        out.append("neuronx-cc is not on PATH (torch-neuronx runs the compiler from PATH; without it the first "
                   "compile dies with 'posix_spawn failed')")
    return out


def warnings():
    """Settings that are not fatal but usually unintended."""
    out = []
    if not os.environ.get("NEURON_RT_VISIBLE_CORES"):
        out.append("NEURON_RT_VISIBLE_CORES is not set: this process will claim every NeuronCore on the chip")
    if not os.environ.get("TORCH_NEURONX_NEFF_CACHE_DIR"):
        out.append("TORCH_NEURONX_NEFF_CACHE_DIR is not set: compiled kernels go to /tmp and are lost on reboot")
    return out
