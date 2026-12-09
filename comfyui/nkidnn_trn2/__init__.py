"""nkiDNN Trn2 node for ComfyUI: runs the DiT of a supported model on AWS Trainium2 with nkiDNN kernels.

Start ComfyUI with comfyui/run_comfyui_trn2.sh (sets the Neuron environment, --cpu, and loads this package).
The nkidnn package is taken from NKIDNN_SRC, or from the repository this folder is in.
"""

import logging
import os
import sys

_here = os.path.dirname(os.path.realpath(__file__))
_src = os.environ.get("NKIDNN_SRC") or os.path.dirname(os.path.dirname(_here))
if os.path.isdir(os.path.join(_src, "nkidnn")):
    if _src not in sys.path:
        sys.path.insert(0, _src)
else:
    logging.getLogger("nkidnn.comfy").error(
        "nkiDNN Trn2: the nkidnn package is not in %s; set NKIDNN_SRC to the nkiDNN repository root", _src)

from . import anima  # noqa: E402,F401  (registers Anima)
from . import moss  # noqa: E402,F401  (registers MOSS-Image)
from . import routes  # noqa: E402
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS  # noqa: E402

routes.register()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
