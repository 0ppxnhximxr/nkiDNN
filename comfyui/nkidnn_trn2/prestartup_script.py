"""Runs before ComfyUI imports its model code (ComfyUI executes prestartup_script.py of every custom node pack).

Reports a missing Neuron environment early, and imports torch_neuronx before ComfyUI's modules, which is the order
the reference scripts use (scripts/remote/11_generate_trn2.py imports torch_neuronx, then ComfyUI). Set
NKIDNN_PRESTARTUP_IMPORT=0 to skip the import.
"""

import importlib.util
import logging
import os

_here = os.path.dirname(os.path.realpath(__file__))
_spec = importlib.util.spec_from_file_location("nkidnn_trn2_env_prestartup", os.path.join(_here, "env.py"))
_env = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_env)

_problems = _env.problems()
if _problems:
    logging.error("nkiDNN Trn2: the Neuron environment is not ready; the Trn2 node will refuse to run:\n - %s\n%s",
                  "\n - ".join(_problems), _env.HINT)
else:
    for _w in _env.warnings():
        logging.warning("nkiDNN Trn2: %s", _w)
    if os.environ.get("NKIDNN_PRESTARTUP_IMPORT", "1") != "0":
        try:
            import torch_neuronx  # noqa: F401
        except Exception as e:  # noqa: BLE001
            logging.error("nkiDNN Trn2: importing torch_neuronx failed: %s: %s", type(e).__name__, e)
