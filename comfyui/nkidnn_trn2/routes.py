"""GET /nkidnn/status: the runner, its builds, first calls (compiles) and per-call times, as JSON.

    curl -s 'http://127.0.0.1:8188/nkidnn/status?since=<calls_total seen before>'

With hashes=1 it adds state_sha256: hashes of the state the runner built in this process (see
runtime.state_hashes). That downloads device tensors, so ask for it between samplings.
"""

import asyncio
import logging

from . import runtime


def register():
    try:
        from aiohttp import web
        from server import PromptServer
        routes = PromptServer.instance.routes
    except Exception:  # noqa: BLE001 - not running inside the ComfyUI server (e.g. imported by a script)
        return False

    @routes.get("/nkidnn/status")
    async def nkidnn_status(request):
        try:
            since = int(request.query.get("since", "0"))
        except ValueError:
            since = 0
        if request.query.get("hashes") == "1":
            # off the event loop: it waits for the device threads
            out = await asyncio.get_running_loop().run_in_executor(None, runtime.status, since, True)
            return web.json_response(out)
        return web.json_response(runtime.status(since))

    logging.getLogger("nkidnn.comfy").debug("registered /nkidnn/status")
    return True
