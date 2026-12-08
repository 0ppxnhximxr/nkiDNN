"""GET /nkidnn/status: the runner, its builds, first calls (compiles) and per-call times, as JSON.

    curl -s 'http://127.0.0.1:8188/nkidnn/status?since=<calls_total seen before>'
"""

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
        return web.json_response(runtime.status(since))

    logging.getLogger("nkidnn.comfy").debug("registered /nkidnn/status")
    return True
