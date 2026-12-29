"""The tool bridge's HTTP side, on a port of its own (``YGG_RELAY_PORT``) in the bot process, so that the sandbox
network policy only has to open that one. Bearer tokens; errors are ``{"error": "<message>"}``:

- ``GET /v1/tools`` → ``{"tools": [{"name", "description", "parameters"}]}``, the tools the token may call;
- ``POST /v1/tools/{name}`` with the arguments as a JSON object → ``{"text": "<result>"}`` (tool failures are result
  text, as the model sees them); 401 bad token, 403 tool not allowed, 404 unknown tool, 422 invalid arguments,
  429 call limit reached;
- ``POST /v1/media`` with ``{"ref": "img#3"}``, or ``"chat?days=7"`` for the group's stored chat → the bytes,
  ``Content-Type`` and ``X-Ygg-File-Name`` (percent-encoded UTF-8); 400 not an image or file, 403 chat not allowed,
  404 unknown ref, 413 too big, 422 bad chat conditions, 429 call limit reached.

What a token may do and how a call runs is :mod:`yggdrasil.runs.agent.bridge`.
"""

import asyncio
import contextlib
import json
import socket
from collections.abc import Iterator
from urllib.parse import quote

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from yggdrasil.core.config import APP_CONFIG
from yggdrasil.core.log import LOGGER
from yggdrasil.runs.agent import bridge
from yggdrasil.runs.agent.bridge import Refused
from yggdrasil.sandbox.grants import Grant, authenticate, set_serving

NAME_HEADER = "X-Ygg-File-Name"
# Tool arguments and media refs are small JSON payloads; cap them so workspace code can't make the bot buffer gigabytes.
MAX_BODY_BYTES = 1 * 1024 * 1024
_START_TIMEOUT_S = 10.0


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status)


async def _grant(request: Request) -> Grant:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise Refused(401, "缺少令牌（Authorization: Bearer <YGG_BRIDGE_TOKEN>）")
    grant = await authenticate(token.strip())
    if grant is None:
        raise Refused(401, "令牌无效或已过期（它只在发起它的那次回复或后台任务进行期间有效）")
    return grant


async def _body(request: Request) -> object:
    """The JSON body (``{}`` when empty); None when it isn't JSON, for the call to refuse as invalid arguments. One
    past ``MAX_BODY_BYTES`` is refused without being buffered."""
    raw = bytearray()
    async for chunk in request.stream():
        raw += chunk
        if len(raw) > MAX_BODY_BYTES:
            raise Refused(413, f"请求体太大（超过 {MAX_BODY_BYTES // 1024 // 1024} MiB）")
    try:
        return json.loads(raw) if raw.strip() else {}
    except ValueError:
        return None


def _failed(e: Exception) -> JSONResponse:
    if isinstance(e, Refused):
        return _error(e.status, e.message)
    LOGGER.opt(exception=e).error("tool bridge request failed")
    return _error(500, f"bot 内部出错（{type(e).__name__}）")


async def list_tools(request: Request) -> Response:
    try:
        return JSONResponse({"tools": bridge.tool_specs(await _grant(request))})
    except Exception as e:
        return _failed(e)


async def call_tool(request: Request) -> Response:
    try:
        grant = await _grant(request)
        text = await bridge.call_tool(grant, request.path_params["name"], await _body(request))
    except Exception as e:
        return _failed(e)
    return JSONResponse({"text": text})


async def media(request: Request) -> Response:
    try:
        grant = await _grant(request)
        body = await _body(request)
        media = await bridge.fetch_media(grant, body.get("ref") if isinstance(body, dict) else None)
    except Exception as e:
        return _failed(e)
    headers = {NAME_HEADER: quote(media.name, safe="")}
    if isinstance(media.data, bytes):
        return Response(media.data, media_type=media.content_type, headers=headers)
    return StreamingResponse(media.data, media_type=media.content_type, headers=headers)


APP = Starlette(
    routes=[
        Route("/v1/tools", list_tools, methods=["GET"]),
        Route("/v1/tools/{name}", call_tool, methods=["POST"]),
        Route("/v1/media", media, methods=["POST"]),
    ]
)


# --- the server -------------------------------------------------------------------------------------------------------


class _Server(uvicorn.Server):
    """A second server inside the bot process: NoneBot's own server owns the signal handlers."""

    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self.listening = asyncio.Event()

    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        yield

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets)  # exits when it can't bind
        self.listening.set()


_running: tuple[_Server, asyncio.Task[None]] | None = None


async def _serve(server: _Server) -> None:
    try:
        await server.serve()
    except SystemExit:  # uvicorn exits when it can't bind; must not reach the event loop
        pass
    except Exception:
        LOGGER.exception("tool bridge server failed")


def _stopped(_task: asyncio.Task[None]) -> None:
    set_serving(False)


async def start_bridge() -> None:
    """Serve the bridge when ``YGG_RELAY_URL`` is set. Returns once it listens; ``bridge_url()`` stays None (code in
    workspaces can't call the bot) when it can't."""
    global _running
    if _running is not None or not APP_CONFIG.bridge_url:
        return
    # No log_config/log_level/access_log: anything else makes uvicorn reconfigure the process-wide
    # uvicorn.* loggers that core.log routes into loguru.
    config = uvicorn.Config(
        APP,
        host=APP_CONFIG.host,
        port=APP_CONFIG.bridge_port,
        lifespan="off",
        log_config=None,
        timeout_graceful_shutdown=5,
    )
    server = _Server(config)
    task = asyncio.create_task(_serve(server), name="tool-bridge")
    listening = asyncio.create_task(server.listening.wait())
    await asyncio.wait({listening, task}, timeout=_START_TIMEOUT_S, return_when=asyncio.FIRST_COMPLETED)
    listening.cancel()
    if not server.listening.is_set():
        server.should_exit = True
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
        LOGGER.error("tool bridge could not listen on {}:{}; it is off", APP_CONFIG.host, APP_CONFIG.bridge_port)
        return
    _running = server, task
    set_serving(True)
    task.add_done_callback(_stopped)
    LOGGER.info(
        "tool bridge on {}:{} (workspaces use {})", APP_CONFIG.host, APP_CONFIG.bridge_port, APP_CONFIG.bridge_url
    )


async def stop_bridge() -> None:
    global _running
    if _running is None:
        return
    (server, task), _running = _running, None
    set_serving(False)
    server.should_exit = True
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await task
