"""The tool bridge's HTTP side, served by the relay's server (same port, so the sandbox network policy needs nothing
new). Bearer tokens; errors are ``{"error": "<message>"}``:

- ``GET /v1/tools`` → ``{"tools": [{"name", "description", "parameters"}]}``, the tools the token may call;
- ``POST /v1/tools/{name}`` with the arguments as a JSON object → ``{"text": "<result>"}`` (tool failures are result
  text, as the model sees them); 401 bad token, 403 tool not allowed, 404 unknown tool, 422 invalid arguments,
  429 call limit reached;
- ``POST /v1/media`` with ``{"ref": "img#3"}``, or ``"chat?days=7"`` for the group's stored chat → the bytes,
  ``Content-Type`` and ``X-Ygg-File-Name`` (percent-encoded UTF-8); 400 not an image or file, 403 chat not allowed,
  404 unknown ref, 413 too big, 422 bad chat conditions, 429 call limit reached.

What a token may do and how a call runs is :mod:`yggdrasil.agent.bridge`.
"""

import json
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from yggdrasil.core.log import LOGGER
from yggdrasil.relay.grants import Grant, authenticate, request_token

NAME_HEADER = "X-Ygg-File-Name"
# Tool arguments and media refs are small JSON payloads; cap them so workspace code can't make the bot buffer gigabytes.
MAX_BODY_BYTES = 1 * 1024 * 1024


class Refused(Exception):
    """A bridge request the bot turns down: the HTTP status and the message the code gets."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass(frozen=True, slots=True)
class Media:
    data: bytes | AsyncIterator[bytes]  # an iterator is sent as it comes: it may be more than fits in memory
    name: str  # a plain file name
    content_type: str


@dataclass(frozen=True, slots=True)
class ToolBridge:
    """The bot's side of the bridge, registered at startup by ``yggdrasil.agent.bridge``."""

    tool_specs: Callable[[Grant], list[dict[str, Any]]]
    call_tool: Callable[[Grant, str, object], Awaitable[str]]
    fetch_media: Callable[[Grant, object], Awaitable[Media]]


_registered: ToolBridge | None = None


def register(bridge: ToolBridge) -> None:
    global _registered
    _registered = bridge


def _bridge() -> ToolBridge:
    if _registered is None:
        raise Refused(503, "工具桥接未就绪")
    return _registered


class BodyTooLarge(Exception):
    """A request body exceeded the route's size cap."""


async def read_body(request: Request, max_bytes: int) -> bytes:
    """Read a request body up to ``max_bytes``, refusing both declared and streamed overshoots without buffering."""
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            if int(declared) > max_bytes:
                raise BodyTooLarge
        except ValueError:
            pass
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > max_bytes:
            raise BodyTooLarge
        chunks.append(chunk)
    return b"".join(chunks)


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status)


async def _grant(request: Request) -> Grant:
    token = request_token(request.headers)
    if token is None:
        raise Refused(401, "缺少令牌（Authorization: Bearer <YGG_BRIDGE_TOKEN>）")
    grant = await authenticate(token)
    if grant is None:
        raise Refused(401, "令牌无效或已过期（它只在发起它的那次回复或后台任务进行期间有效）")
    return grant


async def _body(request: Request) -> object:
    """The JSON body (``{}`` when empty); None when it isn't JSON, for the call to refuse as invalid arguments."""
    try:
        raw = await read_body(request, MAX_BODY_BYTES)
    except BodyTooLarge:
        raise Refused(413, f"请求体太大（超过 {MAX_BODY_BYTES // 1024 // 1024} MiB）") from None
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
        return JSONResponse({"tools": _bridge().tool_specs(await _grant(request))})
    except Exception as e:
        return _failed(e)


async def call_tool(request: Request) -> Response:
    try:
        grant = await _grant(request)
        text = await _bridge().call_tool(grant, request.path_params["name"], await _body(request))
    except Exception as e:
        return _failed(e)
    return JSONResponse({"text": text})


async def media(request: Request) -> Response:
    try:
        grant = await _grant(request)
        body = await _body(request)
        media = await _bridge().fetch_media(grant, body.get("ref") if isinstance(body, dict) else None)
    except Exception as e:
        return _failed(e)
    headers = {NAME_HEADER: quote(media.name, safe="")}
    if isinstance(media.data, bytes):
        return Response(media.data, media_type=media.content_type, headers=headers)
    return StreamingResponse(media.data, media_type=media.content_type, headers=headers)


def routes() -> list[Route]:
    return [
        Route("/v1/tools", list_tools, methods=["GET"]),
        Route("/v1/tools/{name}", call_tool, methods=["POST"]),
        Route("/v1/media", media, methods=["POST"]),
    ]
