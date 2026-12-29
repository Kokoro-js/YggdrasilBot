"""The dashboard's API, in process, for the ops agent: whatever the console can do, a superuser can ask for in chat.

Requests go through the admin app itself (``connect``, at startup), so validation, the ``config_audit`` row (actor
``qq:<uid>``) and the hot reload are the dashboard's own. A route marked ``schema.NEEDS_CONFIRM`` is not run when
the agent asks for it: ``ops.tools`` holds the call (``hold``, in Redis for ten minutes) and runs it only once the
superuser confirms it in a later instruction (``ops.tools.confirm_pending``).
"""

import json
import re
from functools import cache
from typing import Any
from urllib.parse import parse_qsl

import httpx
from fastapi import FastAPI, Request
from pydantic import BaseModel

from yggdrasil.core.errors import ToolError
from yggdrasil.core.kv import redis_client
from yggdrasil.core.schema import NEEDS_CONFIRM

HOLD_S = 600
_ACTOR = "x-ops-actor"


class Call(BaseModel):
    """One request to the admin API, as the agent asked for it."""

    method: str
    path: str  # below ``/api``, parameters filled in
    query: dict[str, Any] | None = None
    body: dict[str, Any] | None = None

    def __str__(self) -> str:
        return f"{self.method} {self.path}"


def parse(method: str, path: str, query: dict[str, Any] | None, body: dict[str, Any] | None) -> Call:
    """The call as the routes know it: no ``/api`` in front, a query written into the path moved to ``query``."""
    path, _, written = path.strip().partition("?")
    path = "/" + path.strip("/")
    if path.startswith("/api/"):
        path = path[4:]
    return Call(
        method=method.strip().upper(), path=path, query={**dict(parse_qsl(written)), **(query or {})} or None, body=body
    )


async def actor(request: Request) -> str:
    """Who a request acts for, in place of the console's login check (``admin.build_api``)."""
    return request.headers[_ACTOR]


_api: FastAPI | None = None


def connect(api: FastAPI) -> None:
    """The admin API to call: a copy that no socket serves, built with ``actor``."""
    global _api
    _api = api


def _app() -> FastAPI:
    if _api is None:
        raise RuntimeError("ops.panel.connect was not called")
    return _api


def _marked(extra: dict[str, Any] | None) -> bool:
    return extra is not None and NEEDS_CONFIRM.items() <= extra.items()


def _area(path: str) -> str:
    return path.strip("/").split("/", 1)[0]


def areas() -> list[str]:
    """The parts of the console, by the first segment of their paths."""
    return sorted({_area(path) for path in _app().openapi()["paths"]})


def _shape(schema: dict[str, Any], defs: dict[str, Any], seen: tuple[str, ...] = ()) -> Any:
    """A JSON schema as a sketch to fill in: an object as a dict (``name?`` may be left out), a type as a word."""
    if ref := schema.get("$ref"):
        name = ref.rsplit("/", 1)[-1]
        return name if name in seen else _shape(defs[name], defs, (*seen, name))
    note = f"（{schema['description']}）" if schema.get("description") else ""
    if options := schema.get("anyOf") or schema.get("oneOf"):
        shapes = [_shape(option, defs, seen) for option in options]
        if all(isinstance(shape, str) for shape in shapes):
            return " | ".join(shapes) + note
        solid = [shape for shape in shapes if shape != "null"]
        return solid[0] if len(solid) == 1 else solid
    if "enum" in schema:
        return " | ".join(json.dumps(value, ensure_ascii=False) for value in schema["enum"]) + note
    kind = schema.get("type", "any")
    if kind == "object" and "properties" in schema:
        required = set(schema.get("required", ()))
        return {
            name if name in required else f"{name}?": _shape(sub, defs, seen)
            for name, sub in schema["properties"].items()
        }
    if kind == "array":
        return [_shape(schema.get("items", {}), defs, seen)]
    return kind + note


def reference(area: str) -> list[dict[str, Any]]:
    """The operations of one part of the console: how to call each, its parameters and the fields of its body."""
    doc = _app().openapi()
    defs = doc.get("components", {}).get("schemas", {})
    found: list[dict[str, Any]] = []
    for path, item in doc["paths"].items():
        if _area(path) != area:
            continue
        for method, op in item.items():
            entry: dict[str, Any] = {"call": f"{method.upper()} {path}", "does": op.get("description") or op["summary"]}
            if params := op.get("parameters"):
                entry["params"] = {
                    p["name"] if p.get("required") else f"{p['name']}?": _shape(p["schema"], defs) for p in params
                }
            if content := op.get("requestBody", {}).get("content"):
                entry["body"] = _shape(next(iter(content.values()))["schema"], defs)
            if _marked(op):
                entry["confirm"] = True
            found.append(entry)
    return found


@cache
def _operations() -> list[tuple[str, re.Pattern[str], bool]]:
    """Every operation as (method, what its path matches, marked); of two paths a request fits, the more literal
    one comes first, as the routers declare them (``/stickers/drops`` before ``/stickers/{sticker_id}``)."""
    found: list[tuple[str, re.Pattern[str], bool]] = []
    for path, item in sorted(_app().openapi()["paths"].items(), key=lambda entry: entry[0].count("{")):
        parts = re.split(r"(\{[^}]*\})", path)
        pattern = re.compile("".join("[^/]+" if part.startswith("{") else re.escape(part) for part in parts))
        found += [(method.upper(), pattern, _marked(op)) for method, op in item.items()]
    return found


def needs_confirm(call: Call) -> bool:
    """Whether the operation that takes ``call`` is marked; ToolError when none does."""
    for method, pattern, marked in _operations():
        if method == call.method and pattern.fullmatch(call.path):
            return marked
    raise ToolError(f"没有 {call} 这个接口，先用 api_reference 查")


def _reason(detail: Any) -> str:
    """The ``detail`` of an API error (a sentence, or what is wrong with each field) as one line."""
    if isinstance(detail, list):
        return "；".join(f"{'.'.join(str(x) for x in d.get('loc', [])[1:])}: {d.get('msg')}" for d in detail)
    return str(detail)


async def send(call: Call, actor: str) -> str:
    """Run ``call`` as ``actor`` and give the answer as text; an error status is a ToolError with the API's reason."""
    transport = httpx.ASGITransport(app=_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://ops") as client:
        r = await client.request(call.method, call.path, params=call.query, json=call.body, headers={_ACTOR: actor})
    is_json = r.headers.get("content-type", "").startswith("application/json")
    if r.is_error:
        raise ToolError(_reason(r.json().get("detail")) if is_json else r.text[:300])
    if not is_json:
        return f"（{r.headers.get('content-type', '没有类型')}，{len(r.content)} 字节：不是文字，对话里看不了）"
    return r.text


def _hold_key(user_id: int) -> str:
    return f"ygg:ops:held:{user_id}"


async def hold(user_id: int, calls: str) -> None:
    """Keep ``calls`` (what ``ops.tools`` wrote down) for this superuser's confirmation, in place of any held before."""
    await redis_client().set(_hold_key(user_id), calls, ex=HOLD_S)


async def held(user_id: int) -> str | None:
    """What waits for this superuser's confirmation, as stored."""
    raw = await redis_client().get(_hold_key(user_id))
    return None if raw is None else str(raw)


async def release(user_id: int, stored: str) -> None:
    """Take what is held out to run it, if it still is ``stored``; ToolError when it ran, expired or was replaced."""
    if await held(user_id) != stored or not await redis_client().delete(_hold_key(user_id)):
        raise ToolError("等待确认的操作已经执行过、过期了，或者换成了另一个：这次没有执行，要做就请管理员重新说一遍")
