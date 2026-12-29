"""Shared provider probe and capability refresh helpers (used by ``admin.providers`` and ``cli``)."""

import time
from collections.abc import Sequence
from typing import Any, cast
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from yggdrasil.core.audit import NotFound
from yggdrasil.core.config import APP_CONFIG
from yggdrasil.core.crypto import decrypt
from yggdrasil.core.db.models import Provider, SettingsDoc
from yggdrasil.core.db.session import get_session
from yggdrasil.llm.catalog import DEFAULT_TWINS, MANUAL_PREFIX, Catalog, ManualCaps, upstream_caps
from yggdrasil.llm.protocols import gemini_root, is_gemini_host

# ``settings`` row holding the console's twin list: ``{"twins": [[part of a model id, its stand-in], ...]}``.
TWINS_KEY = "llm.twins"


def _origin(url: str) -> tuple[str, str]:
    parsed = urlsplit(url.strip())
    return parsed.scheme.lower(), parsed.netloc.lower()


def other_host(old_url: str, new_url: str) -> bool:
    """Whether an address change moves to another host or scheme. A stored key must not follow it there: whoever
    changes the address could not read the key, and the new host would."""
    return _origin(old_url) != _origin(new_url)


class ProviderProbe(BaseModel):
    ok: bool
    status_code: int | None = None
    latency_ms: int
    model_count: int | None = None
    error: str | None = None


class _ModelsError(Exception):
    def __init__(self, error: str, status_code: int | None = None) -> None:
        super().__init__(error)
        self.error, self.status_code = error, status_code


async def _get_models(client: httpx.AsyncClient, url: str, headers: dict[str, str]) -> tuple[int, list[dict[str, Any]]]:
    try:
        resp = await client.get(url, headers=headers)
    except httpx.HTTPError as e:
        raise _ModelsError(f"{type(e).__name__}: {e}") from e
    if resp.status_code >= 400:
        raise _ModelsError(resp.text[:500] or resp.reason_phrase, resp.status_code)
    try:
        data = resp.json().get("data", [])
    except (ValueError, AttributeError) as e:
        raise _ModelsError(f"无法解析 /models 响应: {e}", resp.status_code) from e
    if not isinstance(data, list):
        raise _ModelsError("无法解析 /models 响应: data 不是列表", resp.status_code)
    return resp.status_code, [m for m in cast(list[Any], data) if isinstance(m, dict) and "id" in m]


async def _get_gemini_models(
    client: httpx.AsyncClient, url: str, headers: dict[str, str]
) -> tuple[int, list[dict[str, Any]]]:
    try:
        resp = await client.get(url, headers=headers)
    except httpx.HTTPError as e:
        raise _ModelsError(f"{type(e).__name__}: {e}") from e
    if resp.status_code >= 400:
        raise _ModelsError(resp.text[:500] or resp.reason_phrase, resp.status_code)
    try:
        models = resp.json().get("models", [])
    except (ValueError, AttributeError) as e:
        raise _ModelsError(f"无法解析 /models 响应: {e}", resp.status_code) from e
    if not isinstance(models, list):
        raise _ModelsError("无法解析 /models 响应: models 不是列表", resp.status_code)
    return resp.status_code, [
        {"id": str(m["name"]).removeprefix("models/")}
        for m in cast(list[Any], models)
        if isinstance(m, dict) and isinstance(m.get("name"), str) and m["name"].strip()
    ]


async def fetch_models(p: Provider) -> tuple[ProviderProbe, list[str], dict[str, dict[str, Any]]]:
    """Model ids plus the capabilities the provider itself reports (empty unless OpenRouter-style).

    OpenRouter lists only text-output models by default, so when items carry ``architecture`` the
    image-output models are fetched too and merged. Anthropic-format providers authenticate with
    ``x-api-key`` + ``anthropic-version`` (falling back to ``Authorization: Bearer`` for gateways
    that require Bearer auth on ``/models``) and try ``/v1/models`` when ``base_url`` omits ``/v1``.
    Native Gemini endpoints (without ``/openai``) query ``/v1beta/models`` with ``x-goog-api-key``.
    """
    api_key = decrypt(p.api_key_enc) if p.api_key_enc else None
    base = p.base_url.rstrip("/")
    native_gemini = p.api_format != "anthropic" and is_gemini_host(base) and not base.lower().endswith("/openai")
    url = f"{gemini_root(base)}/v1beta/models?pageSize=1000" if native_gemini else f"{base}/models"
    headers = {"User-Agent": APP_CONFIG.llm_user_agent, **p.headers}
    if p.api_format == "anthropic":
        headers.setdefault("anthropic-version", "2023-06-01")
        if api_key and "x-api-key" not in {k.lower() for k in headers}:
            headers["x-api-key"] = api_key
    elif native_gemini:
        if api_key and "x-goog-api-key" not in {k.lower() for k in headers}:
            headers["x-goog-api-key"] = api_key
    elif api_key:
        headers.setdefault("Authorization", f"Bearer {api_key}")
    started = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(20, connect=10)) as client:
            if native_gemini:
                status, items = await _get_gemini_models(client, url, headers)
            else:
                try:
                    status, items = await _get_models(client, url, headers)
                except _ModelsError as first_err:
                    if p.api_format != "anthropic":
                        raise
                    if first_err.status_code == 404 and not base.endswith("/v1"):
                        url = f"{base}/v1/models"
                        status, items = await _get_models(client, url, headers)
                    elif first_err.status_code in (401, 403) and api_key:
                        bearer_headers = {"User-Agent": APP_CONFIG.llm_user_agent, **p.headers}
                        bearer_headers.setdefault("Authorization", f"Bearer {api_key}")
                        status, items = await _get_models(client, url, bearer_headers)
                    else:
                        raise
                if any(upstream_caps(str(m["id"]), m) is not None for m in items):
                    _, extra = await _get_models(client, f"{url}?output_modalities=image", headers)
                    items += extra
    except _ModelsError as e:
        latency = int((time.perf_counter() - started) * 1000)
        return ProviderProbe(ok=False, status_code=e.status_code, latency_ms=latency, error=e.error), [], {}
    latency = int((time.perf_counter() - started) * 1000)
    ids = sorted({str(m["id"]) for m in items})
    upstream = {str(m["id"]): c.model_dump() for m in items if (c := upstream_caps(str(m["id"]), m))}
    probe = ProviderProbe(ok=True, status_code=status, latency_ms=latency, model_count=len(ids))
    return probe, ids, upstream


async def provider_id(name: str) -> int:
    async with get_session() as s:
        pid = await s.scalar(select(Provider.id).where(Provider.name == name))
    if pid is None:
        raise NotFound(f"没有叫 {name} 的 provider")
    return pid


async def load_twins(session: AsyncSession) -> tuple[tuple[str, str], ...]:
    """The twin list saved in the console, or the built-in one while none was saved."""
    doc = await session.get(SettingsDoc, TWINS_KEY)
    if doc is None:
        return DEFAULT_TWINS
    return tuple((str(name), str(twin)) for name, twin in doc.value["twins"])


def apply_caps(p: Provider, catalog: Catalog | None, twins: Sequence[tuple[str, str]]) -> None:
    """Recompute ``model_caps``: what was typed in by hand, else the alias, the stored upstream caps and models.dev."""
    aliases = {str(k): str(v) for k, v in (p.model_aliases or {}).items()}
    upstream = p.upstream_caps or {}
    if catalog is not None:
        caps = catalog.resolve([str(m) for m in p.models or ()], aliases, upstream, twins)
    else:
        # models.dev unreachable: still take what the provider reports, keep the rest from last time. A hand-typed
        # entry is not kept that way: it may have just been removed.
        kept = {k: v for k, v in (p.model_caps or {}).items() if not str(v["catalog_id"]).startswith(MANUAL_PREFIX)}
        caps = {**kept, **{k: v for k, v in upstream.items() if k not in aliases}}
    manual = {str(m): ManualCaps.model_validate(c).caps(str(m)).model_dump() for m, c in (p.manual_caps or {}).items()}
    p.model_caps = {**caps, **manual}
