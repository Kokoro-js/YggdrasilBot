"""Outbound HTTP proxy resolution for web/search/X tools (read_url, web_search, read_x, search_x)."""

import asyncio
import contextlib
import importlib.util
import ipaddress
from collections import OrderedDict
from urllib.parse import urlsplit
from weakref import WeakKeyDictionary

import httpx

from yggdrasil.core.config import APP_CONFIG
from yggdrasil.core.runtime import snapshot

_HTTP2_AVAILABLE = importlib.util.find_spec("h2") is not None
_SHARED_LIMITS = httpx.Limits(max_connections=32, max_keepalive_connections=16, keepalive_expiry=30.0)
_MAX_SHARED_PER_LOOP = 8
_shared_clients: WeakKeyDictionary[
    asyncio.AbstractEventLoop, OrderedDict[tuple[str | None, bool], httpx.AsyncClient]
] = WeakKeyDictionary()
_closing_tasks: set[asyncio.Task[None]] = set()

_LOCAL_SUFFIXES = (
    ".localhost",
    ".local",
    ".localdomain",
    ".internal",
    ".intranet",
    ".lan",
    ".home.arpa",
    ".svc",
    ".cluster.local",
)


def validate_proxy_url(value: str) -> str:
    """Normalize and validate an optional HTTP(S) proxy URL (empty string disables)."""
    raw = value.strip()
    if not raw:
        return ""
    parsed = urlsplit(raw)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("联网代理仅支持 http:// 或 https:// 地址，例如 http://127.0.0.1:7890")
    return raw


def web_proxy(override: str | None = None) -> str | None:
    """Configured proxy URL for web/search/X tools: explicit override > dashboard setting > YGG_WEB_PROXY."""
    if override is not None:
        return override.strip() or None
    configured = snapshot().settings().tools.web_proxy.strip()
    if configured:
        return configured
    env = (APP_CONFIG.web_proxy or "").strip()
    return env or None


def is_local_target(url: str) -> bool:
    """Whether ``url`` points to a local, private or cluster host that should bypass the outbound proxy."""
    host = (urlsplit(url).hostname or "").lower().removesuffix(".")
    if not host:
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return host == "localhost" or host.endswith(_LOCAL_SUFFIXES) or "." not in host
    return not (addr.is_global and not addr.is_multicast)


def proxy_for(url: str, proxy: str | None = None) -> str | None:
    """Proxy to use when requesting ``url`` (``None`` for local targets or when no proxy is configured)."""
    resolved = web_proxy(proxy)
    if not resolved or is_local_target(url):
        return None
    return resolved


def outbound_client(
    *,
    target_url: str | None = None,
    proxy: str | None = None,
    timeout: float | httpx.Timeout | None = None,
    headers: dict[str, str] | None = None,
    follow_redirects: bool = False,
) -> httpx.AsyncClient:
    """``httpx.AsyncClient`` wired with the configured web proxy (bypassed for local targets)."""
    resolved = proxy_for(target_url, proxy) if target_url is not None else web_proxy(proxy)
    return httpx.AsyncClient(
        proxy=resolved,
        trust_env=False,
        follow_redirects=follow_redirects,
        timeout=timeout if timeout is not None else httpx.Timeout(5.0),
        headers=headers,
    )


def shared_outbound_client(
    *,
    target_url: str | None = None,
    proxy: str | None = None,
    follow_redirects: bool = False,
) -> httpx.AsyncClient:
    """Loop-scoped pooled ``httpx.AsyncClient`` (Keep-Alive + HTTP/2 when ``h2`` is installed).

    Keyed by ``(resolved_proxy, follow_redirects)`` so proxy changes in the dashboard take effect
    immediately and concurrent/multi-turn calls reuse the warm proxy tunnel and TLS session.
    """
    resolved = proxy_for(target_url, proxy) if target_url is not None else web_proxy(proxy)
    loop = asyncio.get_running_loop()
    pool = _shared_clients.get(loop)
    if pool is None:
        pool = OrderedDict()
        _shared_clients[loop] = pool
    key = (resolved, follow_redirects)
    existing = pool.get(key)
    if existing is not None and not existing.is_closed:
        pool.move_to_end(key)
        return existing
    client = httpx.AsyncClient(
        proxy=resolved,
        trust_env=False,
        follow_redirects=follow_redirects,
        http2=_HTTP2_AVAILABLE,
        limits=_SHARED_LIMITS,
        timeout=httpx.Timeout(15.0),
    )
    pool[key] = client
    pool.move_to_end(key)
    while len(pool) > _MAX_SHARED_PER_LOOP:
        _, evicted = pool.popitem(last=False)
        if not evicted.is_closed:
            task = loop.create_task(evicted.aclose())
            _closing_tasks.add(task)
            task.add_done_callback(_closing_tasks.discard)
    return client


async def close_shared_clients() -> None:
    """Close all pooled outbound clients created on the running event loop."""
    pool = _shared_clients.pop(asyncio.get_running_loop(), None)
    if not pool:
        return
    for client in pool.values():
        if not client.is_closed:
            with contextlib.suppress(Exception):
                await client.aclose()
