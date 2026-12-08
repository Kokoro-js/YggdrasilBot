"""Outbound HTTP proxy resolution for web/search/X tools (read_url, web_search, read_x, search_x)."""

import ipaddress
from urllib.parse import urlsplit

import httpx

from yggdrasil.config import APP_CONFIG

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
    from yggdrasil.runtime import snapshot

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
