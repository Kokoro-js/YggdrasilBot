"""Remote page fetch for ``read_url``: the DeepSeek Fetch API, tried when the local tiers cannot read a page.

DeepSeek fetches from its own crawler (often serving a cached copy) and returns Markdown; it reaches CN platforms
our datacenter IP cannot. The key comes from the dashboard's search providers (kind ``deepseek``); every call
counts toward that provider's monthly limit. Docs: https://api-docs.deepseek.com/guides/search/
"""

import re

import httpx

from yggdrasil.core.log import LOGGER
from yggdrasil.core.runtime import SearchProviderInfo
from yggdrasil.tools.net import shared_outbound_client
from yggdrasil.tools.quota import reserve_quota
from yggdrasil.tools.web.model import Extracted

_TIMEOUT = 30.0
# DeepSeek backslash-escapes ASCII punctuation all over its Markdown (`\:` `\-` `\.`): noise for the model.
_MD_ESCAPE_RE = re.compile(r"\\([!-/:-@\[-`{-~])")


async def deepseek_fetch(provider: SearchProviderInfo, url: str) -> Extracted | None:
    """Fetch ``url`` through DeepSeek; ``None`` when it has no usable content, the call failed or the monthly limit
    is used up."""
    if not await reserve_quota(provider):
        return None
    endpoint = provider.base_url.rstrip("/") + "/v1/tools/fetch"
    try:
        provider_proxy = str(provider.params.get("proxy") or "").strip() or None
        own = shared_outbound_client(target_url=endpoint, proxy=provider_proxy)
        resp = await own.post(
            endpoint,
            json={"url": url},
            headers={"Authorization": f"Bearer {provider.api_key}"},
            timeout=_TIMEOUT,
        )
    except httpx.HTTPError as exc:
        LOGGER.warning("deepseek fetch failed for {}: {!r}", httpx.URL(url).host, exc)
        return None
    if resp.status_code != 200:
        # 404: no usable content, 403: refused by policy; anything else (quota, auth, outage) is worth a log line.
        if resp.status_code not in (403, 404):
            LOGGER.warning("deepseek fetch HTTP {} for {}: {}", resp.status_code, httpx.URL(url).host, resp.text[:200])
        return None
    try:
        data = resp.json()
    except ValueError:
        return None
    content = _MD_ESCAPE_RE.sub(r"\1", str(data.get("content") or "")).strip()
    if not content:
        return None
    return Extracted(url, str(data.get("title") or ""), content, "remote:deepseek")
