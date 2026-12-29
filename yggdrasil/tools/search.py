"""Web search: one function per backend kind, plus the provider pool behind the ``web_search`` tool.

Providers are admin-configured (dashboard), so their URLs are trusted and get no SSRF guard. The ``x`` kind holds
the X API token for ``search_x`` / ``read_x`` (``yggdrasil.tools.x``) and the ``grok`` kind the xAI key for
``search_x`` (``yggdrasil.tools.grok``); neither is part of the ``web_search`` pool.
"""

import asyncio
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, TypeIs

import httpx

from yggdrasil.core.errors import ToolError
from yggdrasil.core.log import LOGGER
from yggdrasil.core.metrics import SEARCH_REQUESTS
from yggdrasil.core.runtime import SearchProviderInfo
from yggdrasil.core.schema import Hit
from yggdrasil.core.telemetry import TRACER
from yggdrasil.tools import grok, x
from yggdrasil.tools.net import shared_outbound_client
from yggdrasil.tools.quota import reserve_quota
from yggdrasil.tools.shapes import as_dict, as_list, as_text

WEB_KINDS = ("searxng", "exa", "deepseek", "gemini")
KINDS = (*WEB_KINDS, "x", "grok")
DEFAULT_BASE_URLS = {
    "exa": "https://api.exa.ai",
    "deepseek": "https://api.deepseek.com",
    "gemini": "https://generativelanguage.googleapis.com",
    "x": "https://api.x.com",
    "grok": "https://api.x.ai",
}
DEFAULT_ENGINE_HINTS: dict[str, str] = {
    "deepseek": (
        "国内生态与中文互联网（新闻/公告/百科/公众号/知乎/贴吧/B站）、实时热点，"
        "以及精确关键词、报错码、版本号和 site:/引号 语法检索（响应快、通用查询优先）"
    ),
    "exa": (
        "神经语义检索与高质量海外专业索引：技术/API 文档、GitHub 仓库、学术论文、"
        "英文深度博客、海外社区/Wiki 与概念/原理探索（不擅长国内站点和严格精确短语）"
    ),
    "gemini": "Google 全网实时检索：突发新闻、冷门长尾网页与多语种精确事实核查（延迟偏高）",
    "searxng": "多引擎聚合网页搜索：通用精确关键词检索",
}
type TimeRange = Literal["day", "week", "month", "year"]  # pages published within the last ...
TIME_RANGES = frozenset({"day", "week", "month", "year"})
_TIME_RANGE_DAYS: dict[TimeRange, int] = {"day": 1, "week": 7, "month": 31, "year": 366}
_SNIPPET_CHARS = 300
# Exa highlights, DeepSeek summaries and Gemini grounding segments are written for models: worth more room.
_LONG_SNIPPET_CHARS = 600
_DEEPSEEK_MAX_QUERY = 128
_GEMINI_DEFAULT_MODEL = "gemini-2.5-flash"
_GEMINI_TIMEOUT = 30.0
_GEMINI_REDIRECT_TIMEOUT = 5.0
_GEMINI_REDIRECT_HOST = "vertexaisearch.cloud.google.com"
_GEMINI_REDIRECT_PREFIX = "/grounding-api-redirect/"
_GEMINI_SYSTEM = "使用 Google Search 检索用户查询并返回简明、客观的事实摘要，只写检索到的内容，不要编造。"
_TIMEOUT = 15.0


class SearchBackendError(Exception):
    """One provider failed (network, HTTP status, bad payload); the pool moves on to the next."""


class QuotaUsedUp(SearchBackendError):
    """The provider's monthly limit is used up."""


def web_search_engines(providers: Sequence[SearchProviderInfo]) -> list[tuple[str, SearchProviderInfo, str]]:
    """Enabled web-search providers as ``(label, provider, hint)`` in priority order.

    ``label`` uses ``kind`` when only one enabled provider has that kind (e.g. ``exa``, ``deepseek``),
    and falls back to ``name`` when multiple enabled providers share a kind. ``hint`` reads
    ``params["hint"]`` (or ``params["description"]``) with a built-in default per kind.
    """
    candidates = [p for p in providers if p.enabled and p.kind in WEB_KINDS]
    kind_counts = Counter(p.kind for p in candidates)
    out: list[tuple[str, SearchProviderInfo, str]] = []
    for p in candidates:
        label = p.kind if kind_counts[p.kind] == 1 else p.name
        custom_hint = str(p.params.get("hint") or p.params.get("description") or "").strip()
        hint = custom_hint or DEFAULT_ENGINE_HINTS.get(p.kind, p.kind)
        out.append((label, p, hint))
    return out


def order_providers(candidates: Sequence[SearchProviderInfo], engine: str | None) -> list[SearchProviderInfo]:
    """Move providers matching ``engine`` (exact name first, then kind, case-insensitive) to the front,
    keeping the remaining providers behind them as fallback."""
    if not engine or not (key := engine.strip().lower()):
        return list(candidates)
    matched = [p for p in candidates if p.name.lower() == key]
    if not matched:
        matched = [p for p in candidates if p.kind.lower() == key]
    if not matched:
        return list(candidates)
    matched_ids = {id(p) for p in matched}
    return matched + [p for p in candidates if id(p) not in matched_ids]


async def web_search_with_provider(
    query: str,
    providers: Sequence[SearchProviderInfo],
    *,
    n: int = 6,
    time_range: TimeRange | None = None,
    engine: str | None = None,
) -> tuple[list[Hit], SearchProviderInfo | None]:
    """Like :func:`web_search`, also returning the provider that produced the hits (or ``None`` if empty)."""
    query = query.strip()
    if not query:
        raise ToolError("搜索关键词不能为空")
    if time_range is not None and time_range not in TIME_RANGES:
        raise ToolError("time_range 只能是 day、week、month、year 之一")
    candidates = order_providers([p for p in providers if p.enabled and p.kind in WEB_KINDS], engine)
    if not candidates:
        raise ToolError("没有可用的搜索源")
    any_answered = False
    with TRACER.start_as_current_span("tool.web_search") as span:
        for p in candidates:
            attrs = {"provider": p.name, "kind": p.kind}
            try:
                hits = await search_with(p, query, n=n, time_range=time_range)
            except QuotaUsedUp:
                SEARCH_REQUESTS.add(1, {**attrs, "outcome": "quota"})
                continue
            except SearchBackendError as e:
                LOGGER.warning("search provider {} failed: {}", p.name, e)
                SEARCH_REQUESTS.add(1, {**attrs, "outcome": "error"})
                continue
            any_answered = True
            SEARCH_REQUESTS.add(1, {**attrs, "outcome": "ok" if hits else "empty"})
            if hits:
                span.set_attribute("ygg.search.provider", p.name)
                return hits, p
    if any_answered:
        return [], None
    raise ToolError("搜索服务暂时不可用，请稍后再试")


async def web_search(
    query: str,
    providers: Sequence[SearchProviderInfo],
    *,
    n: int = 6,
    time_range: TimeRange | None = None,
    engine: str | None = None,
) -> list[Hit]:
    """Try enabled providers in priority order (preferring ``engine`` when specified); the first one that returns
    hits wins.

    A provider is skipped when its monthly limit is used up, and passed over when it fails or
    returns nothing. No hits anywhere is an empty list; every provider failing is a ToolError.
    """
    hits, _ = await web_search_with_provider(query, providers, n=n, time_range=time_range, engine=engine)
    return hits


async def search_with(p: SearchProviderInfo, query: str, *, n: int, time_range: TimeRange | None = None) -> list[Hit]:
    """Query a single provider; every call counts against its monthly limit. An ``x`` provider answers with X News
    stories, a ``grok`` provider with Grok's X search summary and the posts it cited."""
    if p.kind == "grok":  # counts the call itself
        return await _grok_hits(p, query)
    if not await reserve_quota(p):
        raise QuotaUsedUp("本月额度已用完")
    if p.kind == "x":
        return await _x_news_hits(p, query, n)
    if p.kind == "gemini":
        return await _gemini_hits(p, query, n, time_range)
    if p.kind == "searxng":
        request, snippet = _searxng_request(p, query, time_range), _searxng_snippet
    elif p.kind == "exa":
        request, snippet = _exa_request(p, query, n, time_range), _exa_snippet
    elif p.kind == "deepseek":
        request, snippet = _deepseek_request(p, query, n, time_range), _deepseek_snippet
    else:
        raise SearchBackendError(f"unknown kind {p.kind!r}")
    request.extensions["timeout"] = httpx.Timeout(_TIMEOUT).as_dict()
    try:
        provider_proxy = str(p.params.get("proxy") or "").strip() or None
        own = shared_outbound_client(target_url=str(request.url), proxy=provider_proxy)
        response = await own.send(request)
    except httpx.HTTPError as e:
        raise SearchBackendError(f"{type(e).__name__}: {e}") from e
    if response.status_code != 200:
        raise SearchBackendError(f"HTTP {response.status_code}: {response.text[:200]}")
    try:
        payload = response.json()
    except ValueError as e:
        raise SearchBackendError("response is not JSON") from e
    return _hits(payload, n, snippet)


def _hits(payload: object, n: int, snippet: Callable[[dict[str, Any]], str]) -> list[Hit]:
    """At most ``n`` results of a JSON answer, each page once, in order."""
    hits: dict[str, Hit] = {}
    for item in map(as_dict, as_list(as_dict(payload).get("results"))):
        if _is_web_url(url := item.get("url")):
            hits.setdefault(
                _dedupe_key(url), Hit(title=_clean(item.get("title")) or url, url=url, snippet=snippet(item))
            )
    return list(hits.values())[:n]


async def _x_news_hits(p: SearchProviderInfo, query: str, n: int) -> list[Hit]:
    """X News stories of the last day as hits (the console's provider test)."""
    try:
        stories = await x.search_news(p, query, hours=24, n=n, counted=True)
    except ToolError as e:
        raise SearchBackendError(str(e)) from e
    return [Hit(title=s.name, url=s.url, snippet=_clip(s.summary, _LONG_SNIPPET_CHARS)) for s in stories]


async def _grok_hits(p: SearchProviderInfo, query: str) -> list[Hit]:
    """Grok's X search of the last day: the summary, then the cited posts (the console's provider test)."""
    try:
        answer = await grok.x_search(p, query, hours=24)
    except ToolError as e:
        raise SearchBackendError(str(e)) from e
    first = answer.citations[0] if answer.citations else ""
    summary = Hit(title="Grok 总结", url=first, snippet=_clip(answer.text, _LONG_SNIPPET_CHARS))
    return [summary, *(Hit(title=url, url=url) for url in answer.citations[1:])]


# --- SearXNG -----------------------------------------------------------------


def _searxng_request(p: SearchProviderInfo, query: str, time_range: TimeRange | None) -> httpx.Request:
    params = {"q": query, "format": "json", "language": str(p.params.get("language") or "zh-CN"), "pageno": "1"}
    if time_range:
        params["time_range"] = time_range
    return httpx.Request("GET", p.base_url + "/search", params=params)


def _searxng_snippet(item: dict[str, Any]) -> str:
    return _clip(_clean(item.get("content")), _SNIPPET_CHARS)


# --- Exa ---------------------------------------------------------------------


def _exa_request(p: SearchProviderInfo, query: str, n: int, time_range: TimeRange | None) -> httpx.Request:
    body: dict[str, object] = {
        "query": query,
        "type": str(p.params.get("type") or "auto"),
        "numResults": n,  # up to 10 cost the same
        "contents": {"highlights": True},
    }
    if time_range:
        start = datetime.now(UTC) - timedelta(days=_TIME_RANGE_DAYS[time_range])
        body["startPublishedDate"] = start.isoformat(timespec="seconds").replace("+00:00", "Z")
    headers = {"x-api-key": p.api_key or ""}
    return httpx.Request("POST", p.base_url + "/search", json=body, headers=headers)


def _exa_snippet(item: dict[str, Any]) -> str:
    highlights = " … ".join(_clean(h) for h in as_list(item.get("highlights")) if isinstance(h, str))
    return _dated(item.get("publishedDate"), highlights)


# --- DeepSeek ----------------------------------------------------------------


def _deepseek_request(p: SearchProviderInfo, query: str, n: int, time_range: TimeRange | None) -> httpx.Request:
    suffix = ""
    if time_range:
        start = datetime.now(UTC) - timedelta(days=_TIME_RANGE_DAYS[time_range])
        suffix = f" after:{start:%Y-%m-%d}"  # its query syntax; there is no date field
    body = {"query": query[: _DEEPSEEK_MAX_QUERY - len(suffix)] + suffix, "count": n}
    headers = {"Authorization": f"Bearer {p.api_key or ''}"}
    return httpx.Request("POST", p.base_url + "/v1/tools/search", json=body, headers=headers)


def _deepseek_snippet(item: dict[str, Any]) -> str:
    return _dated(item.get("date"), _clean(item.get("summary")) or _clean(item.get("snippet")))


# --- Gemini Search Grounding -------------------------------------------------


def _gemini_root(base_url: str) -> str:
    """Strip optional API version / OpenAI-compat suffixes so the native v1beta path doesn't double up."""
    root = base_url.rstrip("/")
    for suffix in ("/v1beta/openai", "/v1/openai", "/v1beta", "/v1"):
        if root.endswith(suffix):
            return root[: -len(suffix)]
    return root


def _gemini_request(p: SearchProviderInfo, query: str, time_range: TimeRange | None) -> httpx.Request:
    model = str(p.params.get("model") or _GEMINI_DEFAULT_MODEL).strip().removeprefix("models/")
    google_search: dict[str, object] = {}
    if time_range:
        now = datetime.now(UTC)
        start = now - timedelta(days=_TIME_RANGE_DAYS[time_range])
        google_search["timeRangeFilter"] = {
            "startTime": start.isoformat(timespec="seconds").replace("+00:00", "Z"),
            "endTime": now.isoformat(timespec="seconds").replace("+00:00", "Z"),
        }
    gen_config: dict[str, object] = {"temperature": 0.1, "maxOutputTokens": 1024}
    if isinstance(tc := p.params.get("thinkingConfig"), dict):
        gen_config["thinkingConfig"] = tc
    elif (budget := p.params.get("thinking_budget")) is not None and not isinstance(budget, bool):
        gen_config["thinkingConfig"] = {"thinkingBudget": int(budget)}
    body: dict[str, object] = {
        "systemInstruction": {"parts": [{"text": _GEMINI_SYSTEM}]},
        "contents": [{"role": "user", "parts": [{"text": query}]}],
        "tools": [{"googleSearch": google_search}],
        "generationConfig": gen_config,
    }
    url = f"{_gemini_root(p.base_url)}/v1beta/models/{model}:generateContent"
    return httpx.Request("POST", url, json=body, headers={"x-goog-api-key": p.api_key or ""})


def _segment_text(seg: dict[str, object], summary_bytes: bytes) -> str:
    if text := _clean(seg.get("text")):
        return text
    end = seg.get("endIndex")
    start = seg.get("startIndex", 0)
    if isinstance(end, int) and isinstance(start, int) and 0 <= start < end <= len(summary_bytes):
        return _clean(summary_bytes[start:end].decode("utf-8", errors="ignore"))
    return ""


def parse_gemini(payload: object, n: int) -> list[Hit]:
    """Extract grounded web citations and their supporting answer segments from a Gemini generateContent payload."""
    candidates = payload.get("candidates") if isinstance(payload, dict) else None
    if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
        return []
    cand = candidates[0]
    content = cand.get("content")
    parts = content.get("parts") if isinstance(content, dict) else None
    summary = "".join(
        part["text"]
        for part in (parts if isinstance(parts, list) else ())
        if isinstance(part, dict) and not part.get("thought") and isinstance(part.get("text"), str)
    )
    summary_bytes = summary.encode("utf-8")

    meta = cand.get("groundingMetadata")
    if not isinstance(meta, dict):
        return []
    chunks = meta.get("groundingChunks")
    if not isinstance(chunks, list):
        return []

    snippets_by_chunk: dict[int, list[str]] = {}
    supports = meta.get("groundingSupports")
    for sup in supports if isinstance(supports, list) else ():
        if not isinstance(sup, dict):
            continue
        seg = sup.get("segment")
        text = _segment_text(seg, summary_bytes) if isinstance(seg, dict) else ""
        if not text:
            continue
        indices = sup.get("groundingChunkIndices")
        for idx in indices if isinstance(indices, list) else ():
            if isinstance(idx, int):
                bucket = snippets_by_chunk.setdefault(idx, [])
                if text not in bucket:
                    bucket.append(text)

    hits: list[Hit] = []
    seen: set[str] = set()
    for idx, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            continue
        web = chunk.get("web")
        if not isinstance(web, dict):
            continue
        url = web.get("uri")
        if not _is_web_url(url) or (key := _dedupe_key(url)) in seen:
            continue
        seen.add(key)
        snippet = _clip(" … ".join(snippets_by_chunk.get(idx, ())), _LONG_SNIPPET_CHARS)
        hits.append(Hit(title=_clean(web.get("title")) or url, url=url, snippet=snippet))
        if len(hits) >= n:
            break

    if hits and not any(h.snippet for h in hits) and (clean_summary := _clean(summary)):
        first = hits[0]
        hits[0] = Hit(title=first.title, url=first.url, snippet=_clip(clean_summary, _LONG_SNIPPET_CHARS))
    return hits


def _is_grounding_redirect(url: str) -> bool:
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL:
        return False
    return parsed.host.lower() == _GEMINI_REDIRECT_HOST and parsed.path.startswith(_GEMINI_REDIRECT_PREFIX)


async def _resolve_redirect(url: str, client: httpx.AsyncClient) -> str:
    """Resolve Google's grounding redirect via a header-only GET (no body read, no destination contact)."""
    try:
        async with client.stream(
            "GET",
            url,
            follow_redirects=False,
            timeout=_GEMINI_REDIRECT_TIMEOUT,
            headers={"User-Agent": "Mozilla/5.0"},
        ) as resp:
            if 300 <= resp.status_code < 400:
                location = resp.headers.get("location")
                if _is_web_url(location):
                    return location
            LOGGER.warning("gemini grounding redirect returned HTTP {} without valid location", resp.status_code)
    except httpx.HTTPError as exc:
        LOGGER.warning("gemini grounding redirect failed: {!r}", exc)
    return url


async def _resolve_grounding_urls(hits: list[Hit], client: httpx.AsyncClient, n: int) -> list[Hit]:
    if not any(_is_grounding_redirect(h.url) for h in hits):
        return hits[:n]
    resolved_urls = await asyncio.gather(
        *(_resolve_redirect(h.url, client) if _is_grounding_redirect(h.url) else asyncio.sleep(0, h.url) for h in hits)
    )
    out: list[Hit] = []
    seen: set[str] = set()
    for hit, url in zip(hits, resolved_urls, strict=True):
        if (key := _dedupe_key(url)) in seen:
            continue
        seen.add(key)
        title = url if hit.title == hit.url else hit.title
        out.append(Hit(title=title, url=url, snippet=hit.snippet))
        if len(out) >= n:
            break
    return out


async def _gemini_hits(
    p: SearchProviderInfo,
    query: str,
    n: int,
    time_range: TimeRange | None,
) -> list[Hit]:
    request = _gemini_request(p, query, time_range)
    request.extensions["timeout"] = httpx.Timeout(_GEMINI_TIMEOUT).as_dict()
    provider_proxy = str(p.params.get("proxy") or "").strip() or None

    async def _send_and_parse(api_client: httpx.AsyncClient) -> list[Hit]:
        try:
            response = await api_client.send(request)
        except httpx.HTTPError as e:
            raise SearchBackendError(f"{type(e).__name__}: {e}") from e
        if response.status_code != 200:
            raise SearchBackendError(f"HTTP {response.status_code}: {response.text[:200]}")
        try:
            payload = response.json()
        except ValueError as e:
            raise SearchBackendError("response is not JSON") from e
        # Parse a few extra chunks before redirect resolution so deduplicated redirects don't leave fewer than n hits.
        return parse_gemini(payload, n + 4)

    api_client = shared_outbound_client(target_url=str(request.url), proxy=provider_proxy)
    hits = await _send_and_parse(api_client)
    if not any(_is_grounding_redirect(h.url) for h in hits):
        return hits[:n]
    redirect_client = shared_outbound_client(target_url=f"https://{_GEMINI_REDIRECT_HOST}/", proxy=provider_proxy)
    return await _resolve_grounding_urls(hits, redirect_client, n)


# --- helpers -----------------------------------------------------------------


def _is_web_url(url: object) -> TypeIs[str]:
    return isinstance(url, str) and url.startswith(("http://", "https://"))


def _dedupe_key(url: str) -> str:
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL:
        return url
    host = parsed.host.lower().removeprefix("www.")
    path = parsed.path.rstrip("/") or "/"
    query = parsed.query.decode("ascii", errors="replace")
    return f"{host}{path}?{query}" if query else f"{host}{path}"


def _dated(published: object, text: str) -> str:
    """A long snippet after the day its page was published, when that is known."""
    day = as_text(published)[:10]
    return _clip(f"[{day}] {text}".strip() if len(day) == 10 else text, _LONG_SNIPPET_CHARS)


def _clean(value: object) -> str:
    return " ".join(as_text(value).split())


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"
