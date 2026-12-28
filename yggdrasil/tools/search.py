"""Web search: one function per backend kind, plus the provider pool behind the ``web_search`` tool.

Providers are admin-configured (dashboard), so their URLs are trusted and get no SSRF guard. The ``x`` kind holds
the X API token for ``search_x`` / ``read_x`` (``yggdrasil.tools.x``) and the ``grok`` kind the xAI key for
``search_x`` (``yggdrasil.tools.grok``); neither is part of the ``web_search`` pool.
"""

import asyncio
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal, TypeIs

import httpx

from yggdrasil.core.log import LOGGER
from yggdrasil.core.metrics import SEARCH_REQUESTS
from yggdrasil.core.telemetry import TRACER
from yggdrasil.kv import redis_client
from yggdrasil.runtime import SearchProviderInfo
from yggdrasil.tools.errors import ToolError
from yggdrasil.tools.net import shared_outbound_client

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


@dataclass(slots=True, frozen=True)
class SearchHit:
    title: str
    url: str
    snippet: str
    engine: str


class SearchBackendError(Exception):
    """One provider failed (network, HTTP status, bad payload); the pool moves on to the next."""


type Reserve = Callable[[SearchProviderInfo], Awaitable[bool]]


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
    client: httpx.AsyncClient | None = None,
    reserve: Reserve | None = None,
) -> tuple[list[SearchHit], SearchProviderInfo | None]:
    """Like :func:`web_search`, also returning the provider that produced the hits (or ``None`` if empty)."""
    query = query.strip()
    if not query:
        raise ToolError("搜索关键词不能为空")
    if time_range is not None and time_range not in TIME_RANGES:
        raise ToolError("time_range 只能是 day、week、month、year 之一")
    candidates = order_providers([p for p in providers if p.enabled and p.kind in WEB_KINDS], engine)
    if not candidates:
        raise ToolError("没有可用的搜索源")
    reserve = reserve or reserve_quota
    any_answered = False
    with TRACER.start_as_current_span("tool.web_search") as span:
        for p in candidates:
            attrs = {"provider": p.name, "kind": p.kind}
            if not await reserve(p):
                SEARCH_REQUESTS.add(1, {**attrs, "outcome": "quota"})
                continue
            try:
                hits = await search_with(p, query, n=n, time_range=time_range, client=client)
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
    client: httpx.AsyncClient | None = None,
    reserve: Reserve | None = None,
) -> list[SearchHit]:
    """Try enabled providers in priority order (preferring ``engine`` when specified); the first one that returns
    hits wins.

    A provider is skipped when its monthly limit is used up, and passed over when it fails or
    returns nothing. No hits anywhere is an empty list; every provider failing is a ToolError.
    """
    hits, _ = await web_search_with_provider(
        query, providers, n=n, time_range=time_range, engine=engine, client=client, reserve=reserve
    )
    return hits


async def search_with(
    p: SearchProviderInfo,
    query: str,
    *,
    n: int,
    time_range: TimeRange | None = None,
    client: httpx.AsyncClient | None = None,
) -> list[SearchHit]:
    """Query a single provider (no quota bookkeeping). An ``x`` provider answers with X News stories, a ``grok``
    provider with Grok's X search summary and the posts it cited."""
    if p.kind == "x":
        return await _x_news_hits(p, query, n, client)
    if p.kind == "grok":
        return await _grok_hits(p, query, client)
    if p.kind == "gemini":
        return await _gemini_hits(p, query, n, time_range, client)
    if p.kind == "searxng":
        request = _searxng_request(p, query, time_range)
        parse = parse_searxng
    elif p.kind == "exa":
        request = _exa_request(p, query, n, time_range)
        parse = parse_exa
    elif p.kind == "deepseek":
        request = _deepseek_request(p, query, n, time_range)
        parse = parse_deepseek
    else:
        raise SearchBackendError(f"unknown kind {p.kind!r}")
    request.extensions["timeout"] = httpx.Timeout(_TIMEOUT).as_dict()
    try:
        if client is None:
            provider_proxy = str(p.params.get("proxy") or "").strip() or None
            own = shared_outbound_client(target_url=str(request.url), proxy=provider_proxy)
            response = await own.send(request)
        else:
            response = await client.send(request)
    except httpx.HTTPError as e:
        raise SearchBackendError(f"{type(e).__name__}: {e}") from e
    if response.status_code != 200:
        raise SearchBackendError(f"HTTP {response.status_code}: {response.text[:200]}")
    try:
        payload = response.json()
    except ValueError as e:
        raise SearchBackendError("response is not JSON") from e
    return parse(payload, n)


async def _x_news_hits(p: SearchProviderInfo, query: str, n: int, client: httpx.AsyncClient | None) -> list[SearchHit]:
    """X News stories of the last day as hits (the console's provider test)."""
    from yggdrasil.tools import x

    try:
        stories = await x.search_news(p, query, hours=24, n=n, client=client)
    except ToolError as e:
        raise SearchBackendError(str(e)) from e
    return [
        SearchHit(
            s.name,
            f"https://x.com/i/status/{s.post_ids[0]}" if s.post_ids else "",
            _clip(s.summary, _LONG_SNIPPET_CHARS),
            "x",
        )
        for s in stories
    ]


async def _grok_hits(p: SearchProviderInfo, query: str, client: httpx.AsyncClient | None) -> list[SearchHit]:
    """Grok's X search of the last day: the summary, then the cited posts (the console's provider test)."""
    from yggdrasil.tools import grok

    try:
        answer = await grok.x_search(p, query, hours=24, client=client)
    except ToolError as e:
        raise SearchBackendError(str(e)) from e
    first = answer.citations[0] if answer.citations else ""
    summary = SearchHit("Grok 总结", first, _clip(answer.text, _LONG_SNIPPET_CHARS), "grok")
    return [summary, *(SearchHit(url, url, "", "grok") for url in answer.citations[1:])]


# --- quota -------------------------------------------------------------------


def _usage_key(provider_id: int, now: datetime | None = None) -> str:
    return f"ygg:search:usage:{provider_id}:{(now or datetime.now(UTC)):%Y-%m}"


async def reserve_quota(p: SearchProviderInfo) -> bool:
    """Count one request against this month's limit; False (and nothing counted) when it is used up.

    Free tiers reset on the first of the month, so the counter is per UTC calendar month.
    Failed requests still count: a slight overcount keeps us inside the free tier.
    """
    key = _usage_key(p.id)
    r = redis_client()
    if p.monthly_limit is not None and int(await r.get(key) or 0) >= p.monthly_limit:
        return False
    if await r.incr(key) == 1:
        await r.expire(key, int(timedelta(days=40).total_seconds()))
    return True


async def monthly_usage(provider_id: int) -> int:
    return int(await redis_client().get(_usage_key(provider_id)) or 0)


# --- SearXNG -----------------------------------------------------------------


def _searxng_request(p: SearchProviderInfo, query: str, time_range: TimeRange | None) -> httpx.Request:
    params = {"q": query, "format": "json", "language": str(p.params.get("language") or "zh-CN"), "pageno": "1"}
    if time_range:
        params["time_range"] = time_range
    return httpx.Request("GET", p.base_url + "/search", params=params)


def parse_searxng(payload: object, n: int) -> list[SearchHit]:
    """At most ``n`` unique hits (order preserved) from a SearXNG JSON payload."""
    results = payload.get("results") if isinstance(payload, dict) else None
    hits: list[SearchHit] = []
    seen: set[str] = set()
    for item in results if isinstance(results, list) else ():
        if not isinstance(item, dict):
            continue
        url = item.get("url")
        if not _is_web_url(url) or (key := _dedupe_key(url)) in seen:
            continue
        seen.add(key)
        engines = item.get("engines")
        engine = item.get("engine") or (engines[0] if isinstance(engines, list) and engines else "")
        hits.append(
            SearchHit(
                title=_clean(item.get("title")) or url,
                url=url,
                snippet=_clip(_clean(item.get("content")), _SNIPPET_CHARS),
                engine=str(engine),
            )
        )
        if len(hits) >= n:
            break
    return hits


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


def parse_exa(payload: object, n: int) -> list[SearchHit]:
    results = payload.get("results") if isinstance(payload, dict) else None
    hits: list[SearchHit] = []
    seen: set[str] = set()
    for item in results if isinstance(results, list) else ():
        if not isinstance(item, dict):
            continue
        url = item.get("url")
        if not _is_web_url(url) or (key := _dedupe_key(url)) in seen:
            continue
        seen.add(key)
        highlights = item.get("highlights")
        text = " … ".join(_clean(h) for h in highlights if isinstance(h, str)) if isinstance(highlights, list) else ""
        published = item.get("publishedDate")
        if isinstance(published, str) and len(published) >= 10:
            text = f"[{published[:10]}] {text}".strip()
        hits.append(
            SearchHit(
                title=_clean(item.get("title")) or url,
                url=url,
                snippet=_clip(text, _LONG_SNIPPET_CHARS),
                engine="exa",
            )
        )
        if len(hits) >= n:
            break
    return hits


# --- DeepSeek ----------------------------------------------------------------


def _deepseek_request(p: SearchProviderInfo, query: str, n: int, time_range: TimeRange | None) -> httpx.Request:
    suffix = ""
    if time_range:
        start = datetime.now(UTC) - timedelta(days=_TIME_RANGE_DAYS[time_range])
        suffix = f" after:{start:%Y-%m-%d}"  # its query syntax; there is no date field
    body = {"query": query[: _DEEPSEEK_MAX_QUERY - len(suffix)] + suffix, "count": n}
    headers = {"Authorization": f"Bearer {p.api_key or ''}"}
    return httpx.Request("POST", p.base_url + "/v1/tools/search", json=body, headers=headers)


def parse_deepseek(payload: object, n: int) -> list[SearchHit]:
    results = payload.get("results") if isinstance(payload, dict) else None
    hits: list[SearchHit] = []
    seen: set[str] = set()
    for item in results if isinstance(results, list) else ():
        if not isinstance(item, dict):
            continue
        url = item.get("url")
        if not _is_web_url(url) or (key := _dedupe_key(url)) in seen:
            continue
        seen.add(key)
        text = _clean(item.get("summary")) or _clean(item.get("snippet"))
        date = item.get("date")
        if isinstance(date, str) and len(date) >= 10:
            text = f"[{date[:10]}] {text}".strip()
        hits.append(
            SearchHit(
                title=_clean(item.get("title")) or url,
                url=url,
                snippet=_clip(text, _LONG_SNIPPET_CHARS),
                engine="deepseek",
            )
        )
        if len(hits) >= n:
            break
    return hits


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


def parse_gemini(payload: object, n: int) -> list[SearchHit]:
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

    hits: list[SearchHit] = []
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
        hits.append(SearchHit(title=_clean(web.get("title")) or url, url=url, snippet=snippet, engine="google"))
        if len(hits) >= n:
            break

    if hits and not any(h.snippet for h in hits) and (clean_summary := _clean(summary)):
        first = hits[0]
        hits[0] = SearchHit(first.title, first.url, _clip(clean_summary, _LONG_SNIPPET_CHARS), first.engine)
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


async def _resolve_grounding_urls(hits: list[SearchHit], client: httpx.AsyncClient, n: int) -> list[SearchHit]:
    if not any(_is_grounding_redirect(h.url) for h in hits):
        return hits[:n]
    resolved_urls = await asyncio.gather(
        *(_resolve_redirect(h.url, client) if _is_grounding_redirect(h.url) else asyncio.sleep(0, h.url) for h in hits)
    )
    out: list[SearchHit] = []
    seen: set[str] = set()
    for hit, url in zip(hits, resolved_urls, strict=True):
        if (key := _dedupe_key(url)) in seen:
            continue
        seen.add(key)
        title = url if hit.title == hit.url else hit.title
        out.append(SearchHit(title, url, hit.snippet, hit.engine))
        if len(out) >= n:
            break
    return out


async def _gemini_hits(
    p: SearchProviderInfo,
    query: str,
    n: int,
    time_range: TimeRange | None,
    client: httpx.AsyncClient | None,
) -> list[SearchHit]:
    request = _gemini_request(p, query, time_range)
    request.extensions["timeout"] = httpx.Timeout(_GEMINI_TIMEOUT).as_dict()
    provider_proxy = str(p.params.get("proxy") or "").strip() or None

    async def _send_and_parse(api_client: httpx.AsyncClient) -> list[SearchHit]:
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

    if client is not None:
        hits = await _send_and_parse(client)
        return await _resolve_grounding_urls(hits, client, n)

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


def _clean(value: object) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"
