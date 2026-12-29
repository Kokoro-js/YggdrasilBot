"""Helpers shared by the site adapters: main and secondary requests, JSON answers and JSON inside pages, transcripts,
raw source files and HTML fragments."""

import asyncio
import json
import re
from collections.abc import Awaitable, Iterable
from html import unescape
from typing import Any

import httpx

from yggdrasil.core.errors import ToolError
from yggdrasil.core.log import LOGGER
from yggdrasil.tools.docs import parse_document
from yggdrasil.tools.shapes import fmt_duration
from yggdrasil.tools.web.model import API_USER_AGENT, MAX_HTML_BYTES, MB, AdapterResult, Extracted, read_capped

API_HEADERS = {"User-Agent": API_USER_AGENT}
IPHONE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) "
        "Version/17.5 Mobile/15E148 Safari/604.1"
    )
}
MAX_IMAGES = 4
"""How many of a post's pictures come with its text."""
_MAX_JSON_BYTES = 16 * MB


async def main_response(request: Awaitable[httpx.Response], what: str) -> httpx.Response | None:
    """Await an adapter's main request: the response whatever its status, so the adapter can tell "does not exist"
    (a 404) from "unavailable"; ``None`` on a network error, which sends the URL to the generic path."""
    try:
        return await request
    except (httpx.HTTPError, ToolError) as exc:
        LOGGER.warning("{} failed: {!r}", what, exc)
        return None


async def optional_get(request: Awaitable[httpx.Response], what: str) -> httpx.Response | None:
    """Await a request for secondary content (comments, subtitles, READMEs): the response if it is a 200, else
    ``None``. Network errors are logged, never raised: they must not lose the page already read."""
    try:
        resp = await request
    except (httpx.HTTPError, ToolError) as exc:
        LOGGER.warning("{} failed: {!r}", what, exc)
        return None
    return resp if resp.status_code == 200 else None


async def optional_json(request: Awaitable[httpx.Response], what: str) -> Any:
    """:func:`optional_get`, decoded as JSON (``None`` if it is not JSON)."""
    resp = await optional_get(request, what)
    if resp is None:
        return None
    if (data := parse_json(resp.content)) is None:
        LOGGER.warning("{} answered non-JSON", what)
    return data


def json_body(resp: httpx.Response | None, *, any_status: bool = False, limit: int = _MAX_JSON_BYTES) -> Any:
    """The JSON of an answer with status 200 (``any_status``: with any); ``None`` when there is no such answer, or it
    is not JSON or larger than ``limit``."""
    if resp is None or (resp.status_code != 200 and not any_status):
        return None
    if len(resp.content) > limit:
        LOGGER.warning("answer of {} dropped: {} MB", resp.url.host, len(resp.content) // MB)
        return None
    return parse_json(resp.content)


async def capped_json(
    client: httpx.AsyncClient,
    url: httpx.URL,
    limit: int,
    what: str,
    *,
    params: httpx.QueryParams | None = None,
    headers: dict[str, str] | None = None,
) -> Any:
    """``url`` decoded as JSON, reading at most ``limit`` bytes; ``None`` unless that is a whole JSON answer with
    status 200. For adapters that run on any host, where the answer may be anything of any size."""
    try:
        async with client.stream("GET", url, params=params, headers=headers) as resp:
            if resp.status_code != 200:
                return None
            data, capped = await read_capped(resp.aiter_bytes(), limit)
    except (httpx.HTTPError, ToolError) as exc:
        LOGGER.warning("{} failed: {!r}", what, exc)
        return None
    return None if capped else parse_json(data)


def parse_json(text: str | bytes) -> Any:
    """``text`` decoded as JSON; ``None`` when it is not JSON, or nested too deep to decode."""
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        return None


def embedded_json(html: str, marker: re.Pattern[str]) -> Any:
    """The JSON value right after the first match of ``marker`` in a page; ``None`` when there is none."""
    match = marker.search(html)
    if match is None:
        return None
    try:
        return json.JSONDecoder().raw_decode(html, match.end())[0]
    except (ValueError, RecursionError):
        return None


def attached_pictures(count: int, attached: int) -> str:
    """Which of a post's ``count`` pictures come with the text."""
    if not attached:
        return "，没能取到图片地址，看不到图里的内容。"
    refs = "图 1" if attached == 1 else f"图 1 到图 {attached}"
    which = "附在后面" if attached == count else f"前 {attached} 张附在后面"
    return f"，{which}（{refs}），图里的内容要看图才知道。"


_TRANSCRIPT_PARAGRAPH_S = 60


def transcript(cues: Iterable[tuple[float, str]]) -> str:
    """Timed subtitle lines as paragraphs of about a minute, each led by its start time."""
    paragraphs: list[str] = []
    texts: list[str] = []
    start = 0.0
    for at, raw in cues:
        if not (line := " ".join(raw.split())):
            continue
        if texts and at - start >= _TRANSCRIPT_PARAGRAPH_S:
            paragraphs.append(f"[{fmt_duration(int(start))}] {' '.join(texts)}")
            texts = []
        if not texts:
            start = at
        texts.append(line)
    if texts:
        paragraphs.append(f"[{fmt_duration(int(start))}] {' '.join(texts)}")
    return "\n\n".join(paragraphs)


def no_transcript(why: str) -> str:
    return f"（{why}，只有标题和简介，无法得知视频里具体说了什么）"


async def raw_file(
    client: httpx.AsyncClient, raw: str, title: str, via: str, headers: dict[str, str] | None = None
) -> AdapterResult:
    """A source file from its raw URL, read like a document link; ``None`` (generic path) when it is not there."""
    resp = await client.get(raw, headers=headers)
    if resp.status_code != 200 or len(resp.content) > MAX_HTML_BYTES:
        return None
    doc = await asyncio.to_thread(parse_document, resp.content, raw.rsplit("/", 1)[-1])
    return Extracted(raw, title, doc.text, via, capped=doc.truncated)


# Conversion to Markdown is quadratic in the length of a list: 100 KB of list items take about 2 s.
_FRAGMENT_MAX_CHARS = 100_000
_BLOCK_END_RE = re.compile(r"</(?:p|div|li|tr|h[1-6]|pre|blockquote)>|<br\s*/?>", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^<>]*>")


def fragment_text(html: str) -> str:
    """Markdown text of an HTML fragment (comment bodies, post text, READMEs). A fragment that is huge, or that the
    converter chokes on, comes back as plain text."""
    from markdownify import markdownify

    text = None
    if len(html) <= _FRAGMENT_MAX_CHARS:
        try:
            text = markdownify(
                html, heading_style="ATX", strip=["img"], escape_underscores=False, escape_asterisks=False
            )
        except (ValueError, RecursionError):  # <ol start="½">, or nesting past the recursion limit
            LOGGER.warning("html fragment of {} chars did not convert to markdown", len(html))
    if text is None:
        text = unescape(_TAG_RE.sub("", _BLOCK_END_RE.sub("\n", html)))
    return re.sub(r"\n{3,}", "\n\n", text).strip()
