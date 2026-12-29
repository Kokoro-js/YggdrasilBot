"""X (formerly Twitter): read one post, search X News stories and recent posts.

Reading tries FxTwitter (free, keyless, third party) first and the official X API v2 second; searching only uses
the official API. The API is pay per use (per post / story returned, deduplicated per UTC day) with an app bearer
token stored as the ``x`` search provider; every API request counts against that row's monthly limit.
"""

import re
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from yggdrasil.core.errors import ToolError
from yggdrasil.core.log import LOGGER
from yggdrasil.core.runtime import SearchProviderInfo
from yggdrasil.tools.net import outbound_client
from yggdrasil.tools.post import Block, Count, Icon, Media, Post, media_label
from yggdrasil.tools.quota import reserve_quota
from yggdrasil.tools.shapes import as_count, as_dict, as_list, as_text, cn_count, cn_minute, epoch

FX_API = "https://api.fxtwitter.com"
# FxTwitter sits behind Cloudflare, which challenges httpx's default UA but serves a bot that names itself.
USER_AGENT = "yggdrasil-bot/0.1 (+https://github.com/FYWinds/YggdrasilBot)"
HOSTS = frozenset(
    {
        "x.com",
        "www.x.com",
        "mobile.x.com",
        "twitter.com",
        "www.twitter.com",
        "mobile.twitter.com",
        "fxtwitter.com",
        "www.fxtwitter.com",
        "fixupx.com",
        "www.fixupx.com",
        "vxtwitter.com",
        "www.vxtwitter.com",
        "fixvx.com",
    }
)
NEWS_MAX_HOURS = 720
POSTS_MAX_HOURS = 168  # recent search covers the last 7 days
_STATUS_RE = re.compile(r"^/(?:i/web|[A-Za-z0-9_]{1,15})/status(?:es)?/(\d{1,20})(?:/|$)")
_ID_RE = re.compile(r"^\d{1,20}$")
_TIMEOUT = 15.0
_CACHE_TTL = 600.0
_CACHE_SIZE = 64
_NEWS_POST_LINKS = 3
# Wire names follow the data dictionary (tweet.*); the OpenAPI spec's post.* names are accepted too (probed 2026-10).
_POST_PARAMS = {
    "tweet.fields": "created_at,public_metrics,note_tweet,article,entities,referenced_tweets,attachments,lang,"
    "in_reply_to_user_id",
    "expansions": "author_id,attachments.media_keys,attachments.poll_ids,referenced_tweets.id,"
    "referenced_tweets.id.author_id,in_reply_to_user_id",
    "media.fields": "type,url,preview_image_url,alt_text,duration_ms",
    "user.fields": "username,name",
    "poll.fields": "options,voting_status,end_datetime",
}
_SEARCH_PARAMS = {
    "tweet.fields": "created_at,public_metrics,note_tweet,entities,lang",
    "expansions": "author_id",
    "user.fields": "username,name",
}
_NEWS_FIELDS = "name,summary,updated_at,contexts,cluster_posts_results"
# In the order X shows them under a post, which a card keeps.
_COUNTS: tuple[tuple[Icon, str], ...] = (
    ("replies", "回复"),
    ("reposts", "转发"),
    ("quotes", "引用"),
    ("likes", "赞"),
    ("views", "浏览"),
)
_COUNTS_IN_TEXT = ("赞", "转发", "引用", "回复", "浏览")


@dataclass(slots=True)
class NewsStory:
    name: str
    summary: str
    updated: str = ""  # in China time
    topics: list[str] = field(default_factory=list)
    post_ids: list[str] = field(default_factory=list)

    @property
    def url(self) -> str:
        """Its first post."""
        return f"https://x.com/i/status/{self.post_ids[0]}" if self.post_ids else ""


class PostGone(ToolError):
    """The post is deleted, protected or otherwise unavailable (a definite answer, not a failure)."""


_cache: OrderedDict[str, tuple[float, Any]] = OrderedDict()


def post_id(ref: str) -> str | None:
    """The post id in an X status URL (any of :data:`HOSTS`) or a bare numeric id; ``None`` otherwise."""
    ref = ref.strip()
    if _ID_RE.match(ref):
        return ref
    try:
        url = httpx.URL(ref if "://" in ref else f"https://{ref}")
    except httpx.InvalidURL:
        return None
    if url.host.lower() not in HOSTS:
        return None
    match = _STATUS_RE.match(url.path)
    return match.group(1) if match else None


# --------------------------------------------------------------------------- reading


async def read_post(pid: str, api: SearchProviderInfo | None) -> Post:
    """FxTwitter first, then the official API when ``api`` is configured. Raises :class:`ToolError`."""
    key = f"post:{pid}"
    if (cached := _cache_get(key)) is not None:
        return cached
    post = await _fetch_fx(pid)
    if post is None:
        if api is None:
            raise ToolError("FxTwitter 暂时读不到这条帖子，也没有配置 X API")
        if not await reserve_quota(api):
            raise ToolError("FxTwitter 暂时读不到这条帖子，X API 本月额度已用完")
        post = parse_api_post(await api_get(api, f"/2/tweets/{pid}", _POST_PARAMS))
    return _cache_put(key, post)


async def _fetch_fx(pid: str) -> Post | None:
    """The post from FxTwitter, ``None`` on failure. Raises :class:`PostGone`: the API would only confirm that."""
    try:
        async with outbound_client(target_url=FX_API) as client:
            resp = await client.get(f"{FX_API}/2/thread/{pid}", headers={"User-Agent": USER_AGENT}, timeout=_TIMEOUT)
        payload = resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        LOGGER.warning("fxtwitter failed for {}: {!r}", pid, exc)
        return None
    return parse_fx_thread(payload)


def parse_fx_thread(payload: object) -> Post | None:
    """A ``/2/thread/{id}`` payload as a post with its conversation; ``None`` when it is not a usable answer.

    Raises :class:`PostGone` when FxTwitter says the post is unavailable (404 or a tombstone).
    """
    answer = as_dict(payload)
    if answer.get("code") == 404:
        raise PostGone("帖子不存在或已删除")
    status = as_dict(answer.get("status"))
    if status.get("type") == "tombstone":
        raise PostGone(_gone_reason(status.get("reason")))
    post = _fx_post(status)
    if post is None:
        return None
    post.via = "fxtwitter"
    quote = as_dict(status.get("quote"))
    if quote.get("type") == "tombstone":
        post.quote_gone = _gone_reason(quote.get("reason"))
    else:
        post.quote = _fx_post(quote)
    # Ids grow with time, and a conversation holds the posts this one answers and the author's own that follow it.
    at = int(status["id"])
    for s in as_list(answer.get("thread")):
        other = _fx_post(as_dict(s))
        if other is not None and (n := int(s["id"])) != at:
            (post.above if n < at else post.below).append(other)
    return post


def _fx_post(s: dict[str, Any]) -> Post | None:
    """One status without the post it quotes; ``None`` when it has no content."""
    pid, text = s.get("id"), s.get("text")
    if not isinstance(pid, str) or not isinstance(text, str) or s.get("type") == "tombstone":
        return None
    author, article = as_dict(s.get("author")), as_dict(s.get("article"))
    paragraphs = [
        as_text(as_dict(b).get("text")).strip() for b in as_list(as_dict(article.get("content")).get("blocks"))
    ]
    choices = [as_dict(c) for c in as_list(as_dict(s.get("poll")).get("choices"))]
    handle = as_text(author.get("screen_name"))
    return Post(
        site="x",
        url=_url(handle, pid),
        author=as_text(author.get("name")),
        handle=handle,
        avatar=as_text(author.get("avatar_url")),
        when=cn_minute(moment) if (moment := epoch(s.get("created_timestamp"))) else "",
        blocks=[
            Block("text", text),
            Block("title", as_text(article.get("title"))),
            Block("article", "\n\n".join(filter(None, paragraphs)) or as_text(article.get("preview_text"))),
            *(Block("option", as_text(c.get("label")), as_count(c.get("count")) or 0) for c in choices),
            Block("note", as_text(as_dict(s.get("community_note")).get("text"))),
        ],
        media=_fx_media(as_dict(s.get("media"))),
        counts=_counts(s.get("replies"), s.get("reposts"), s.get("quotes"), s.get("likes"), s.get("views")),
        reply_to=as_text(as_dict(s.get("replying_to")).get("screen_name")),
    )


def _fx_media(media: dict[str, Any]) -> list[Media]:
    out = []
    for m in map(as_dict, as_list(media.get("all")) or as_list(media.get("photos")) + as_list(media.get("videos"))):
        kind = m.get("type")
        if kind == "photo" and isinstance(url := m.get("url"), str):
            out.append(Media("photo", _large(url), as_text(m.get("altText"))))
        elif kind in ("video", "gif") and isinstance(thumb := m.get("thumbnail_url"), str):
            video = as_text(m.get("url")) if kind == "gif" else ""
            out.append(Media(kind, thumb, duration_s=m.get("duration"), video=video))
    return out


def parse_api_post(payload: dict[str, Any]) -> Post:
    """A ``GET /2/tweets/{id}`` payload (with :data:`_POST_PARAMS`). Raises :class:`PostGone`."""
    data = payload.get("data")
    if not isinstance(data, dict):
        raise PostGone(_api_error(payload) or "帖子不存在、已删除或不公开")
    includes = as_dict(payload.get("includes"))
    users = _by(includes.get("users"), "id")
    media = _by(includes.get("media"), "media_key")
    polls = _by(includes.get("polls"), "id")
    tweets = _by(includes.get("tweets"), "id")
    post = _api_post(data, users, media, polls)
    post.via = "x-api"
    post.reply_to = as_text(users.get(str(data.get("in_reply_to_user_id")), {}).get("username"))
    for ref in map(as_dict, as_list(data.get("referenced_tweets"))):
        if ref.get("type") == "quoted":
            quoted = tweets.get(str(ref.get("id")))
            if quoted is None:
                post.quote_gone = "不可用"
            else:
                post.quote = _api_post(quoted, users, media, polls)
    return post


def _api_post(
    t: dict[str, Any],
    users: Mapping[str, dict[str, Any]],
    media: Mapping[str, dict[str, Any]],
    polls: Mapping[str, dict[str, Any]],
) -> Post:
    author = users.get(str(t.get("author_id")), {})
    handle = as_text(author.get("username"))
    source = as_dict(t.get("note_tweet")) or t  # the whole text of a long post
    metrics, attachments = as_dict(t.get("public_metrics")), as_dict(t.get("attachments"))
    options = [
        as_dict(o)
        for pid in as_list(attachments.get("poll_ids"))
        for o in as_list(polls.get(str(pid), {}).get("options"))
    ]
    return Post(
        site="x",
        url=_url(handle, str(t.get("id") or "")),
        author=as_text(author.get("name")),
        handle=handle,
        when=_iso_minute(t.get("created_at")),
        blocks=[
            Block("text", _expand_links(as_text(source.get("text")), as_dict(source.get("entities")))),
            Block("title", as_text(as_dict(t.get("article")).get("title"))),
            *(Block("option", as_text(o.get("label")), as_count(o.get("votes")) or 0) for o in options),
        ],
        media=_api_media([media.get(str(key), {}) for key in as_list(attachments.get("media_keys"))]),
        counts=_counts(
            metrics.get("reply_count"),
            metrics.get("retweet_count", metrics.get("repost_count")),
            metrics.get("quote_count"),
            metrics.get("like_count"),
            metrics.get("impression_count"),
        ),
    )


def _api_media(items: list[dict[str, Any]]) -> list[Media]:
    out = []
    for m in items:
        kind = m.get("type")
        if kind == "photo" and isinstance(url := m.get("url"), str):
            out.append(Media("photo", _large(url), as_text(m.get("alt_text"))))
        elif kind in ("video", "animated_gif") and isinstance(preview := m.get("preview_image_url"), str):
            ms = m.get("duration_ms")
            out.append(Media("video" if kind == "video" else "gif", preview, duration_s=ms / 1000 if ms else None))
    return out


def _expand_links(text: str, entities: dict[str, Any]) -> str:
    """Replace t.co links with their targets; links to the post's own media are dropped."""
    for u in map(as_dict, as_list(entities.get("urls"))):
        if isinstance(short := u.get("url"), str):
            text = text.replace(short, "" if u.get("media_key") else as_text(u.get("expanded_url")) or short)
    return text.strip()


# --------------------------------------------------------------------------- searching (official API only)


async def search_news(
    api: SearchProviderInfo, query: str, *, hours: int, n: int, counted: bool = False
) -> list[NewsStory]:
    """X News stories (Grok-written summaries of what posts are saying) matching ``query``.

    A cached answer does not count against the monthly limit. ``counted``: the caller has counted this one already.
    """
    hours = max(1, min(hours, NEWS_MAX_HOURS))
    params = {"query": query, "max_results": str(max(1, min(n, 100))), "max_age_hours": str(hours)}
    key = f"news:{query}:{hours}:{params['max_results']}"
    if (cached := _cache_get(key)) is not None:
        return cached
    if not counted:
        await _count_request(api)
    return _cache_put(key, _news(await api_get(api, "/2/news/search", {**params, "news.fields": _NEWS_FIELDS})))


def _news(payload: dict[str, Any]) -> list[NewsStory]:
    return [
        NewsStory(
            name=str(d["name"]),
            summary=as_text(d.get("summary")),
            updated=_iso_minute(d.get("updated_at")),
            topics=[str(t) for t in as_list(as_dict(d.get("contexts")).get("topics"))],
            post_ids=[
                str(p["post_id"]) for p in map(as_dict, as_list(d.get("cluster_posts_results"))) if p.get("post_id")
            ],
        )
        for d in map(as_dict, as_list(payload.get("data")))
        if d.get("name")
    ]


async def search_posts(api: SearchProviderInfo, query: str, *, hours: int) -> list[Post]:
    """Up to 10 original posts (no reposts) from the last ``hours`` matching ``query``, by relevance. A cached answer
    does not count against the monthly limit."""
    if "is:retweet" not in query:
        query = f"{query} -is:retweet"
    params = {"query": query, "max_results": "10", "sort_order": "relevancy", **_SEARCH_PARAMS}
    if hours < POSTS_MAX_HOURS:
        params["start_time"] = (datetime.now(UTC) - timedelta(hours=max(1, hours))).strftime("%Y-%m-%dT%H:%M:%SZ")
    key = f"posts:{query}:{min(hours, POSTS_MAX_HOURS)}"
    if (cached := _cache_get(key)) is not None:
        return cached
    await _count_request(api)
    payload = await api_get(api, "/2/tweets/search/recent", params)
    users = _by(as_dict(payload.get("includes")).get("users"), "id")
    found = map(as_dict, as_list(payload.get("data")))
    return _cache_put(key, [_api_post(t, users, {}, {}) for t in found if t.get("id")])


async def _count_request(api: SearchProviderInfo) -> None:
    if not await reserve_quota(api):
        raise ToolError("X API 本月额度已用完")


async def api_get(api: SearchProviderInfo, path: str, params: dict[str, str]) -> dict[str, Any]:
    """One authenticated GET against the X API; HTTP and API errors become :class:`ToolError`."""
    headers = {"Authorization": f"Bearer {api.api_key}", "User-Agent": USER_AGENT}
    try:
        async with outbound_client(target_url=api.base_url) as client:
            resp = await client.get(api.base_url.rstrip("/") + path, params=params, headers=headers, timeout=_TIMEOUT)
    except httpx.TimeoutException as exc:
        raise ToolError("X API 超时") from exc
    except httpx.HTTPError as exc:
        raise ToolError("X API 无法访问") from exc
    try:
        payload = resp.json()
    except ValueError:
        payload = None
    detail = _api_error(payload) if isinstance(payload, dict) else ""
    if resp.status_code == 429:
        raise ToolError("X API 请求太频繁，稍后再试")
    if resp.status_code in (401, 403):
        raise ToolError(f"X API 拒绝了请求（HTTP {resp.status_code}{'：' + detail if detail else ''}）")
    if resp.status_code == 402:
        raise ToolError("X API 余额不足，需要在 X 开发者后台充值")
    if resp.status_code != 200 or not isinstance(payload, dict):
        raise ToolError(f"X API 出错（HTTP {resp.status_code}{'：' + detail if detail else ''}）")
    return payload


# --------------------------------------------------------------------------- formatting


def images(post: Post) -> list[Media]:
    """Media of the post and its quoted post, then of the rest of the conversation: the numbering of
    :func:`format_post`."""
    quoted = post.quote.media if post.quote else []
    return [*post.media, *quoted, *(m for p in (*post.above, *post.below) for m in p.media)]


def format_post(post: Post) -> str:
    """The post as labelled text; images are numbered in :func:`images` order (图 1, 图 2, ...).

    The other posts of the conversation (usually the author's own thread) are shown in full, with their media: a
    thread is often the whole point of the link, and they can't be read one by one.
    """
    lines = _post_lines(post, image_no=1)
    others = [*post.above, *post.below]
    if others:
        lines += ["", f"同一对话里的其他帖子（共 {len(others)} 条，按时间）："]
    image_no = 1 + len(post.media) + (len(post.quote.media) if post.quote else 0)
    for k, p in enumerate(others, 1):
        lines += ["", f"【第 {k} 条】{p.who}{_short_when(p)}", *_body_lines(p, image_no=image_no)]
        image_no += len(p.media)
    return "\n".join(lines)


def _post_lines(post: Post, *, image_no: int) -> list[str]:
    lines = [f"作者：{post.who}"]
    if post.when:
        lines.append(f"发布时间：{post.when}（北京时间）")
    if shown := _stats(post):
        lines.append(f"数据：{shown}")
    if post.reply_to:
        lines.append(f"回复给：@{post.reply_to}")
    return [*lines, "", *_body_lines(post, image_no=image_no)]


def _body_lines(post: Post, *, image_no: int) -> list[str]:
    """Text, article, poll, media, note and quoted post: everything below the header."""
    said = {b.kind: b.text for b in post.blocks}
    lines = [said["text"] or "（没有文字）"]
    title, article = said["title"], said.get("article", "")
    if title or article:
        lines += ["", f"文章《{title}》：" if title else "文章：", article]
    if options := [b for b in post.blocks if b.kind == "option"]:
        lines += ["", f"投票（共 {cn_count(sum(b.votes for b in options))} 票）："]
        lines += [f"- {b.text}：{cn_count(b.votes)}" for b in options]
    if post.media:
        lines += ["", "附件："]
        lines += [f"- 图 {i}：{media_label(m)}" for i, m in enumerate(post.media, image_no)]
    if note := said.get("note"):
        lines += ["", f"社区笔记：{note}"]
    if post.quote:
        quoted = "\n".join(_post_lines(post.quote, image_no=image_no + len(post.media))).split("\n")
        lines += ["", "引用的帖子：", *(f"> {line}" if line else ">" for line in quoted)]
    elif post.quote_gone:
        lines += ["", f"引用的帖子：{post.quote_gone}"]
    return lines


def format_news(stories: Sequence[NewsStory]) -> str:
    blocks = []
    for i, s in enumerate(stories, 1):
        block = [f"{i}. {s.name}" + (f"（更新于北京时间 {s.updated[5:]}）" if s.updated else ""), s.summary]
        if s.topics:
            block.append("话题：" + "、".join(s.topics))
        if s.post_ids:
            links = " ".join(f"https://x.com/i/status/{pid}" for pid in s.post_ids[:_NEWS_POST_LINKS])
            block.append(f"相关帖子（共 {len(s.post_ids)} 条）：{links}")
        blocks.append("\n".join(block))
    note = (
        "（以下是 X 用 Grok 根据帖子写的新闻摘要，可能有误；要核实细节就用 read_x 读相关帖子。"
        "摘要正文里提到的时间没有注明时区，多半是事发地或 UTC 时间，不是北京时间）"
    )
    return note + "\n\n" + "\n\n".join(blocks)


def format_posts(posts: Sequence[Post]) -> str:
    blocks = []
    for i, p in enumerate(posts, 1):
        head = f"{i}. {p.who}{_short_when(p)}"
        if shown := _stats(p):
            head += f" · {shown}"
        blocks.append(f"{head}\n{p.blocks[0].text}\n{p.url}")
    return "\n\n".join(blocks)


def _short_when(post: Post) -> str:
    """When it was posted, without the year."""
    return f" {post.when[5:]}（北京时间）" if post.when else ""


def _stats(post: Post) -> str:
    shown = {c.label: c.shown for c in post.counts}
    return " · ".join(f"{label} {shown[label]}" for label in _COUNTS_IN_TEXT if label in shown)


# --------------------------------------------------------------------------- helpers


def _url(handle: str, pid: str) -> str:
    return f"https://x.com/{handle or 'i'}/status/{pid}"


def _counts(*values: object) -> list[Count]:
    """``values`` in the order of :data:`_COUNTS`, without those X does not tell."""
    named = zip(_COUNTS, values, strict=True)
    return [Count(icon, label, cn_count(n)) for (icon, label), v in named if (n := as_count(v)) is not None]


def _large(url: str) -> str:
    """pbs.twimg.com photos at ``name=large`` (at most 2048 px) instead of the original size."""
    u = httpx.URL(url)
    if u.host != "pbs.twimg.com":
        return url
    return str(u.copy_set_param("name", "large"))


def _gone_reason(reason: object) -> str:
    reasons = {
        "deleted": "帖子已删除",
        "suspended": "作者账号已被封禁",
        "private": "作者设为仅关注者可见",
        "blocked": "作者屏蔽了访问",
    }
    return reasons.get(str(reason), "帖子不可用")


def _api_error(payload: dict[str, Any]) -> str:
    """The first error's text from an X API problem response or ``errors`` array."""
    for err in (payload, *map(as_dict, as_list(payload.get("errors")))):
        if text := err.get("detail") or err.get("title") or err.get("message"):
            return str(text)[:200]
    return ""


def _by(items: object, key: str) -> dict[str, dict[str, Any]]:
    return {str(i[key]): i for i in map(as_dict, as_list(items)) if key in i}


def _iso_minute(stamp: object) -> str:
    """An API timestamp in China time, "" when there is none."""
    try:
        return cn_minute(datetime.fromisoformat(as_text(stamp)))
    except ValueError:
        return ""


def _cache_get(key: str) -> Any:
    entry = _cache.get(key)
    if entry is None:
        return None
    stored_at, value = entry
    if time.monotonic() - stored_at > _CACHE_TTL:
        del _cache[key]
        return None
    _cache.move_to_end(key)
    return value


def _cache_put[T](key: str, value: T) -> T:
    _cache[key] = (time.monotonic(), value)
    _cache.move_to_end(key)
    while len(_cache) > _CACHE_SIZE:
        _cache.popitem(last=False)
    return value
