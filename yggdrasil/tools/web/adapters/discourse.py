"""Discourse forums: a topic and its posts from the JSON that every Discourse forum serves."""

import asyncio
import re
from typing import Any

import httpx

from yggdrasil.tools.shapes import as_count, as_dict, as_list, as_text, cn_count, cn_datetime
from yggdrasil.tools.web.adapters.common import capped_json, fragment_text
from yggdrasil.tools.web.model import MB, AdapterResult, Extracted

# /t/<slug>/<id>, /t/<slug>/<id>/<post number>, /t/<id> and /t/<id>/<post number>: Discourse never makes an
# all-digit slug, so /t/1/2 is post 2 of topic 1.
TOPIC_PATH_RE = re.compile(r"^/t/(?:\d*[^/\d][^/]*/)?(\d{1,18})(?:/(\d{1,18}))?(?:\.json)?/?$")
_DC_SLUG_RE = re.compile(r"[\w%-]+")
# A Markdown link to a page of the forum itself (/u/name, /t/slug/1, /c/category), not a protocol-relative one.
_DC_ROOT_LINK_RE = re.compile(r"\]\(/(?!/)")
_DC_MAX_POSTS = 100
# A topic's JSON is about 100 KB, 80 more posts about 400 KB. This adapter runs on any host, so it reads no more.
_DC_MAX_BYTES = 4 * MB
# The forum as written: forums with content localization otherwise translate posts and titles (the cookie) and tag
# names (the language) into the Accept-Language.
_DC_HEADERS = {"Accept": "application/json", "Accept-Language": "*", "Cookie": "automatically_translate=false"}
_DC_SMALL_ACTION = 4  # post type of "closed the topic", "pinned" and similar notes
_DC_LIKE_ACTION = 2  # post action type of a like (reactions count as likes too)


async def topic(client: httpx.AsyncClient, url: httpx.URL) -> AdapterResult:
    """A topic with up to :data:`_DC_MAX_POSTS` posts, from the start or around the linked post: the page is a
    script app that shows plain clients the first post only. Other sites with such paths answer the JSON request
    with an error or something else and take the generic path."""
    match = TOPIC_PATH_RE.match(url.path)
    if match is None:
        return None
    topic_id = int(match.group(1))
    target = int(match.group(2)) if match.group(2) else None
    # /t/<id>/<n>.json is the topic with the chunk of posts around post n instead of the first 20.
    first = f"/t/{topic_id}/{target}.json" if target and target > 1 else f"/t/{topic_id}.json"
    data = await _dc_json(client, url.copy_with(path=first, query=None))
    if not isinstance(data, dict) or data.get("id") != topic_id:
        return None
    title, posts = data.get("title"), _dc_posts(data)
    if not isinstance(title, str) or not title.strip() or not posts:
        return None
    stream = [i for i in as_list(data["post_stream"].get("stream")) if as_count(i) is not None]
    window, skipped = _dc_window(stream, posts, target)
    loaded = {p["id"]: p for p in posts}
    if missing := [i for i in window if i not in loaded]:
        more = await _dc_json(
            client,
            url.copy_with(path=f"/t/{topic_id}/posts.json", query=None),
            params=httpx.QueryParams([("post_ids[]", i) for i in missing]),
        )
        wanted = set(missing)
        loaded |= {p["id"]: p for p in _dc_posts(more) if p["id"] in wanted}
    shown = [loaded[i] for i in window if i in loaded]
    hidden = len(stream) - stream.index(window[-1]) - 1 if window and window[-1] in stream else 0
    text = await asyncio.to_thread(
        format_discourse,
        data,
        shown,
        str(url.copy_with(path="/", query=None)).rstrip("/"),
        target=target,
        skipped=skipped,
        hidden=hidden,
        failed=len(window) - len(shown),
    )
    slug = data.get("slug")
    path = f"/t/{slug}/{topic_id}" if isinstance(slug, str) and _DC_SLUG_RE.fullmatch(slug) else f"/t/{topic_id}"
    return Extracted(str(url.copy_with(path=path, query=None)), title.strip(), text, "discourse")


def _dc_window(stream: list[int], posts: list[dict], target: int | None) -> tuple[list[int], int]:
    """The ids of the posts to show, in order, and how many after the first are skipped: the first
    :data:`_DC_MAX_POSTS`, or, when the linked post lies beyond them, the first post and the posts from the loaded
    chunk around the linked one on."""
    if not stream:
        return [p["id"] for p in posts][:_DC_MAX_POSTS], 0
    index = {post_id: i for i, post_id in enumerate(stream)}
    chunk = sorted(index[p["id"]] for p in posts if p["id"] in index)
    if target is None or not chunk:
        return stream[:_DC_MAX_POSTS], 0
    linked = min((index[p["id"]] for p in posts if p["id"] in index and p["post_number"] >= target), default=chunk[0])
    if linked < _DC_MAX_POSTS:
        return stream[:_DC_MAX_POSTS], 0
    start = max(chunk[0], 1)
    return [stream[0], *stream[start : start + _DC_MAX_POSTS - 1]], start - 1


async def _dc_json(client: httpx.AsyncClient, url: httpx.URL, params: httpx.QueryParams | None = None) -> Any:
    return await capped_json(client, url, _DC_MAX_BYTES, "discourse", params=params, headers=_DC_HEADERS)


def _dc_posts(data: object) -> list[dict]:
    """The well-formed posts of a topic or posts answer."""
    return [
        post
        for post in as_list(as_dict(as_dict(data).get("post_stream")).get("posts"))
        if isinstance(post, dict)
        and as_count(post.get("id")) is not None
        and as_count(post.get("post_number")) is not None
    ]


def format_discourse(
    topic: dict,
    posts: list[dict],
    origin: str,
    *,
    target: int | None = None,
    skipped: int = 0,
    hidden: int = 0,
    failed: int = 0,
) -> str:
    """Title, facts, tags and state, what is shown of the topic, then the posts in order (``skipped`` posts left out
    after the first, ``hidden`` ones after the last, ``failed`` ones that did not load); ``origin``
    (``https://host``) completes the forum's links to its own pages."""
    facts = [f"{count} 帖"] if (count := as_count(topic.get("posts_count"))) is not None else []
    for label, key in (("浏览", "views"), ("赞", "like_count"), ("参与者", "participant_count")):
        if (value := as_count(topic.get(key))) is not None:
            facts.append(f"{label} {cn_count(value)}" + (" 人" if key == "participant_count" else ""))
    facts.append(f"创建于 {cn_datetime(topic.get('created_at'))}")
    if last := topic.get("last_posted_at"):
        facts.append(f"最后回复 {cn_datetime(last)}")
    lines = [str(topic.get("title") or "").strip(), " · ".join(facts)]
    if tags := [name for t in as_list(topic.get("tags")) if (name := _dc_tag(t))]:
        lines.append("标签：" + "、".join(tags))
    if topic.get("closed") is True:
        lines.append("（主题已关闭，不能再回复）")
    if topic.get("archived") is True:
        lines.append("（主题已归档）")
    lines += _dc_accepted(topic, posts)
    if target is not None and skipped and len(posts) > 1:
        resume = posts[1]["post_number"]
        lines.append(f"（链接指向 #{target} 楼：这里显示第一帖和 #{resume} 楼起的帖子，跳过了中间 {skipped} 帖）")
    elif target is not None:
        lines.append(f"（链接指向 #{target} 楼）")
    if hidden:
        lines.append(f"（这里只显示 {len(posts)} 帖，后面还有 {hidden} 帖没有显示）")
    if failed:
        lines.append(f"（有 {failed} 帖没能加载）")
    for i, post in enumerate(posts):
        if skipped and i == 1:
            lines += ["", f"……（跳过了 {skipped} 帖）……"]
        if post.get("post_type") != _DC_SMALL_ACTION and (body := _dc_body(str(post.get("cooked") or ""), origin)):
            lines += ["", _dc_head(post, target), body]
    return "\n".join(lines)


def _dc_body(cooked: str, origin: str) -> str:
    """A post's Markdown, with links to the forum's own pages (mentions, topics, categories, uploads) made absolute."""
    return _DC_ROOT_LINK_RE.sub(lambda _: f"]({origin}/", fragment_text(cooked))


def _dc_head(post: dict, target: int | None) -> str:
    username = str(post.get("username") or "匿名用户")
    name = raw.strip() if isinstance(raw := post.get("name"), str) else ""
    who = f"{username}（{name}）" if name and name.casefold() != username.casefold() else username
    head = [f"#{post['post_number']} {who}", cn_datetime(post.get("created_at"))]
    if (reply := as_count(post.get("reply_to_post_number"))) is not None:
        head.append(f"回复 #{reply}")
    if likes := _dc_likes(post):
        head.append(f"{likes} 赞")
    if post.get("accepted_answer") is True:
        head.append("被采纳的解答")
    if post["post_number"] == target:
        head.append("链接指向这一楼")
    return " · ".join(head)


def _dc_accepted(topic: dict, posts: list[dict]) -> list[str]:
    """A line naming the accepted answer of the solved plugin, with its excerpt when it is not among ``posts``."""
    accepted = as_dict(topic.get("accepted_answer"))
    number = as_count(accepted.get("post_number"))
    if number is None:
        number = next((p["post_number"] for p in posts if p.get("accepted_answer") is True), None)
    if number is None:
        return ["（已解决，但被采纳的解答不在下面显示的帖子里）"] if topic.get("has_accepted_answer") is True else []
    if any(p["post_number"] == number for p in posts):
        return [f"已解决：#{number} 楼是被采纳的解答"]
    line = f"已解决：#{number} 楼是被采纳的解答（不在下面显示的帖子里）"
    excerpt = fragment_text(str(accepted.get("excerpt") or ""))
    return [line, f"解答摘要：{' '.join(excerpt.split())}"] if excerpt else [line]


def _dc_likes(post: dict) -> int:
    for action in map(as_dict, as_list(post.get("actions_summary"))):
        if action.get("id") == _DC_LIKE_ACTION and (count := as_count(action.get("count"))) is not None:
            return count
    return as_count(post.get("like_count")) or 0


def _dc_tag(tag: object) -> str:
    """A tag's name: newer forums send objects, older ones strings."""
    return as_text(tag.get("name") if isinstance(tag, dict) else tag).strip()
