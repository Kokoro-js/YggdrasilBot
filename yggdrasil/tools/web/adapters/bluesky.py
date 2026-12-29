"""Bluesky: a post with its thread, or a profile with its latest posts, from the public AppView API."""

import asyncio
import re
from dataclasses import dataclass

import httpx

from yggdrasil.core.errors import ToolError
from yggdrasil.tools.shapes import as_count, as_dict, as_list, as_text, cn_count, cn_datetime
from yggdrasil.tools.web.adapters.common import API_HEADERS, MAX_IMAGES, json_body, main_response, optional_json
from yggdrasil.tools.web.model import AdapterResult, Extracted

_API = "https://public.api.bsky.app/xrpc"
_PATH_RE = re.compile(r"^/profile/([^/]{1,300})(?:/post/([^/]{1,600}))?/?$")
_HANDLE_RE = re.compile(r"[A-Za-z0-9-]{1,63}(?:\.[A-Za-z0-9-]{1,63}){1,10}")
_DID_RE = re.compile(r"did:[a-z]{1,16}:[A-Za-z0-9._:%-]{1,256}")
_RKEY_RE = re.compile(r"[A-Za-z0-9._:~-]{1,512}")
# All top-level replies come at once whatever the depth (some 200 on a busy post): 300-800 KB with this depth, of which
# levels past the second add little.
_MAX_PARENTS = 20
_THREAD_PARAMS = {"depth": 4, "parentHeight": _MAX_PARENTS}
_FEED_LIMIT = 10
_MAX_REPLIES = 100
_MAX_BRANCH = 10  # replies shown under one reply
_MAX_FACETS = 100
_MAX_URI_CHARS = 2000
_MAX_SNIPPET = 200
_LOGGED_OUT_HIDDEN = "!no-unauthenticated"
_POST = "app.bsky.feed.defs#threadViewPost"
_NOT_FOUND = "app.bsky.feed.defs#notFoundPost"
_BLOCKED = "app.bsky.feed.defs#blockedPost"


async def page(client: httpx.AsyncClient, url: httpx.URL) -> AdapterResult:
    """A post with its parents and replies, or a profile with its latest posts: bsky.app is a JavaScript app that
    gives a plain reader only the OpenGraph tags."""
    match = _PATH_RE.match(url.path)
    if match is None:
        return None
    actor, rkey = match.groups()
    if not (_HANDLE_RE.fullmatch(actor) or _DID_RE.fullmatch(actor)):
        return None
    if rkey is None:
        return await _profile(client, actor)
    return await _post(client, actor, rkey) if _RKEY_RE.fullmatch(rkey) else None


async def _post(client: httpx.AsyncClient, actor: str, rkey: str) -> AdapterResult:
    params = {"uri": f"at://{actor}/app.bsky.feed.post/{rkey}", **_THREAD_PARAMS}
    resp = await main_response(
        client.get(f"{_API}/app.bsky.feed.getPostThread", params=params, headers=API_HEADERS), "bluesky thread"
    )
    data = json_body(resp, any_status=True)
    if resp is None or not isinstance(data, dict):
        return None
    if resp.status_code == 400 and data.get("error") == "NotFound":
        raise ToolError("Bluesky 上没有这条帖子（可能已被删除，或链接里的用户不存在）")
    thread = data.get("thread") if resp.status_code == 200 else None
    if not isinstance(thread, dict):
        return None
    if thread.get("$type") == _NOT_FOUND:
        raise ToolError("Bluesky 上没有这条帖子（可能已被删除）")
    if thread.get("$type") == _BLOCKED:
        raise ToolError("这条 Bluesky 帖子因屏蔽关系无法查看")
    post = thread.get("post")
    if not isinstance(post, dict) or _hidden(as_dict(post.get("author"))):
        return None  # the generic reader then shows what bsky.app shows logged-out viewers
    author = as_dict(post.get("author"))
    handle = _actor_id(author) or actor
    name = _name(author)
    title = f"{name}（@{handle}）在 Bluesky 上的帖子" if name else f"@{handle} 在 Bluesky 上的帖子"
    return Extracted(
        final_url=f"https://bsky.app/profile/{handle}/post/{rkey}",
        title=title,
        text=format_thread(thread),
        via="bluesky",
        images=_images(post.get("embed")),
    )


async def _profile(client: httpx.AsyncClient, actor: str) -> AdapterResult:
    resp, feed = await asyncio.gather(
        main_response(
            client.get(f"{_API}/app.bsky.actor.getProfile", params={"actor": actor}, headers=API_HEADERS),
            "bluesky profile",
        ),
        optional_json(
            client.get(
                f"{_API}/app.bsky.feed.getAuthorFeed",
                params={"actor": actor, "limit": _FEED_LIMIT, "filter": "posts_and_author_threads"},
                headers=API_HEADERS,
            ),
            "bluesky author feed",
        ),
    )
    data = json_body(resp, any_status=True)
    if resp is None or not isinstance(data, dict):
        return None
    if resp.status_code == 400:
        error, message = data.get("error"), str(data.get("message") or "")
        if error == "AccountTakedown":
            raise ToolError(f"Bluesky 用户 @{actor} 已被平台封禁")
        if error == "AccountDeactivated":
            raise ToolError(f"Bluesky 用户 @{actor} 已停用账号")
        if "not found" in message.lower():
            raise ToolError(f"Bluesky 上没有 @{actor} 这个用户")
    if resp.status_code != 200 or _hidden(data):
        return None
    handle = _actor_id(data) or actor
    name = _name(data)
    feed_items = raw if isinstance(feed, dict) and isinstance(raw := feed.get("feed"), list) else None
    return Extracted(
        final_url=f"https://bsky.app/profile/{handle}",
        title=f"{name}（@{handle}）的 Bluesky 主页" if name else f"@{handle} 的 Bluesky 主页",
        text=format_profile(data, feed_items),
        via="bluesky",
    )


def format_thread(thread: dict) -> str:
    """The parent chain (oldest first), the post with its embeds, then its replies as a tree."""
    post = as_dict(thread.get("post"))
    author = as_dict(post.get("author"))
    record = as_dict(post.get("record"))
    lines: list[str] = []
    parents = _parents(thread)
    if parents:
        lines.append("上文（这条帖子是一条回复，以下是它所回复的帖子，从最早的开始）：")
        oldest = parents[0]
        if oldest.get("$type") == _POST and as_dict(as_dict(as_dict(oldest.get("post")).get("record")).get("reply")):
            lines.append("（更早的上文未显示）")
        for parent in parents:
            lines += ["", *_context_lines(parent)]
        lines += ["", "帖子："]
    facts = [f"作者 {_who(author)}", _when(post)]
    facts += _counts(post)
    lines.append(" · ".join(facts))
    if text := _rich_text(record):
        lines += ["", text]
    if embed := _embed_lines(post.get("embed"), compact=False):
        lines += ["", *embed]
    lines += _reply_lines(thread, author.get("did"))
    return "\n".join(lines)


def format_profile(profile: dict, feed: list | None) -> str:
    """The profile's name, description and counts, then its latest posts; ``feed`` is ``None`` when it could not be
    read."""
    lines = [_who(profile)]
    if description := as_text(profile.get("description")).strip():
        lines.append(description)
    facts = []
    for label, key in (("粉丝", "followersCount"), ("关注", "followsCount"), ("帖子", "postsCount")):
        if (count := as_count(profile.get(key))) is not None:
            facts.append(f"{label} {cn_count(count)}")
    if profile.get("createdAt"):
        facts.append(f"注册于 {cn_datetime(profile['createdAt'])}")
    if facts:
        lines.append(" · ".join(facts))
    if feed is None:
        lines += ["", "（最新帖子没能读到）"]
        return "\n".join(lines)
    items = [item for item in feed if isinstance(item, dict) and isinstance(item.get("post"), dict)][:_FEED_LIMIT]
    if not items:
        lines += ["", "（还没有发过帖子）"]
        return "\n".join(lines)
    lines += ["", f"最新的 {len(items)} 条帖子（含转发，按发帖或转发的先后从新到旧；时间为原帖的发帖时间）："]
    for item in items:
        lines += ["", *_feed_item_lines(item)]
    return "\n".join(lines)


def _feed_item_lines(item: dict) -> list[str]:
    post = item["post"]
    reason = as_dict(item.get("reason"))
    marks = []
    if reason.get("$type") == "app.bsky.feed.defs#reasonRepost":
        marks.append(f"转发了 {_who(as_dict(post.get('author')))} 的帖子")
    elif reason.get("$type") == "app.bsky.feed.defs#reasonPin":
        marks.append("置顶")
    parent = as_dict(as_dict(item.get("reply")).get("parent"))
    if parent_author := _actor_id(as_dict(parent.get("author"))):
        marks.append(f"回复 @{parent_author}")
    facts = [_when(post), *_counts(post)]
    head = f"[{'，'.join(marks)}] " if marks else ""
    out = [f"- {head}{' · '.join(facts)}"]
    if _hidden(as_dict(post.get("author"))):
        return [*out, "  [作者设置为仅对登录用户可见]"]
    body = [line for line in _rich_text(as_dict(post.get("record"))).splitlines() if line.strip()]
    body += _embed_lines(post.get("embed"), compact=True)
    return out + [f"  {line}" for line in body]


def _parents(thread: dict) -> list[dict]:
    chain = []
    node = thread.get("parent")
    while isinstance(node, dict) and len(chain) < _MAX_PARENTS:
        chain.append(node)
        node = node.get("parent")
    return chain[::-1]


def _context_lines(node: dict) -> list[str]:
    kind = node.get("$type")
    if kind == _NOT_FOUND:
        return ["- [已删除的帖子]"]
    if kind == _BLOCKED:
        return ["- [被屏蔽的帖子]"]
    post = as_dict(node.get("post"))
    head = f"- {_who(as_dict(post.get('author')))} · {_when(post)}："
    if _hidden(as_dict(post.get("author"))):
        return [head + "[作者设置为仅对登录用户可见]"]
    body = [line for line in _rich_text(as_dict(post.get("record"))).splitlines() if line.strip()]
    body += _embed_lines(post.get("embed"), compact=True)
    first, *rest = body or [""]
    return [head + first, *(f"  {line}" for line in rest)]


def _reply_lines(thread: dict, op_did: object) -> list[str]:
    replies = _thread_replies(thread)
    total = as_count(as_dict(thread.get("post")).get("replyCount"))
    if not replies:
        return ["", "（还没有回复）"] if not total else ["", f"（这条帖子有 {total} 条回复，但没能读到）"]
    out: list[str] = []
    budget = _Budget(_MAX_REPLIES)
    top = 0
    for reply in replies:
        if budget.left <= 0:
            budget.cut = True
            break
        tree: list[str] = []
        _tree_lines(reply, 0, op_did, budget, tree)
        out += ["", *tree]  # blank lines only between threads: pagination strips paragraph indents
        top += 1
    nested = _MAX_REPLIES - budget.left - top
    counted = f"这条帖子共有 {total} 条直接回复；" if total is not None else ""
    listed = f"{top} 条直接回复" + (f"和其下的 {nested} 条回复" if nested else "")
    head = f"回复（{counted}以下按 Bluesky 的排序列出 {listed}，缩进表示回复关系）："
    note = ["", f"（共显示 {top + nested} 条回复，已到上限，其余没有显示）"] if budget.cut else []
    return ["", head, *out, *note]


@dataclass(slots=True)
class _Budget:
    left: int
    cut: bool = False
    """A reply was left out because the budget ran out."""


def _thread_replies(node: dict) -> list[dict]:
    return [r for r in as_list(node.get("replies")) if isinstance(r, dict) and r.get("$type") == _POST]


def _tree_lines(node: dict, depth: int, op_did: object, budget: _Budget, out: list[str]) -> None:
    budget.left -= 1
    post = as_dict(node.get("post"))
    author = as_dict(post.get("author"))
    pad = "  " * depth
    who = _who(author) + ("（原帖作者）" if op_did and author.get("did") == op_did else "")
    if likes := as_count(post.get("likeCount")):
        who += f" · {cn_count(likes)} 赞"
    if _hidden(author):
        body = ["[作者设置为仅对登录用户可见]"]
    else:
        body = [line for line in _rich_text(as_dict(post.get("record"))).splitlines() if line.strip()]
        body += _embed_lines(post.get("embed"), compact=True)
    first, *rest = body or [""]
    out.append(f"{pad}- {who}：{first}")
    out.extend(f"{pad}  {line}" for line in rest)
    shown = 0
    for child in _thread_replies(node)[:_MAX_BRANCH]:
        if budget.left <= 0:
            budget.cut = True
            return
        _tree_lines(child, depth + 1, op_did, budget, out)
        shown += 1
    if (count := as_count(post.get("replyCount"))) is not None and count > shown:
        out.append(f"{pad}  （下面还有 {count - shown} 条回复未显示）")


def _rich_text(record: dict) -> str:
    """The post text with each link's full URL where the visible text shortens it; facet offsets count UTF-8
    bytes."""
    text = as_text(record.get("text"))
    facets = record.get("facets")
    if not text or not isinstance(facets, list):
        return text.replace("\r\n", "\n").strip()
    raw = text.encode()
    links = []
    for facet in facets[:_MAX_FACETS]:
        index = as_dict(as_dict(facet).get("index"))
        start, end = as_count(index.get("byteStart")), as_count(index.get("byteEnd"))
        if start is None or end is None or not start < end <= len(raw):
            continue
        uri = next(
            (
                feature["uri"]
                for feature in as_list(as_dict(facet).get("features"))
                if isinstance(feature, dict)
                and feature.get("$type") == "app.bsky.richtext.facet#link"
                and isinstance(feature.get("uri"), str)
                and 0 < len(feature["uri"]) <= _MAX_URI_CHARS
            ),
            None,
        )
        if uri is not None:
            links.append((start, end, uri))
    parts, pos = [], 0
    for start, end, uri in sorted(links):
        if start < pos:
            continue  # overlaps the previous link
        parts += [raw[pos:start].decode(errors="ignore"), _link_text(raw[start:end].decode(errors="ignore"), uri)]
        pos = end
    parts.append(raw[pos:].decode(errors="ignore"))
    return "".join(parts).replace("\r\n", "\n").strip()


def _link_text(visible: str, uri: str) -> str:
    def bare(link: str) -> str:
        return link.split("://", 1)[-1].removeprefix("www.").rstrip("/")

    if bare(visible) == bare(uri):
        return visible
    if visible.rstrip().endswith(("...", "…")):
        return uri
    return f"{visible}（{uri}）"


def _embed_lines(embed: object, compact: bool) -> list[str]:
    """The embed view of a post: whole for the post itself, one bracketed line each for replies and quotes."""
    embed = as_dict(embed)
    kind = embed.get("$type")
    if kind == "app.bsky.embed.images#view":
        images = [i for i in as_list(embed.get("images")) if isinstance(i, dict)]
        alts = [as_text(i.get("alt")).strip() for i in images]
        if compact:
            described = "；".join(_snippet(alt) for alt in alts if alt)
            return [f"[图片 {len(images)} 张{'：' + described if described else ''}]"] if images else []
        lines = [f"图片（{len(images)} 张）："] if images else []
        lines += [f"- 图 {n}：{alt or '（无说明文字）'}" for n, alt in enumerate(alts, 1)]
        return lines
    if kind == "app.bsky.embed.external#view":
        card = as_dict(embed.get("external"))
        title, link = as_text(card.get("title")).strip(), as_text(card.get("uri"))
        description = as_text(card.get("description")).strip()
        if compact:
            return [f"[链接卡片：{_snippet(title) or link}{f' <{link}>' if title and link else ''}]"]
        lines = [f"链接卡片：{title or '（无标题）'}"]
        if description:
            lines.append(description)
        if link:
            lines.append(f"链接：{link}")
        return lines
    if kind == "app.bsky.embed.video#view":
        alt = as_text(embed.get("alt")).strip()
        if compact:
            return [f"[视频{'：' + _snippet(alt) if alt else ''}]"]
        return [f"视频（说明文字：{alt}）" if alt else "视频（无说明文字）"]
    if kind == "app.bsky.embed.record#view":
        return _record_lines(as_dict(embed.get("record")), compact)
    if kind == "app.bsky.embed.recordWithMedia#view":
        media = _embed_lines(embed.get("media"), compact)
        quoted = _record_lines(as_dict(as_dict(embed.get("record")).get("record")), compact)
        return media + ([""] if media and quoted and not compact else []) + quoted
    return []


def _record_lines(view: dict, compact: bool) -> list[str]:
    """A quoted record: a post, or a feed, list or starter pack."""
    kind = view.get("$type")
    if kind == "app.bsky.embed.record#viewRecord":
        author = as_dict(view.get("author"))
        if _hidden(author):
            return ["[引用的帖子：作者设置为仅对登录用户可见]"]
        text = _rich_text(as_dict(view.get("value")))
        if compact:
            return [f"[引用 {_who(author)}：{_snippet(' '.join(text.split()))}]"]
        lines = [f"引用的帖子：{_who(author)} · {_when(view)}"]
        lines += [line for line in text.splitlines() if line.strip()]
        for nested in as_list(view.get("embeds"))[:2]:
            lines += _embed_lines(nested, compact=True)
        return [lines[0], *(f"> {line}" for line in lines[1:])]
    simple = {
        "app.bsky.embed.record#viewNotFound": "[引用的帖子已删除]",
        "app.bsky.embed.record#viewBlocked": "[引用的帖子因屏蔽关系无法查看]",
        "app.bsky.embed.record#viewDetached": "[引用的帖子已被其作者取消引用]",
    }
    if kind in simple:
        return [simple[kind]]
    if kind == "app.bsky.feed.defs#generatorView":
        return [f"[引用的自定义信息流：{as_text(view.get('displayName')) or '未命名'}]"]
    if kind == "app.bsky.graph.defs#listView":
        return [f"[引用的列表：{as_text(view.get('name')) or '未命名'}]"]
    if kind == "app.bsky.graph.defs#starterPackViewBasic":
        return [f"[引用的入门包：{as_text(as_dict(view.get('record')).get('name')) or '未命名'}]"]
    return []


def _images(embed: object) -> list[str]:
    """Full-size image URLs of a post's own images."""
    embed = as_dict(embed)
    if embed.get("$type") == "app.bsky.embed.recordWithMedia#view":
        embed = as_dict(embed.get("media"))
    if embed.get("$type") != "app.bsky.embed.images#view":
        return []
    urls = [as_dict(i).get("fullsize") for i in as_list(embed.get("images"))]
    return [u for u in urls if isinstance(u, str) and u.startswith("https://")][:MAX_IMAGES]


def _counts(post: dict) -> list[str]:
    facts = []
    for label, key in (("赞", "likeCount"), ("转发", "repostCount"), ("引用", "quoteCount"), ("回复", "replyCount")):
        if (count := as_count(post.get(key))) is not None:
            facts.append(f"{cn_count(count)} {label}")
    return facts


def _when(post: dict) -> str:
    """When a post (or a quoted record view) was written."""
    record = as_dict(post.get("record")) or as_dict(post.get("value"))
    return cn_datetime(record.get("createdAt") or post.get("indexedAt"))


def _hidden(author: dict) -> bool:
    """Whether the account asked apps not to show it to logged-out viewers, as this reader is."""
    labels = as_list(author.get("labels"))
    return any(isinstance(label, dict) and label.get("val") == _LOGGED_OUT_HIDDEN for label in labels)


def _actor_id(author: dict) -> str:
    """The handle, or the DID when the handle does not resolve."""
    handle = as_text(author.get("handle"))
    if handle and handle != "handle.invalid" and _HANDLE_RE.fullmatch(handle):
        return handle
    did = as_text(author.get("did"))
    return did if _DID_RE.fullmatch(did) else ""


def _name(author: dict) -> str:
    return " ".join(as_text(author.get("displayName")).split())


def _who(author: dict) -> str:
    handle = _actor_id(author)
    name = _name(author)
    if not handle:
        return name or "未知用户"
    return f"{name}（@{handle}）" if name else f"@{handle}"


def _snippet(text: str) -> str:
    return text if len(text) <= _MAX_SNIPPET else text[:_MAX_SNIPPET] + "…"
