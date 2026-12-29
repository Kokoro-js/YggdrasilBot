"""Reddit: a post and its comments from the Arctic Shift archive, as Reddit blocks the server's address."""

import asyncio
import heapq
import html
import itertools
import re
from dataclasses import dataclass
from typing import Literal

import httpx

from yggdrasil.tools.post import Block, Count, Icon, Media, Post
from yggdrasil.tools.shapes import as_dict, as_list, as_text, cn_count, cn_minute, cn_time, epoch
from yggdrasil.tools.web.adapters.common import API_HEADERS, MAX_IMAGES, optional_get, optional_json
from yggdrasil.tools.web.model import AdapterResult, Extracted

HOSTS = (
    "reddit.com",
    "www.reddit.com",
    "old.reddit.com",
    "new.reddit.com",
    "np.reddit.com",
    "m.reddit.com",
    "sh.reddit.com",
    "redd.it",
)
_REDDIT = "https://www.reddit.com"
_ARCTIC_SHIFT = "https://arctic-shift.photon-reddit.com/api"
_VXREDDIT = "https://vxreddit.com"
# vxReddit, an embed fixer for chat apps, answers their link-preview bots with OpenGraph tags (share links resolved).
_EMBED_BOT = {"User-Agent": "Mozilla/5.0 (compatible; Discordbot/2.0; +https://discordapp.com)"}
_ID_RE = re.compile(r"[a-z0-9]{1,16}")
_NAME_RE = re.compile(r"[A-Za-z0-9_-]{1,32}")
# vxReddit's og:site_name: "u/<author> on r/<sub> - ⬆️ <score> | 💬 <comments>" (no comment count for a comment).
_SITE_NAME_RE = re.compile(r"u/(\S+) on r/(\S+) - \u2b06\ufe0f? ?(-?\d+)(?: \| \U0001f4ac ?(\d+))?")
_MEDIA_RE = re.compile(r"!\[(gif|img)\]\([^()\s]*\)")
_GONE = {"[deleted]": "[已删除]", "[removed]": "[已被移除]"}
_ARCHIVE_NOTE = (
    "（Reddit 拒绝了这里的访问，以下内容来自存档站 Arctic Shift：得分和评论数可能落后于 Reddit 上的实际数字）"
)
# Cold, the archive sends some 30 comments a second, so a read asks for at most _MAX_COMMENTS. Past the limit it sends
# the earliest comments and folds replies beyond the breadth and depth caps; these caps leave more room for top-level
# comments than its defaults (4 and 4).
_MAX_COMMENTS = 200
_TREE_PARAMS = {"limit": _MAX_COMMENTS, "start_breadth": 3, "start_depth": 3}
_MAX_THREAD = 100  # of _MAX_COMMENTS, for the comment a permalink points at and its replies
_MAX_DEPTH = 12
_MAX_GALLERY = 20


@dataclass(frozen=True, slots=True)
class _Target:
    post_id: str = ""
    comment_id: str = ""
    share_path: str = ""
    """``/r/<sub>/s/<code>``: a share link, which names neither the post nor the comment."""


@dataclass(slots=True)
class _Embed:
    """vxReddit's OpenGraph summary of a post or a comment."""

    url: str
    title: str
    facts: str
    subreddit: str
    text: str
    images: list[str]
    author: str = ""
    score: int | None = None
    comments: int | None = None


@dataclass(slots=True)
class _Comment:
    id: str
    parent_id: str
    author: str
    text: str
    """Markdown, or the deleted / removed marker."""
    gone: bool
    score: int | None
    op: bool
    mod: bool
    replies: "list[_Comment]"


async def post(client: httpx.AsyncClient, url: httpx.URL) -> AdapterResult:
    """A post with its comments from the Arctic Shift archive, or vxReddit's summary of it when the archive does not
    have it: Reddit answers this server's address with a block page on every host and endpoint."""
    target = _target(url)
    if target is None:
        return None
    shared = None
    if target.share_path:
        shared = await _embed(client, target.share_path)
        target = _embed_target(shared)
        if target is None:
            return None
    post_id, comment_id = target.post_id, target.comment_id
    requests = [
        _archive(client, "posts/ids", {"ids": post_id}),
        _archive(client, "comments/tree", {"link_id": post_id, **_TREE_PARAMS}),
    ]
    if comment_id:
        requests.append(
            _archive(client, "comments/tree", {"link_id": post_id, "parent_id": comment_id, "limit": _MAX_THREAD})
        )
    posts, tree, *thread = await asyncio.gather(*requests)
    found = _pick_post(posts, post_id)
    if found is None:
        return await _summary(client, post_id, comment_id, shared, archive_answered=posts is not None)
    sub = as_text(found.get("subreddit"))
    title = as_text(found.get("title")) or "Reddit 帖子"
    return Extracted(
        final_url=_post_url(sub, post_id),
        title=f"{title} : r/{sub}" if sub else title,
        text=format_reddit(found, tree, thread[0] if thread else None, comment_id),
        via="reddit",
        images=_images(found),
    )


def _pick_post(posts: list | None, post_id: str) -> dict | None:
    return next((p for p in posts or [] if isinstance(p, dict) and p.get("id") == post_id), None)


def card_key(url: httpx.URL) -> str | None:
    target = _target(url)
    if target is None:
        return None
    return f"reddit:{target.post_id or target.share_path}"


async def card(client: httpx.AsyncClient, url: httpx.URL) -> Post | None:
    """The post (also for a link to one of its comments), from the archive or vxReddit's summary."""
    target = _target(url)
    if target is not None and target.share_path:
        target = _embed_target(await _embed(client, target.share_path))
    if target is None:
        return None
    post_id = target.post_id
    found = _pick_post(await _archive(client, "posts/ids", {"ids": post_id}), post_id)
    if found is not None:
        return _card_post(found)
    summary = await _embed(client, f"/comments/{post_id}")
    return _card_summary(summary, post_id) if summary is not None else None


def _card_post(post: dict) -> Post:
    origin = _origin(post)
    kind, link = _linked(post)
    removal = post.get("removed_by_category")
    author = as_text(post.get("author"))
    sub = as_text(post.get("subreddit"))
    moment = epoch(post.get("created_utc"))
    if gallery := _gallery(post):
        media = [Media("photo", picture, alt=caption) for picture, caption in gallery]
    elif kind == "image":
        media = [Media("photo", link)]
    elif kind == "video":
        media = [Media("video", _cover(post), duration_s=_video_seconds(post))]
    else:
        media = []
    blocks = [Block("title", as_text(post.get("title"))), Block("markdown", html.unescape(_post_body(post)))]
    if kind == "page" and origin is post:
        blocks.append(Block("text", link))
    return Post(
        site="reddit",
        url=_post_url(sub, as_text(post.get("id"))),
        author=f"u/{author}" if author and author != "[deleted]" else "[已删除]",
        when=cn_minute(moment) if moment else "",
        facts=[
            fact
            for fact in (
                f"r/{sub}" if sub else "",
                "NSFW" if post.get("over_18") is True else "",
                ("作者已删除" if removal == "deleted" else "已被移除") if removal else "",
            )
            if fact
        ],
        blocks=blocks,
        media=media if origin is post else [],
        counts=_counts(_int(post.get("score")), _int(post.get("num_comments"))),
        quote=_card_post(origin) if origin is not post else None,
    )


def _card_summary(summary: _Embed, post_id: str) -> Post:
    return Post(
        site="reddit",
        url=_post_url(summary.subreddit, post_id),
        author=f"u/{summary.author}" if summary.author else "Reddit",
        facts=[f"r/{summary.subreddit}"] if summary.subreddit else [],
        blocks=[Block("title", summary.title), Block("markdown", _markdown(summary.text))],
        media=[Media("photo", link) for link in summary.images],
        counts=_counts(summary.score, summary.comments),
    )


def _counts(score: int | None, comments: int | None) -> list[Count]:
    counts: tuple[tuple[Icon, str, int | None], ...] = (("upvotes", "得分", score), ("replies", "评论", comments))
    return [Count(icon, label, cn_count(n)) for icon, label, n in counts if n is not None]


def _cover(post: dict) -> str:
    """A video post's preview picture."""
    images = as_list(as_dict(post.get("preview")).get("images"))
    source = as_dict(as_dict(images[0]).get("source")) if images else {}
    link = html.unescape(as_text(source.get("url")))
    return link if link.startswith("https://") else ""


def _video_seconds(post: dict) -> int | None:
    return _int(as_dict(as_dict(post.get("media")).get("reddit_video")).get("duration"))


def _target(url: httpx.URL) -> _Target | None:
    """The post (and comment) a Reddit URL points at; ``None`` for listings, user pages, search and the like."""
    parts = [p for p in url.path.removesuffix(".json").split("/") if p]
    if url.host.lower() == "redd.it":
        return _ids(parts[0]) if len(parts) == 1 else None
    lowered = [p.lower() for p in parts]
    if lowered[:1] == ["gallery"]:
        return _ids(parts[1]) if len(parts) == 2 else None
    if len(parts) >= 2 and lowered[0] in ("r", "u", "user"):
        if len(parts) == 4 and lowered[2] == "s":
            if not (_NAME_RE.fullmatch(parts[1]) and _NAME_RE.fullmatch(parts[3])):
                return None
            return _Target(share_path=f"/{lowered[0]}/{parts[1]}/s/{parts[3]}")
        parts, lowered = parts[2:], lowered[2:]
    if lowered[:1] == ["comments"] and 2 <= len(parts) <= 4:
        return _ids(parts[1], parts[3] if len(parts) == 4 else "")
    return None


def _ids(post_id: str, comment_id: str = "") -> _Target | None:
    post_id, comment_id = post_id.lower(), comment_id.lower()
    if not _ID_RE.fullmatch(post_id) or (comment_id and not _ID_RE.fullmatch(comment_id)):
        return None
    return _Target(post_id, comment_id)


async def _archive(client: httpx.AsyncClient, endpoint: str, params: dict[str, str | int]) -> list | None:
    """The ``data`` list of an Arctic Shift answer; ``None`` when the request failed."""
    answer = await optional_json(
        client.get(f"{_ARCTIC_SHIFT}/{endpoint}", params=params, headers=API_HEADERS), f"arctic shift {endpoint}"
    )
    data = as_dict(answer).get("data")
    return data if isinstance(data, list) else None


async def _embed(client: httpx.AsyncClient, path: str) -> _Embed | None:
    resp = await optional_get(client.get(f"{_VXREDDIT}{path}", headers=_EMBED_BOT), "vxreddit")
    return _parse_embed(resp.text) if resp is not None else None


async def _embed_or(client: httpx.AsyncClient, path: str, known: _Embed | None) -> _Embed | None:
    return known if known is not None else await _embed(client, path)


def _parse_embed(page: str) -> _Embed | None:
    """The OpenGraph tags of a vxReddit page; ``None`` for its "Failed to get data from Reddit" page."""
    from lxml import html as lxml_html
    from lxml.etree import ParserError

    try:
        root = lxml_html.fromstring(page)
    except (ParserError, ValueError):
        return None
    tags: dict[str, list[str]] = {}
    for meta in root.iter("meta"):
        key, content = meta.get("property"), meta.get("content")
        if key and content:
            tags.setdefault(key, []).append(content.strip())
    site_name = (tags.get("og:site_name") or [""])[0]
    if not site_name:
        return None
    facts, subreddit, author, score, comments = site_name, "", "", None, None
    if match := _SITE_NAME_RE.match(site_name):
        author, subreddit, score, comments = match.groups()
        facts = f"r/{subreddit} · u/{author} · {score} 分" + (f" · {comments} 条评论" if comments else "")
    return _Embed(
        url=(tags.get("og:url") or [""])[0],
        title=(tags.get("og:title") or [""])[0],
        facts=facts,
        subreddit=subreddit,
        text=(tags.get("og:description") or [""])[0],
        images=[link for link in tags.get("og:image", []) if _host(link) == "i.redd.it"],
        author=author,
        score=int(score) if score else None,
        comments=int(comments) if comments else None,
    )


def _embed_target(embed: _Embed | None) -> _Target | None:
    if embed is None:
        return None
    try:
        target = _target(httpx.URL(embed.url))
    except (httpx.InvalidURL, UnicodeError):
        return None
    return target if target is not None and target.post_id else None


async def _summary(
    client: httpx.AsyncClient, post_id: str, comment_id: str, shared: _Embed | None, *, archive_answered: bool
) -> AdapterResult:
    """vxReddit's summary of the post (and of the comment linked to), for a post the archive does not have or when
    the archive could not be read (``archive_answered`` false)."""
    post_path = f"/comments/{post_id}"
    requests = [_embed_or(client, post_path, None if comment_id else shared)]
    if comment_id:
        requests.append(_embed_or(client, f"{post_path}/_/{comment_id}", shared))
    summary, *linked = await asyncio.gather(*requests)
    comment = linked[0] if linked else None
    first = summary or comment
    if first is None:
        return None
    title = summary.title if summary is not None else first.title.removeprefix("RE: ")
    sub = next((e.subreddit for e in (summary, comment) if e is not None and e.subreddit), "")
    return Extracted(
        final_url=_post_url(sub, post_id),
        title=f"{title} : r/{sub}" if title and sub else title or "Reddit 帖子",
        text=_format_summary(summary, comment, archive_answered=archive_answered),
        via="reddit",
        images=summary.images[:MAX_IMAGES] if summary is not None else [],
    )


def _format_summary(summary: _Embed | None, comment: _Embed | None, *, archive_answered: bool) -> str:
    """vxReddit's title, facts and text of the post, then of the comment linked to."""
    lines = [summary.title, summary.facts] if summary is not None else []
    archive = (
        "存档站 Arctic Shift 里也没有这个帖子（可能刚发不久或已被删除）"
        if archive_answered
        else "存档站 Arctic Shift 暂时读不到"
    )
    lines.append(f"（Reddit 拒绝了这里的访问，{archive}；以下只是 vxReddit 提供的摘要，评论读不到）")
    if summary is not None:
        lines += [f"图片：{link}" for link in summary.images[:_MAX_GALLERY]]
        if summary.text:
            lines += ["", summary.text]
    if comment is not None:
        lines += ["", f"链接指向的评论（{comment.facts}）：", comment.text or "（没有文字）"]
    return "\n".join(lines)


def format_reddit(post: dict, tree: list | None, thread: list | None = None, comment_id: str = "") -> str:
    """The post's facts, media and text, then its comments: for a comment permalink, that comment's thread first.

    ``tree``: the archive's comment tree of the post (``None``: it could not be read); ``thread``: its tree under the
    linked comment ``comment_id``."""
    origin = _origin(post)
    lines = [as_text(post.get("title")) or "（无标题）", " · ".join(_post_facts(post)), _ARCHIVE_NOTE]
    if removal := post.get("removed_by_category"):
        lines.append("（作者已删除这个帖子）" if removal == "deleted" else "（这个帖子已被版主或 Reddit 移除）")
    if flair := as_text(post.get("link_flair_text")).strip():
        lines.append(f"标签：{flair}")
    if origin is not post:
        lines.append(f"转帖自：{_REDDIT}{as_text(origin.get('permalink'))}")
    lines += _media_lines(origin)
    if body := _post_body(post) or _post_body(origin):
        lines += ["", body]
    lines += _comment_section(post, tree, thread, comment_id)
    return "\n".join(lines)


def _post_facts(post: dict) -> list[str]:
    facts = [f"r/{sub}"] if (sub := as_text(post.get("subreddit"))) else []
    author = as_text(post.get("author"))
    facts.append(f"u/{author}" if author and author != "[deleted]" else "作者 [已删除]")
    if (score := _int(post.get("score"))) is not None:
        ratio = post.get("upvote_ratio")
        facts.append(f"{score} 分（{ratio:.0%} 赞成）" if isinstance(ratio, float) else f"{score} 分")
    if (comments := _int(post.get("num_comments"))) is not None:
        facts.append(f"{comments} 条评论")
    if when := epoch(post.get("created_utc")):
        facts.append(cn_time(when))
    flags = (("over_18", "NSFW"), ("spoiler", "剧透"), ("locked", "已锁定评论"))
    return facts + [label for key, label in flags if post.get(key) is True]


def _origin(post: dict) -> dict:
    """The post a crosspost reposts (its media and text are there), else ``post``."""
    parents = post.get("crosspost_parent_list")
    return parents[0] if isinstance(parents, list) and parents and isinstance(parents[0], dict) else post


def _post_body(post: dict) -> str:
    body = as_text(post.get("selftext")).strip()
    return "" if body in _GONE else _markdown(body)


def _media_lines(post: dict) -> list[str]:
    if gallery := _gallery(post):
        shown = gallery[:_MAX_GALLERY]
        more = f"，只列出前 {len(shown)} 张" if len(gallery) > len(shown) else ""
        return [
            f"图集（{len(gallery)} 张{more}）：",
            *(f"{link}（{caption}）" if caption else link for link, caption in shown),
        ]
    kind, link = _linked(post)
    if kind == "image":
        return [f"图片：{link}"]
    if kind == "video":
        return [f"视频：{link}（只能看到标题和文字，无法得知视频里的内容）"]
    return [f"链接：{link}"] if kind == "page" else []


def _linked(post: dict) -> tuple[Literal["image", "video", "page", ""], str]:
    """What a post without a gallery links to, and the link; ``""`` for a text post."""
    link = as_text(post.get("url"))
    link = _REDDIT + link if link.startswith("/") else link
    if post.get("is_self") is True or not link.startswith(("https://", "http://")):
        return "", ""
    host = _host(link)
    if host == "i.redd.it" or post.get("post_hint") == "image":
        return "image", link
    if host == "v.redd.it" or post.get("is_video") is True:
        return "video", link
    return "page", link


def _gallery(post: dict) -> list[tuple[str, str]]:
    """The gallery's images in order, with their captions."""
    metadata = as_dict(post.get("media_metadata"))
    images = []
    for item in map(as_dict, as_list(as_dict(post.get("gallery_data")).get("items"))):
        source = as_dict(as_dict(metadata.get(str(item.get("media_id")))).get("s"))
        link = source.get("u") or source.get("gif")
        if isinstance(link, str) and link.startswith("https://"):
            images.append((html.unescape(link), as_text(item.get("caption")).strip()))
    return images


def _images(post: dict) -> list[str]:
    """The post's own images (a direct upload or the gallery's), for the caller to show."""
    origin = _origin(post)
    links = [link for link, _ in _gallery(origin)] or [as_text(origin.get("url"))]
    return [link for link in links if _host(link) in ("i.redd.it", "preview.redd.it")][:MAX_IMAGES]


def _comment_section(post: dict, tree: list | None, thread: list | None, comment_id: str) -> list[str]:
    if tree is None and thread is None:
        return ["", "（评论没能从存档读到）"]
    roots = _comments(tree)
    lines: list[str] = []
    budget, skip = _MAX_COMMENTS, None
    if comment_id:
        index = _index(roots)
        linked = next((c for c in _comments(thread) if c.id == comment_id), None) or index.get(comment_id)
        if linked is None:
            lines += ["", "（链接指向的评论不在存档里，可能已被删除）"]
        else:
            chain = _ancestors(linked, index)
            block, shown = _thread(linked, len(chain), _pick([linked], _MAX_THREAD), linked)
            context = [line for depth, node in enumerate(chain) for line in _comment_lines(node, depth)]
            label = "链接指向的评论及其回复" + ("（前几层是它所回复的评论）" if chain else "")
            lines += ["", f"{label}：", "", *context, *block]
            budget, skip = budget - shown, index.get(comment_id)
    noun = "其他评论" if comment_id else "评论"
    total = _int(post.get("num_comments")) or 0
    if tree is None:
        return [*lines, "", f"（{noun}没能从存档读到）"]
    picked = _pick(roots, budget, skip)
    threads = [_thread(root, 0, picked) for root in roots if id(root) in picked]
    shown = sum(count for _, count in threads)
    if not shown:
        return [*lines, "", "（还没有评论）" if not total else f"（存档里没有{noun}）"]
    total = max(total, shown)
    if shown < total:
        lines += [
            "",
            f"{noun}（帖子共 {total} 条评论，这里显示其中 {shown} 条，按得分排序；评论多时存档只给出较早的一部分）：",
        ]
    else:
        lines += ["", f"{noun}（共 {shown} 条，按得分排序）："]
    for block, _ in threads:
        if block:
            lines += ["", *block]  # blank lines only between threads: pagination strips paragraph indents
    return lines


def _comments(listing: object, depth: int = 0) -> list[_Comment]:
    """The comments of an archive tree listing, best-scored first. Collapsed ``more`` stubs, deleted leaves and replies
    deeper than ``_MAX_DEPTH`` are left out; deleted parents stay so their replies keep their context."""
    if not isinstance(listing, list) or depth > _MAX_DEPTH:
        return []
    comments = []
    for node in listing:
        data = node.get("data") if isinstance(node, dict) and node.get("kind") == "t1" else None
        if not isinstance(data, dict):
            continue
        children = _comments(as_dict(as_dict(data.get("replies")).get("data")).get("children"), depth + 1)
        body = as_text(data.get("body")).strip()
        gone = not body or body in _GONE
        if gone and not children:
            continue
        author = as_text(data.get("author"))
        comments.append(
            _Comment(
                id=as_text(data.get("id")),
                parent_id=as_text(data.get("parent_id")),
                author=author if author and author != "[deleted]" else "[已删除]",
                text=_GONE.get(body, "[已删除]") if gone else _markdown(body),
                gone=gone,
                score=_int(data.get("score")),
                op=data.get("is_submitter") is True,
                mod=data.get("distinguished") == "moderator",
                replies=children,
            )
        )
    comments.sort(key=lambda c: -(c.score or 0))
    return comments


def _index(roots: list[_Comment]) -> dict[str, _Comment]:
    index: dict[str, _Comment] = {}
    stack = list(roots)
    while stack:
        node = stack.pop()
        index[node.id] = node
        stack += node.replies
    return index


def _ancestors(comment: _Comment, index: dict[str, _Comment]) -> list[_Comment]:
    """The comments ``comment`` replies to that the tree has, top-level first."""
    chain: list[_Comment] = []
    parent = comment.parent_id
    while parent.startswith("t1_") and (node := index.get(parent[3:])) is not None and len(chain) < _MAX_DEPTH:
        chain.append(node)
        parent = node.parent_id
    return chain[::-1]


def _pick(roots: list[_Comment], budget: int, skip: _Comment | None = None) -> set[int]:
    """``id()`` of up to ``budget`` comments to show (deleted parents are free), best first. A reply becomes a
    candidate once its parent is picked and ranks at its score divided by its depth + 1: top-level comments go first
    unless a reply scored far higher. With equal scores (the archive's are 0 or 1 for new posts) that is the archive's
    order, level by level."""
    picked: set[int] = set()
    order = itertools.count()
    heap: list[tuple[float, int, int, _Comment]] = []

    def offer(nodes: list[_Comment], depth: int) -> None:
        for node in nodes:
            if node is not skip:
                heapq.heappush(heap, (-(node.score or 0) / (depth + 1), next(order), depth, node))

    offer(roots, 0)
    while heap and budget > 0:
        _, _, depth, node = heapq.heappop(heap)
        picked.add(id(node))
        budget -= not node.gone
        offer(node.replies, depth + 1)
    return picked


def _thread(node: _Comment, depth: int, picked: set[int], linked: _Comment | None = None) -> tuple[list[str], int]:
    """Lines of ``node`` and its picked replies, indented by depth, and how many comments they show."""
    lines: list[str] = []
    count = 0
    for reply in node.replies:
        if id(reply) in picked:
            block, shown = _thread(reply, depth + 1, picked, linked)
            lines += block
            count += shown
    if node.gone and not lines:
        return [], 0
    return _comment_lines(node, depth, node is linked) + lines, count + (not node.gone)


def _comment_lines(node: _Comment, depth: int, linked: bool = False) -> list[str]:
    tags = [tag for tag, on in (("楼主", node.op), ("版主", node.mod)) if on]
    if node.score is not None and not node.gone:
        tags.append(f"{node.score} 分")
    if linked:
        tags.append("链接指向这条")
    who = f"{node.author}（{'，'.join(tags)}）" if tags else node.author
    pad = "  " * depth
    head, *rest = [line for line in node.text.splitlines() if line.strip()] or [""]
    return [f"{pad}- {who}：{head}", *(f"{pad}  {line}" for line in rest)]


def _markdown(text: str) -> str:
    """Reddit Markdown with its inline media codes (``![gif](giphy|...)``, ``![img](emote|...)``) named instead."""
    text = _MEDIA_RE.sub(lambda m: "[动图]" if m.group(1) == "gif" else "[图片]", text)
    return text.replace("&#x200B;", "").strip()


def _post_url(subreddit: str, post_id: str) -> str:
    if _NAME_RE.fullmatch(subreddit):
        return f"{_REDDIT}/r/{subreddit}/comments/{post_id}/"
    return f"{_REDDIT}/comments/{post_id}/"


def _host(link: str) -> str:
    try:
        return httpx.URL(link).host.lower()
    except (httpx.InvalidURL, UnicodeError):  # UnicodeEncodeError: a lone surrogate in the link
        return ""


def _int(value: object) -> int | None:
    """A score or a count; ``None`` when missing or beyond any real one (ranking divides scores as floats)."""
    return value if isinstance(value, int) and not isinstance(value, bool) and abs(value) < 10**12 else None
