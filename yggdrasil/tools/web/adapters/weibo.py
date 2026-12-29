"""Weibo: a post, the post it reposts and its hottest comments from the JSON endpoints that the site's visitor
handshake opens to a logged-out reader."""

import asyncio
import re
from datetime import datetime
from html import unescape

import httpx

from yggdrasil.core.errors import ToolError
from yggdrasil.tools.post import Block, Count, Icon, Media, Post
from yggdrasil.tools.shapes import (
    CN_TZ,
    MAX_COUNT,
    as_count,
    as_dict,
    as_list,
    as_text,
    cn_count,
    cn_minute,
    cn_time,
    fmt_duration,
)
from yggdrasil.tools.web.adapters.common import MAX_IMAGES, json_body, main_response, no_transcript, optional_json
from yggdrasil.tools.web.model import AdapterResult, Extracted

HOSTS = ("weibo.com", "www.weibo.com", "m.weibo.cn", "weibo.cn")
_WEIBO = "https://weibo.com"
# The handshake the site's own pages run for a visitor: it sets the SUB / SUBP cookies, without which the endpoints
# below redirect to a visitor page.
_VISITOR = "https://passport.weibo.com/visitor/genvisitor2"
_VISITOR_FORM = {"cb": "visitor_gray_callback", "tid": "", "from": "weibo"}
_HEADERS = {"Referer": "https://weibo.com/"}
# /<uid>/<post>, /detail/<mid> (also /2/detail/<mid>), /status/<bid or mid>; _post_id checks the post segment.
_PATH_RE = re.compile(r"^/(?:\d{1,20}|(?:\d/)?detail|status)/([0-9A-Za-z]{1,20})/?$")
_MID_RE = re.compile(r"\d{1,20}")
_BID_RE = re.compile(r"[0-9A-Za-z]{8,9}")
_TCN_RE = re.compile(r"https?://t\.cn/[0-9A-Za-z]{1,16}")
_TAG_RE = re.compile(r"<[^<>]*>")
_GONE_CODE = 20101
_MAX_COMMENTS = 10
_MAX_VIDEOS = 10
_MAX_LINKS = 50
_MAX_URL_CHARS = 500


async def post(client: httpx.AsyncClient, url: httpx.URL) -> AdapterResult:
    """A post, its long text, the post it reposts and its hottest comments; ``None`` when the visitor route fails."""
    status = await _status(client, url)
    if status is None:
        return None
    uid, mid = _uid(status), _mid(status)
    long_text, original_long_text, comments = await asyncio.gather(
        _long_text(client, status),
        _long_text(client, as_dict(status.get("retweeted_status"))),
        _comments(client, mid, uid, as_count(status.get("comments_count"))),
    )
    author = as_text(as_dict(status.get("user")).get("screen_name")) or "微博用户"
    text = format_weibo(status, long_text, original_long_text, comments)
    images = [*_pictures(status), *_pictures(as_dict(status.get("retweeted_status")))][:MAX_IMAGES]
    return Extracted(_link(status), f"{author} 的微博", text, "weibo", images=images)


def card_key(url: httpx.URL) -> str | None:
    post_id = _post_id(url.path)
    return f"weibo:{post_id}" if post_id is not None else None


async def card(client: httpx.AsyncClient, url: httpx.URL) -> Post | None:
    status = await _status(client, url)
    if status is None:
        return None
    original = as_dict(status.get("retweeted_status"))
    long_text, original_long_text = await asyncio.gather(_long_text(client, status), _long_text(client, original))
    post = _card_post(status, long_text)
    if original.get("user"):
        post.quote = _card_post(original, original_long_text)
    elif original:
        post.quote_gone = _body(original, None) or "原微博看不到了"
    return post


def _card_post(status: dict, long_text: dict | None) -> Post:
    user = as_dict(status.get("user"))
    region = as_text(status.get("region_name")).strip()
    moment = _moment(status.get("created_at"))
    strategy = as_dict(status.get("number_display_strategy"))
    counts: tuple[tuple[Icon, str, str], ...] = (
        ("reposts", "转发", "reposts_count"),
        ("replies", "评论", "comments_count"),
        ("likes", "赞", "attitudes_count"),
    )
    videos = [Media("video", _https(v.get("page_pic")), duration_s=_seconds(v)) for v in _videos(status)]
    return Post(
        site="weibo",
        url=_link(status),
        author=as_text(user.get("screen_name")) or "微博用户",
        avatar=_https(user.get("avatar_large")),
        when=cn_minute(moment) if moment else "",
        facts=[region] if region else [],
        blocks=[Block("text", _body(status, long_text))],
        media=[*(Media("photo", link) for link in _pictures(status)), *videos],
        counts=[
            Count(icon, label, _shown_count(n, strategy))
            for icon, label, key in counts
            if (n := as_count(status.get(key))) is not None
        ],
    )


def _link(status: dict) -> str:
    return f"{_WEIBO}/{_uid(status)}/{as_text(status.get('mblogid'))}"


def _uid(status: dict) -> str:
    user = as_dict(status.get("user"))
    return _id(user.get("idstr")) or _id(user.get("id"))


def _mid(status: dict) -> str:
    return _id(status.get("idstr")) or _id(status.get("mid"))


async def _status(client: httpx.AsyncClient, url: httpx.URL) -> dict | None:
    """The status answer of the post at ``url``, with its ids and text; ``None`` when the visitor route fails."""
    post_id = _post_id(url.path)
    if post_id is None:
        return None
    visitor = await main_response(client.post(_VISITOR, data=_VISITOR_FORM), "weibo visitor handshake")
    if visitor is None or visitor.status_code != 200 or not any(c.name == "SUB" for c in visitor.cookies.jar):
        return None
    resp = await main_response(
        client.get(f"{_WEIBO}/ajax/statuses/show", params={"id": post_id, "locale": "zh-CN"}, headers=_HEADERS),
        "weibo status",
    )
    status = json_body(resp)
    if not isinstance(status, dict):
        return None
    message = as_text(status.get("message"))
    if status.get("ok") == 0 and (status.get("error_code") == _GONE_CODE or "不存在" in message or "删除" in message):
        raise ToolError("这条微博不存在或已被删除")
    bid = as_text(status.get("mblogid"))
    if status.get("ok") != 1 or not _uid(status) or not _mid(status) or not _BID_RE.fullmatch(bid):
        return None
    if not isinstance(status.get("text_raw"), str) and not isinstance(status.get("text"), str):
        return None
    return status


def _post_id(path: str) -> str | None:
    match = _PATH_RE.match(path)
    if match is None:
        return None
    post_id = match.group(1)
    if _MID_RE.fullmatch(post_id):
        return post_id
    # A bid is 8 or 9 base-62 characters; lower-case words of that length are pages (``/<uid>/myfollow``).
    return post_id if _BID_RE.fullmatch(post_id) and not post_id.islower() else None


async def _long_text(client: httpx.AsyncClient, status: dict) -> dict | None:
    """The long-text answer (``longTextContent``, ``url_struct``) of a post whose status answer cuts its text short;
    ``None`` when it is not cut or could not be read."""
    bid = as_text(status.get("mblogid"))
    if status.get("isLongText") is not True or not _BID_RE.fullmatch(bid):
        return None
    data = await optional_json(
        client.get(f"{_WEIBO}/ajax/statuses/longtext", params={"id": bid}, headers=_HEADERS), "weibo long text"
    )
    found = as_dict(as_dict(data).get("data"))
    return found if isinstance(found.get("longTextContent"), str) and found["longTextContent"].strip() else None


async def _comments(client: httpx.AsyncClient, mid: str, uid: str, count: int | None) -> list[dict] | None:
    """The hottest comments, as the post page asks for them; ``None`` when they could not be read."""
    if count == 0:
        return []
    params = {
        "is_reload": 1,
        "id": mid,
        "is_show_bulletin": 2,
        "is_mix": 0,
        "count": _MAX_COMMENTS,
        "uid": uid,
        "fetch_level": 0,
        "locale": "zh-CN",
    }
    data = as_dict(
        await optional_json(
            client.get(f"{_WEIBO}/ajax/statuses/buildComments", params=params, headers=_HEADERS), "weibo comments"
        )
    )
    found = data.get("data")
    if data.get("ok") != 1 or not isinstance(found, list):
        return None
    return [c for c in found if isinstance(c, dict)]


def format_weibo(status: dict, long_text: dict | None, original_long_text: dict | None, comments: list | None) -> str:
    """Facts and text of the post and its media, the post it reposts, then its hottest comments (``None``: they
    could not be read). Pictures are numbered as :func:`post` attaches them: the post's own, then the original's."""
    lines = [_facts(status)]
    if body := _body(status, long_text):
        lines += ["", body]
    lines += _media(status, 0)
    if original := as_dict(status.get("retweeted_status")):
        lines += ["", "转发的原微博：", _facts(original)]
        if body := _body(original, original_long_text):
            lines += ["", body]
        lines += _media(original, min(len(_pictures(status)), MAX_IMAGES))
    lines += ["", *_comment_lines(comments, as_count(status.get("comments_count")))]
    return "\n".join(lines)


def _facts(status: dict) -> str:
    user = as_dict(status.get("user"))
    facts = [f"作者 {as_text(user.get('screen_name')) or '未知'}"]
    if moment := _moment(status.get("created_at")):
        facts.append(cn_time(moment))
    if region := as_text(status.get("region_name")).strip():
        facts.append(region)  # "发布于 江苏"
    if source := _plain(as_text(status.get("source"))):
        facts.append(f"来自 {source}")
    strategy = as_dict(status.get("number_display_strategy"))
    for key, label in (("reposts_count", "转发"), ("comments_count", "评论"), ("attitudes_count", "赞")):
        if (n := as_count(status.get(key))) is not None:
            facts.append(f"{label} {_shown_count(n, strategy)}")
    return " · ".join(facts)


def _shown_count(n: int, strategy: dict) -> str:
    """The count as the site shows it: past a threshold it stores the threshold itself and shows "100万+"."""
    floor, shown = as_count(strategy.get("display_text_min_number")), as_text(strategy.get("display_text"))
    return shown if floor and shown and n >= floor else cn_count(n)


def _body(status: dict, long_text: dict | None) -> str:
    """The plain text of a post (the long text when there is one), each t.cn link followed by the title the site
    gives it."""
    if long_text is not None:
        text = long_text["longTextContent"]
    elif isinstance(raw := status.get("text_raw"), str):
        text = raw
    else:
        text = _plain(as_text(status.get("text")))
    titles: dict[str, str] = {}
    structs = [*as_list(status.get("url_struct")), *as_list(as_dict(long_text).get("url_struct"))]
    for struct in structs[:_MAX_LINKS]:
        link = as_dict(struct)
        short, title = as_text(link.get("short_url")), as_text(link.get("url_title")).strip()
        if short and title and title != "网页链接":
            titles.setdefault(short, title)
    text = _TCN_RE.sub(lambda m: f"{m[0]}（{titles[m[0]]}）" if m[0] in titles else m[0], text)
    return text.replace("\u200b", "").strip()


def _pictures(status: dict) -> list[str]:
    """The post's pictures in order, as https links to the size the site shows in a post."""
    infos = as_dict(status.get("pic_infos"))
    found = [infos.get(pic_id) for pic_id in as_list(status.get("pic_ids")) if isinstance(pic_id, str)]
    found += [
        as_dict(item).get("data")
        for item in as_list(as_dict(status.get("mix_media_info")).get("items"))
        if as_dict(item).get("type") == "pic"
    ]
    urls = []
    for info in found:
        if url := _https(as_dict(as_dict(info).get("large")).get("url")):
            urls.append(url)
    return list(dict.fromkeys(urls))


def _https(url: object) -> str:
    if isinstance(url, str) and url.startswith(("https://", "http://")) and len(url) <= _MAX_URL_CHARS:
        return "https://" + url.partition("://")[2]
    return ""


def _media(status: dict, attached_before: int) -> list[str]:
    """The lines on a post's pictures and videos; ``attached_before`` pictures of the read are already numbered."""
    lines = []
    pictures = len(as_list(status.get("pic_ids"))) or sum(
        as_dict(item).get("type") == "pic" for item in as_list(as_dict(status.get("mix_media_info")).get("items"))
    )
    if pictures:
        attached = min(len(_pictures(status)), MAX_IMAGES - attached_before)
        first, last = attached_before + 1, attached_before + attached
        if attached <= 0:
            lines.append(f"附图 {pictures} 张（没有附上，看不到图片内容）")
        else:
            which = "附在后面" if attached >= pictures else f"前 {attached} 张附在后面"
            numbers = f"图 {first}" if attached == 1 else f"图 {first} 到图 {last}"
            lines.append(f"附图 {pictures} 张，{which}（{numbers}）")
    videos = _videos(status)
    for n, video in enumerate(videos[:_MAX_VIDEOS], 1):
        lines.append(f"视频{f' {n}' if len(videos) > 1 else ''}：{_video(video)}")
    if len(videos) > _MAX_VIDEOS:
        lines.append(f"（共 {len(videos)} 个视频，只列出前 {_MAX_VIDEOS} 个）")
    if videos:
        lines.append(no_transcript("读不到微博视频的字幕"))
    return ["", *lines] if lines else []


def _videos(status: dict) -> list[dict]:
    """The video cards of a post: its page card, or the videos among its mixed media."""
    cards = [status.get("page_info")]
    cards += [as_dict(item).get("data") for item in as_list(as_dict(status.get("mix_media_info")).get("items"))]
    videos, seen = [], set()
    for card in cards:
        if not isinstance(card, dict) or card.get("object_type") != "video":
            continue
        if not isinstance(card.get("media_info"), dict):
            continue
        if key := as_text(card.get("object_id")):
            if key in seen:
                continue
            seen.add(key)
        videos.append(card)
    return videos


def _video(card: dict) -> str:
    media = card["media_info"]
    parts = [
        as_text(media.get("name")) or as_text(card.get("page_title")) or as_text(card.get("content1")) or "（无标题）"
    ]
    if seconds := _seconds(card):
        parts.append(f"时长 {fmt_duration(int(seconds))}")
    if views := as_text(media.get("online_users")):
        parts.append(views)  # "8万次观看"
    return " · ".join(parts)


def _seconds(card: dict) -> float | None:
    duration = card["media_info"].get("duration")
    valid = isinstance(duration, int | float) and not isinstance(duration, bool) and 0 < duration < MAX_COUNT
    return duration if valid else None


def _comment_lines(comments: list | None, count: int | None) -> list[str]:
    if comments is None or (not comments and count):
        return ["（评论没能读到）"]
    if not comments:
        return ["（还没有评论）"]
    shown = comments[:_MAX_COMMENTS]
    if count and count > len(shown):
        lines = [f"热门评论（共 {cn_count(count)} 条，按热度显示前 {len(shown)} 条）："]
    else:
        lines = [f"评论（{len(shown)} 条，按热度排序）："]
    for comment in shown:
        user = as_dict(comment.get("user"))
        meta = [source] if (source := as_text(comment.get("source")).strip()) else []  # "来自 北京"
        if likes := as_count(comment.get("like_counts")):
            meta.append(f"赞 {cn_count(likes)}")
        if replies := as_count(comment.get("total_number")):
            meta.append(f"{replies} 条回复")
        raw = comment.get("text_raw")
        text = " ".join((raw if isinstance(raw, str) else _plain(as_text(comment.get("text")))).split())
        who = as_text(user.get("screen_name")) or "微博用户"
        if meta:
            who += f"（{' · '.join(meta)}）"
        lines.append(f"- {who}：{text}")
    return lines


def _moment(stamp: object) -> datetime | None:
    """``created_at`` (``Tue Oct 13 11:03:45 +0800 2026``)."""
    if not isinstance(stamp, str) or len(stamp) > 64:
        return None
    try:
        return datetime.strptime(stamp, "%a %b %d %H:%M:%S %z %Y").astimezone(CN_TZ)
    except (ValueError, OverflowError):
        return None


def _plain(html: str) -> str:
    return unescape(_TAG_RE.sub("", html)).strip()


def _id(value: object) -> str:
    """A numeric id given as a string or a number; ``""`` when it is not one."""
    if isinstance(value, int) and not isinstance(value, bool) and 0 < value < 10**20:
        return str(value)
    return value if isinstance(value, str) and _MID_RE.fullmatch(value) else ""
