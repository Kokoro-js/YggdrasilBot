"""Douyin: a video's or picture post's caption, numbers and pictures from the data its share page embeds."""

import asyncio
import re

import httpx

from yggdrasil.core.errors import ToolError
from yggdrasil.tools.shapes import (
    MAX_COUNT,
    as_count,
    as_dict,
    as_list,
    as_text,
    cn_count,
    cn_time,
    epoch,
    fmt_duration,
)
from yggdrasil.tools.web.adapters.common import (
    IPHONE_HEADERS,
    MAX_IMAGES,
    attached_pictures,
    embedded_json,
    main_response,
)
from yggdrasil.tools.web.model import MAX_HTML_BYTES, AdapterResult, Extracted

HOSTS = ("www.iesdouyin.com", "www.douyin.com", "m.douyin.com")
SHORT_LINK_HOSTS = ("v.douyin.com",)
_SHORT_PATH_RE = re.compile(r"^/[0-9A-Za-z_-]{1,32}/?$")
_SHARE_PATH_RE = re.compile(r"^/share/(video|note|slides)/(\d{1,20})/?$")
_ITEM_PATH_RE = re.compile(r"^/(?:share/(video|note|slides)|(video|note))/(\d{1,20})/?$")
# A visitor without the site's anonymous ``ttwid`` cookie gets the page without the post; one of its first answers
# sets the cookie, and the next one carries the post.
_PAGE_TRIES = 3
_ROUTER_DATA_RE = re.compile(r"window\._ROUTER_DATA\s*=\s*(?=\{)")
_COUNTS = (("点赞", "digg_count"), ("评论", "comment_count"), ("收藏", "collect_count"), ("分享", "share_count"))
_MAX_REASON_CHARS = 100
_SITE_DOMAINS = ("douyin.com", "iesdouyin.com")


async def short_link(client: httpx.AsyncClient, url: httpx.URL) -> AdapterResult:
    """The share page a v.douyin.com link redirects to, without the sharer's tracking query."""
    if not _SHORT_PATH_RE.match(url.path):
        return None
    resp = await main_response(client.get(url, follow_redirects=False), "douyin short link")
    if resp is None or not resp.is_redirect or not (location := resp.headers.get("location")):
        return None
    target = resp.url.join(location)
    if target.host in ("www.douyin.com", "douyin.com") and target.path in ("", "/"):
        # Douyin sends short links that lead nowhere (expired, mistyped, or to a removed post) to its home page.
        raise ToolError("这个抖音短链接已经失效（抖音把它跳到了首页）：可能过期了、复制错了，或者作品已被删除")
    host = target.host.lower()
    on_site = any(host == domain or host.endswith(f".{domain}") for domain in _SITE_DOMAINS)
    match = _SHARE_PATH_RE.match(target.path) if on_site else None
    if match is None:
        return str(target)  # a user page, a live room, another site: the generic path reads it
    return f"https://www.iesdouyin.com/share/{match.group(1)}/{match.group(2)}/"


async def video(client: httpx.AsyncClient, url: httpx.URL) -> AdapterResult:
    """A video or picture post from the data its share page embeds; ``None`` for other pages."""
    match = _ITEM_PATH_RE.match(url.path)
    if match is None:
        return None
    kind, item_id = match.group(1) or match.group(2), match.group(3)
    share = f"https://www.iesdouyin.com/share/{kind}/{item_id}/"
    info = None
    for _ in range(_PAGE_TRIES):
        # The share page is the mobile one: it renders the post's data into the page for phones.
        resp = await main_response(client.get(share, headers=IPHONE_HEADERS), "douyin share page")
        if resp is None or resp.status_code != 200 or len(resp.content) > MAX_HTML_BYTES:
            return None
        data = await asyncio.to_thread(embedded_json, resp.text, _ROUTER_DATA_RE)
        if data is None:
            return None  # a captcha or challenge page
        if (info := video_info(data)) is not None:
            break
    if info is None:
        return None
    items = [item for item in as_list(info.get("item_list")) if isinstance(item, dict)]
    if not items:
        if (reason := _filtered(info)) is not None:
            raise ToolError(reason)
        return None
    item = items[0]
    author = as_text(as_dict(item.get("author")).get("nickname")).strip() or "未知作者"
    pictures = as_list(item.get("images"))
    return Extracted(
        f"https://www.douyin.com/{'note' if pictures else 'video'}/{item_id}",
        f"{author} 的抖音{'图文' if pictures else '视频'}",
        format_douyin(item),
        "douyin",
        images=_images(item)[:MAX_IMAGES],
    )


def video_info(data: object) -> dict | None:
    """The post's answer in the router data. Its loader is named after the page (``video_(id)/page``,
    ``note_(id)/page``, ...), and a page served without the post has no answer in it."""
    for loader in as_dict(as_dict(data).get("loaderData")).values():
        if isinstance(info := as_dict(loader).get("videoInfoRes"), dict):
            return info
    return None


def _filtered(info: dict) -> str | None:
    """Why the post is not shown (deleted, private, under review), when the answer says so."""
    for entry in as_list(info.get("filter_list")):
        entry = as_dict(entry)
        reason = as_text(entry.get("notice")).strip() or as_text(entry.get("detail_msg")).strip()
        if reason:
            return f"这个抖音作品看不了：{reason[:_MAX_REASON_CHARS]}"
        if entry:
            return "这个抖音作品已被删除或不公开"
    return None


def format_douyin(item: dict) -> str:
    """Facts, caption and music of a post, then what could not be read."""
    pictures = as_list(item.get("images"))
    facts = [f"作者 {as_text(as_dict(item.get('author')).get('nickname')).strip() or '未知'}"]
    if when := epoch(item.get("create_time")):
        facts.append(cn_time(when))
    if not pictures and (seconds := _seconds(as_dict(item.get("video")).get("duration"))):
        facts.append(f"时长 {fmt_duration(seconds)}")
    stats = as_dict(item.get("statistics"))
    facts += [f"{label} {cn_count(n)}" for label, key in _COUNTS if (n := as_count(stats.get(key))) is not None]
    lines = [" · ".join(facts), "", as_text(item.get("desc")).strip() or "（没有文字说明）", ""]
    if warning := as_text(as_dict(item.get("risk_infos")).get("content")).strip():
        lines.append(f"（{warning}）")
    music = as_dict(item.get("music"))
    if song := as_text(music.get("title")).strip():
        singer = as_text(music.get("author")).strip()
        lines.append(f"背景音乐：{song}" + (f" - {singer}" if singer and singer not in song else ""))
    attached = min(len(_images(item)), MAX_IMAGES)
    if pictures:
        lines.append(f"图文作品，图片 {len(pictures)} 张{attached_pictures(len(pictures), attached)}")
        lines.append("只读到了文字说明和数据，评论没有读到。")
    else:
        if attached:
            lines.append("视频封面附在后面（图 1）。")
        lines.append("只读到了文字说明和数据：看不到视频画面，也听不到视频里说了什么，评论也没有读到。")
    return "\n".join(lines)


def _images(item: dict) -> list[str]:
    """A picture post's pictures, or a video's cover."""
    pictures = as_list(item.get("images"))
    sources = pictures or [as_dict(item.get("video")).get("cover")]
    return [url for source in sources if (url := _image(source))]


def _image(source: object) -> str:
    """One HTTPS address of an image, a JPEG one when there is one."""
    urls = [u for u in as_list(as_dict(source).get("url_list")) if isinstance(u, str) and u.startswith("https://")]
    urls = [u for u in urls if len(u) <= 2048]
    return next((u for u in urls if ".jpeg?" in u or ".jpg?" in u), urls[0] if urls else "")


def _seconds(milliseconds: object) -> int:
    if isinstance(milliseconds, bool) or not isinstance(milliseconds, int | float):
        return 0
    return round(milliseconds / 1000) if 0 < milliseconds < MAX_COUNT else 0
