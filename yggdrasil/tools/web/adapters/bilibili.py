"""Bilibili: videos with their subtitles, articles, opus posts and dynamics from the public APIs, and b23.tv links."""

import asyncio
import re

import httpx

from yggdrasil.core.errors import ToolError
from yggdrasil.tools.post import Block, Count, Icon, Media, Post
from yggdrasil.tools.shapes import (
    as_count,
    as_dict,
    as_list,
    as_text,
    cn_count,
    cn_minute,
    cn_time,
    epoch,
    fmt_duration,
)
from yggdrasil.tools.web.adapters.common import (
    API_HEADERS,
    MAX_IMAGES,
    embedded_json,
    fragment_text,
    json_body,
    main_response,
    no_transcript,
    optional_json,
    parse_json,
    transcript,
)
from yggdrasil.tools.web.model import AdapterResult, Extracted

VIDEO_HOSTS = ("www.bilibili.com", "bilibili.com", "m.bilibili.com")
SHORT_LINK_HOSTS = ("b23.tv", "www.b23.tv", "bili2233.cn")
_BILI_VIDEO_RE = re.compile(r"/video/(BV[0-9A-Za-z]{10}|av\d+)", re.IGNORECASE)
_BILI_GONE_CODES = frozenset({-404, 62002, 62004, 62012})
_API = "https://api.bilibili.com"
_ARTICLE_PATH_RE = re.compile(r"/read/(?:cv|mobile/)(\d{1,18})/?", re.IGNORECASE)
_ARTICLE_ID_RE = re.compile(r"\d{1,18}")
# Dynamic ids (an opus post is a dynamic too) are 64-bit: up to 19 digits.
_POST_PATH_RE = re.compile(r"/(?:opus|dynamic)/(\d{1,19})/?")
_T_POST_PATH_RE = re.compile(r"/(\d{1,19})/?")
_DYNAMIC_ID_RE = re.compile(r"\d{1,19}")
# The dynamic APIs answer 4101105 for ids that do not exist, or that anonymous visitors may not see.
_POST_GONE_CODES = frozenset({-404, 4101105})
_POST_GONE = "B 站动态不存在、已删除或仅部分用户可见"
_ARTICLE_GONE = "B 站专栏文章不存在或已被删除"
# What Bilibili's not-found page says (an article or post page that has no post data).
_NOT_FOUND_MARK = "什么都没找到"
# ``htmlNewStyle`` turns old HTML articles into paragraphs too; ``sunflowerStyle`` gives headings their own paragraph
# type and list items their own paragraphs, as the page has them.
_OPUS_FEATURES = "htmlNewStyle,sunflowerStyle"
# Image and text posts answer with their text only in this style (as an opus summary).
_DYNAMIC_FEATURES = "itemOpusStyle"
_STATE_RE = re.compile(r"window\.__INITIAL_STATE__\s*=\s*")
_MAX_TAGS = 10
# Lists and quotes hold paragraphs of their own; deeper nesting than this is no real post.
_MAX_DEPTH = 8
_ARTICLE_COUNTS = (("阅读", "view"), ("点赞", "like"), ("投币", "coin"), ("收藏", "favorite"), ("评论", "reply"))
_POST_COUNTS = (("点赞", "like"), ("投币", "coin"), ("收藏", "favorite"), ("评论", "comment"), ("转发", "forward"))
# Rich text nodes that stand for a link: their text is a title or "网页链接", the link is in ``jump_url``.
_LINK_NODE_TYPES = frozenset(
    f"RICH_TEXT_NODE_TYPE_{kind}" for kind in ("WEB", "BV", "AV", "CV", "OGV_SEASON", "OGV_EP")
)
# Link cards in posts, and what a dynamic carries (``major``) or has attached (``additional``), by type suffix.
_ATTACHMENT_LABELS = {
    "ARCHIVE": "视频",
    "UGC": "视频",
    "UGC_SEASON": "合集",
    "ARTICLE": "专栏",
    "OPUS": "图文",
    "PGC": "剧集",
    "COURSES": "课程",
    "MUSIC": "音频",
    "LIVE": "直播",
    "VOTE": "投票",
    "RESERVE": "预约",
    "MATCH": "赛事",
    "GOODS": "商品",
    "UPOWER_LOTTERY": "充电抽奖",
}
_BACKTICKS_RE = re.compile(r"`+")
_CODE_LANG_RE = re.compile(r"[\w#+.-]{1,30}")


async def short_link(client: httpx.AsyncClient, url: httpx.URL) -> str | None:
    resp = await client.get(url, follow_redirects=False)
    location = resp.headers.get("location")
    if resp.is_redirect and location:
        return str(resp.url.join(location))
    return None


def short_link_key(url: httpx.URL) -> str | None:
    code = url.path.strip("/")
    return f"b23.tv/{code}" if code else None


async def page(client: httpx.AsyncClient, url: httpx.URL) -> AdapterResult:
    """A video, article, opus post or dynamic on bilibili.com and its www., m. and t. hosts; ``None`` for others."""
    if url.host.lower() == "t.bilibili.com":
        match = _T_POST_PATH_RE.fullmatch(url.path)
        return await _post(client, str(int(match.group(1)))) if match else None
    if match := _ARTICLE_PATH_RE.fullmatch(url.path):
        return await _article(client, str(int(match.group(1))))
    if url.path.lower() in ("/read/mobile", "/read/mobile/"):
        cvid = url.params.get("id", "")
        return await _article(client, str(int(cvid))) if _ARTICLE_ID_RE.fullmatch(cvid) else None
    if match := _POST_PATH_RE.fullmatch(url.path):
        return await _post(client, str(int(match.group(1))))
    return await video(client, url)


async def video(client: httpx.AsyncClient, url: httpx.URL) -> AdapterResult:
    match = _BILI_VIDEO_RE.search(url.path)
    data = await _view(client, match.group(1)) if match is not None else None
    if match is None or data is None:
        return None
    bvid = data.get("bvid") or match.group(1)
    p = url.params.get("p", "")
    part = int(p) if p.isdigit() and 0 < int(p) <= len(data.get("pages") or ()) else 1
    return Extracted(
        final_url=f"https://www.bilibili.com/video/{bvid}" + (f"?p={part}" if part > 1 else ""),
        title=str(data.get("title", "")),
        text=f"{format_bilibili_video(data)}\n\n{await _bilibili_subtitles(client, data, part)}",
        via="bilibili",
    )


def card_key(url: httpx.URL) -> str | None:
    match = _BILI_VIDEO_RE.search(url.path)
    return f"bilibili:{match.group(1)}" if match is not None else None


async def card(client: httpx.AsyncClient, url: httpx.URL) -> Post | None:
    match = _BILI_VIDEO_RE.search(url.path)
    data = await _view(client, match.group(1)) if match is not None else None
    return _card_post(data) if data is not None else None


def _card_post(data: dict) -> Post:
    owner, stat = as_dict(data.get("owner")), as_dict(data.get("stat"))
    desc = as_text(data.get("desc")).strip()
    section = as_text(data.get("tname")) or as_text(data.get("tname_v2"))
    counts: tuple[tuple[Icon, str, str], ...] = (
        ("plays", "播放", "view"),
        ("danmaku", "弹幕", "danmaku"),
        ("likes", "赞", "like"),
        ("coins", "投币", "coin"),
        ("favorites", "收藏", "favorite"),
        ("replies", "评论", "reply"),
    )
    cover = as_text(data.get("pic")).replace("http://", "https://", 1)
    when = epoch(data.get("pubdate"))
    return Post(
        site="bilibili",
        url=f"https://www.bilibili.com/video/{data.get('bvid')}",
        author=as_text(owner.get("name")) or "UP 主",
        avatar=as_text(owner.get("face")).replace("http://", "https://", 1),
        when=cn_minute(when) if when else "",
        facts=[section] if section else [],
        blocks=[Block("title", as_text(data.get("title"))), Block("text", "" if desc == "-" else desc)],
        media=[Media("video", cover, duration_s=data.get("duration"))],
        counts=[Count(icon, label, cn_count(stat[key])) for icon, label, key in counts if key in stat],
    )


async def _view(client: httpx.AsyncClient, vid: str) -> dict | None:
    """The view API's answer on a video (``BV...`` or ``av...``)."""
    params = {"bvid": vid} if vid[:2].upper() == "BV" else {"aid": vid[2:]}
    code, data = _answer(await client.get(f"{_API}/x/web-interface/view", params=params, headers=API_HEADERS))
    if code in _BILI_GONE_CODES:
        raise ToolError("B 站视频不存在、已删除或需要登录才能看")
    # Not a video under risk control etc.; the generic path may still get something.
    return data if code == 0 and isinstance(data, dict) else None


async def _bilibili_subtitles(client: httpx.AsyncClient, data: dict, part: int) -> str:
    """Subtitles of part ``part`` as a transcript, or a note saying why there are none.

    The player APIs hide subtitles from anonymous visitors (``need_login_subtitle``); the danmaku view API still
    lists them with their URLs, AI-generated ones included.
    """
    parts = data.get("pages") or []
    cid = parts[part - 1].get("cid") if 0 < part <= len(parts) else data.get("cid")
    view = await optional_json(
        client.get(f"{_API}/x/v2/dm/view", params={"type": 1, "oid": cid, "pid": data.get("aid")}, headers=API_HEADERS),
        "bilibili subtitle list",
    )
    if not isinstance(view, dict) or view.get("code") != 0:
        return no_transcript("字幕读取失败")
    subtitle = (view.get("data") or {}).get("subtitle") or {}
    tracks = [t for t in subtitle.get("subtitles") or [] if isinstance(t, dict) and t.get("subtitle_url")]
    if not tracks:
        listed = (data.get("subtitle") or {}).get("list")
        return no_transcript("这个视频有字幕，但 B 站要求登录才能读取" if listed else "这个视频没有字幕")
    track = min(tracks, key=_bilibili_track_rank)
    src = str(track["subtitle_url"])
    src = f"https:{src}" if src.startswith("//") else src.replace("http://", "https://", 1)
    body = await optional_json(client.get(src, headers=API_HEADERS), "bilibili subtitles")
    cues = as_dict(body).get("body")
    text = transcript(
        (float(c.get("from") or 0), str(c.get("content") or "")) for c in cues or () if isinstance(c, dict)
    )
    if not text:
        return no_transcript("字幕读取失败")
    label = str(track.get("lan_doc") or track.get("lan") or "")
    return f"字幕（{f'P{part} · ' if len(parts) > 1 else ''}{label}）：\n\n{text}"


def _bilibili_track_rank(track: dict) -> tuple[bool, bool, bool]:
    """Uploaded subtitles before AI ones, AI transcriptions before AI translations, then Chinese first."""
    lang = str(track.get("lan", "")).removeprefix("ai-")
    return track.get("type") != 0, track.get("ai_type") != 0, not lang.startswith("zh")


def format_bilibili_video(data: dict) -> str:
    owner = data.get("owner") or {}
    stat = data.get("stat") or {}
    lines = [f"UP主：{owner.get('name', '未知')}"]
    if when := epoch(data.get("pubdate")):
        lines.append(f"发布时间：{cn_time(when)}")
    if duration := data.get("duration"):
        lines.append(f"时长：{fmt_duration(int(duration))}")
    if tname := data.get("tname") or data.get("tname_v2"):
        lines.append(f"分区：{tname}")
    counters = (
        ("播放", "view"),
        ("弹幕", "danmaku"),
        ("点赞", "like"),
        ("投币", "coin"),
        ("收藏", "favorite"),
        ("分享", "share"),
        ("评论", "reply"),
    )
    lines.append("数据：" + " · ".join(f"{label} {cn_count(stat[key])}" for label, key in counters if key in stat))
    desc = str(data.get("desc") or "").strip()
    if desc and desc != "-":
        lines += ["", "简介：", desc]
    parts = data.get("pages") or []
    if len(parts) > 1:
        lines += ["", f"分P（共 {len(parts)} 个）："]
        lines += [
            f"P{p.get('page', i)} {p.get('part', '')}（{fmt_duration(int(p.get('duration', 0)))}）"
            for i, p in enumerate(parts[:50], 1)
        ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- articles, opus posts and dynamics


async def _article(client: httpx.AsyncClient, cvid: str) -> AdapterResult:
    """An article from the article API, or from its page when the API is rate limited (new-editor articles redirect
    to their opus page, which carries the post as data; older ones are a script shell)."""
    link = f"https://www.bilibili.com/read/cv{cvid}"
    resp = await main_response(
        client.get(f"{_API}/x/article/view", params={"id": cvid}, headers=API_HEADERS), "bilibili article"
    )
    code, data = _answer(resp)
    if code == -404 or (code == 0 and not data):  # "啥都木有", or an answer with nothing in it
        raise ToolError(_ARTICLE_GONE)
    if code != 0 or not isinstance(data, dict):
        return await _opus_page(client, link, _ARTICLE_GONE)
    # fragment_text converts remote HTML, slowly for hostile lists: off the event loop.
    title, text, images = await asyncio.to_thread(format_bilibili_article, data, link)
    return Extracted(link, title, text, "bilibili", images=images)


async def _post(client: httpx.AsyncClient, dyn_id: str) -> AdapterResult:
    """An opus post (image post, text post or article) from the opus API; other dynamics (reposts, videos, live
    rooms) from the dynamic API, which also stands in when the opus API is risk controlled; the opus page when both
    are."""
    opus_link = f"https://www.bilibili.com/opus/{dyn_id}"
    resp = await main_response(
        client.get(
            f"{_API}/x/polymer/web-dynamic/v1/opus/detail",
            params={"id": dyn_id, "features": _OPUS_FEATURES},
            headers=API_HEADERS,
        ),
        "bilibili opus",
    )
    code, data = _answer(resp)
    if code in _POST_GONE_CODES:
        raise ToolError(_POST_GONE)
    if code == 0 and isinstance(data, dict):
        if (item := _opus_item(data.get("item"))) is not None:
            return _opus_result(item, opus_link)
        fallback = as_dict(data.get("fallback"))
        if fallback.get("type") == 2 and _ARTICLE_ID_RE.fullmatch(cvid := str(fallback.get("id"))):
            return await _article(client, str(int(cvid)))
    resp = await main_response(
        client.get(
            f"{_API}/x/polymer/web-dynamic/v1/detail",
            params={"id": dyn_id, "features": _DYNAMIC_FEATURES},
            headers=API_HEADERS,
        ),
        "bilibili dynamic",
    )
    dynamic_code, dynamic_data = _answer(resp)
    if dynamic_code in _POST_GONE_CODES:
        raise ToolError(_POST_GONE)
    item = as_dict(dynamic_data).get("item") if dynamic_code == 0 else None
    if isinstance(item, dict):
        basic = as_dict(item.get("basic"))
        if item.get("type") == "DYNAMIC_TYPE_ARTICLE" and _ARTICLE_ID_RE.fullmatch(
            cvid := as_text(basic.get("rid_str"))
        ):
            return await _article(client, str(int(cvid)))  # the dynamic has only the start of the article
        link = f"https://t.bilibili.com/{dyn_id}"
        title, text, images = format_bilibili_dynamic(item, link)
        return Extracted(link, title, text, "bilibili", images=images)
    if code == 0:
        return None  # no opus post, says the opus API: its page redirects to the dynamic page, a script shell
    return await _opus_page(client, opus_link, _POST_GONE)


async def _opus_page(client: httpx.AsyncClient, link: str, gone: str) -> AdapterResult:
    """An opus post from the data in its page, read with the browser user agent (honest clients get a captcha);
    :class:`ToolError` ``gone`` when the page is Bilibili's not-found page."""
    resp = await main_response(client.get(link), "bilibili opus page")
    if resp is not None and resp.status_code == 404:
        raise ToolError(gone)
    if resp is None or resp.status_code != 200:
        return None
    state = await asyncio.to_thread(embedded_json, resp.text, _STATE_RE)
    if (item := _opus_item(as_dict(state).get("detail"))) is not None:
        return _opus_result(item, link)
    if _NOT_FOUND_MARK in resp.text:
        raise ToolError(gone)
    return None


def _answer(resp: httpx.Response | None) -> tuple[int | None, object]:
    """``code`` and ``data`` of an API answer; no code when there is no answer (network error, a 412 page)."""
    payload = as_dict(json_body(resp, any_status=True))
    code = payload.get("code")
    return (code if isinstance(code, int) and not isinstance(code, bool) else None), payload.get("data")


def _opus_item(item: object) -> dict | None:
    return item if isinstance(item, dict) and isinstance(item.get("modules"), list) else None


def _opus_result(item: dict, link: str) -> Extracted:
    title, text, images = format_bilibili_opus(item, link)
    return Extracted(link, title, text, "bilibili", images=images)


def format_bilibili_article(data: dict, link: str) -> tuple[str, str, list[str]]:
    """Title, text and images of an article from the article API's ``data``."""
    title = as_text(data.get("title")).strip()
    stats = as_dict(data.get("stats"))
    facts = [f"作者 {as_text(as_dict(data.get('author')).get('name')).strip() or '未知'}"]
    if when := epoch(data.get("publish_time")):
        facts.append(cn_time(when))
    facts += [f"{label} {cn_count(n)}" for label, key in _ARTICLE_COUNTS if (n := as_count(stats.get(key))) is not None]
    lines = [title or "（无标题）", " · ".join(facts)]
    if categories := [n for c in as_list(data.get("categories")) if (n := as_text(as_dict(c).get("name")).strip())]:
        lines.append(f"分类：{' / '.join(categories[:3])}")
    if tags := [n for t in as_list(data.get("tags")) if (n := as_text(as_dict(t).get("name")).strip())]:
        lines.append(_tags_line(tags))
    if collection := as_text(as_dict(data.get("list")).get("name")).strip():
        lines.append(f"文集：{collection}")
    lines.append(f"链接：{link}")
    images: list[str] = []
    body = _editor_body(as_list(as_dict(as_dict(data.get("opus")).get("content")).get("paragraphs")), images)
    if not body:
        content = as_text(data.get("content")).strip()
        body = fragment_text(content) if content.startswith("<") else content
    if body:
        lines += ["", body]
    covers = [url for raw in as_list(data.get("image_urls")) if (url := _image(raw))]
    return title or "B 站专栏", "\n".join(lines), (images or covers)[:MAX_IMAGES]


def format_bilibili_opus(item: dict, link: str) -> tuple[str, str, list[str]]:
    """Title, text and images of an opus post: the opus API's ``item``, or the ``detail`` in its page."""
    parts: dict[str, dict] = {}  # module_title, module_author, module_content, ...: the first of each
    for module in item["modules"]:
        for key, value in as_dict(module).items():
            if isinstance(value, dict):
                parts.setdefault(key, value)
    author = parts.get("module_author", {})
    name = as_text(author.get("name")).strip() or "未知"
    title = as_text(parts.get("module_title", {}).get("text")).strip() or f"{name}的动态"
    facts = [f"作者 {name}"]
    if when := epoch(author.get("pub_ts")):
        facts.append(cn_time(when))
    lines = [title, " · ".join(facts + _stat_counts(parts.get("module_stat", {})))]
    if topic := as_text(parts.get("module_topic", {}).get("name")).strip():
        lines.append(f"话题：{topic}")
    if collection := as_text(parts.get("module_collection", {}).get("name")).strip():
        lines.append(f"文集：{collection}")
    if tags := [
        t
        for i in as_list(parts.get("module_extend", {}).get("items"))
        if (t := as_text(as_dict(i).get("text")).strip())
    ]:
        lines.append(_tags_line(tags))
    lines.append(f"链接：{link}")
    images: list[str] = []
    if body := _opus_body(as_list(parts.get("module_content", {}).get("paragraphs")), images):
        lines += ["", body]
    if hint := " ".join(as_text(parts.get("module_blocked", {}).get("hint_message")).split()):
        lines += ["", f"（正文不公开：{hint}）"]
    if not images:  # the cover of an article
        album = as_dict(as_dict(parts.get("module_top", {}).get("display")).get("album"))
        _pics(album.get("pics"), images)
    return title, "\n".join(lines), images


def _tags_line(tags: list[str]) -> str:
    more = f"（共 {len(tags)} 个，只列出前 {_MAX_TAGS} 个）" if len(tags) > _MAX_TAGS else ""
    return f"标签：{'、'.join(tags[:_MAX_TAGS])}{more}"


def format_bilibili_dynamic(item: dict, link: str) -> tuple[str, str, list[str]]:
    """Title, text and images of a dynamic from the dynamic API: its text and what it carries, and for a repost the
    original dynamic."""
    modules = as_dict(item.get("modules"))
    author = as_dict(modules.get("module_author"))
    name = as_text(author.get("name")).strip() or "未知"
    orig = item.get("orig") if item.get("type") == "DYNAMIC_TYPE_FORWARD" else None
    title = f"{name}{'转发' if isinstance(orig, dict) else ''}的动态"
    facts = [f"作者 {name}"]
    if when := epoch(author.get("pub_ts")):
        facts.append(cn_time(when))
    lines = [title, " · ".join(facts + _stat_counts(as_dict(modules.get("module_stat"))))]
    dynamic = as_dict(modules.get("module_dynamic"))
    if topic := as_text(as_dict(dynamic.get("topic")).get("name")).strip():
        lines.append(f"话题：{topic}")
    lines.append(f"链接：{link}")
    images: list[str] = []
    if body := _dynamic_body(dynamic, images):
        lines += ["", body]
    if isinstance(orig, dict):
        orig_modules = as_dict(orig.get("modules"))
        orig_author = as_dict(orig_modules.get("module_author"))
        lines += ["", "转发的原动态："]
        if orig_name := as_text(orig_author.get("name")).strip():
            when = epoch(orig_author.get("pub_ts"))
            lines.append(" · ".join([f"作者 {orig_name}", *([cn_time(when)] if when else [])]))
        if _DYNAMIC_ID_RE.fullmatch(orig_id := as_text(orig.get("id_str"))):
            lines.append(f"链接：https://t.bilibili.com/{orig_id}")
        lines += ["", _dynamic_body(as_dict(orig_modules.get("module_dynamic")), images) or "（原动态没有文字）"]
    return title, "\n".join(lines), images


def _dynamic_body(dynamic: dict, images: list[str]) -> str:
    """A dynamic's text, then what it carries (images, a video, an article) and what it has attached."""
    blocks = [text] if (text := _rich_text(as_dict(dynamic.get("desc"))).strip()) else []
    if major := _major(as_dict(dynamic.get("major")), images):
        blocks.append(major)
    additional = as_dict(dynamic.get("additional"))
    if kind := as_text(additional.get("type")).removeprefix("ADDITIONAL_TYPE_"):
        if card := _card(_ATTACHMENT_LABELS.get(kind, "附件"), as_dict(additional.get(kind.lower()))):
            blocks.append(card)
    return "\n\n".join(blocks)


def _major(major: dict, images: list[str]) -> str:
    kind = as_text(major.get("type")).removeprefix("MAJOR_TYPE_")
    inner = as_dict(major.get(kind.lower()))
    if kind == "OPUS":
        title = as_text(inner.get("title")).replace("\u200b", "").strip()
        blocks = [f"**{title}**"] if title else []
        summary = as_dict(inner.get("summary"))
        if text := _rich_text(summary).strip():
            blocks.append(text)
        if summary.get("has_more") is True and (url := _link(inner.get("jump_url"))):
            blocks.append(f"（以上只是开头，全文：{url}）")
        if pics := _pics(inner.get("pics"), images):
            blocks.append(pics)
        return "\n\n".join(blocks)
    if kind == "DRAW":
        return _pics(inner.get("items"), images, key="src")
    if kind in ("NONE", "BLOCKED"):  # the original was deleted; paid content
        note = " ".join((as_text(inner.get("tips")) or as_text(inner.get("hint_message"))).split())
        return f"（{note or '内容不可见'}）"
    if kind == "LIVE_RCMD":  # a live room, as a JSON string
        live = as_dict(as_dict(parse_json(as_text(inner.get("content")))).get("live_play_info"))
        return _card("直播", {"title": live.get("title"), "jump_url": live.get("link")})
    return _card(_ATTACHMENT_LABELS.get(kind, "附件"), inner, detail=True) if kind else ""


def _card(label: str, card: dict, *, detail: bool = False) -> str:
    """A video, article, live room or other card as its title and link (and its description, for ``detail``)."""
    title = next((t for key in ("title", "desc", "text", "name") if (t := as_text(card.get(key)).strip())), "")
    url = _link(card.get("jump_url"))
    if not title and not url:
        return ""
    lines = [f"{label}：{title or '（无标题）'}"]
    if duration := as_text(card.get("duration_text")).strip():
        lines[0] += f"（{duration}）"
    if url:
        lines.append(f"链接：{url}")
    if detail and (desc := as_text(card.get("desc")).strip()) and desc != title:
        lines.append(f"简介：{desc}")
    return "\n".join(lines)


def _opus_body(paragraphs: list, images: list[str], depth: int = 0) -> str:
    """Markdown of the opus API's paragraphs; their images go to ``images``."""
    if depth > _MAX_DEPTH:
        return ""
    blocks = [
        block for para in paragraphs if isinstance(para, dict) and (block := _opus_paragraph(para, images, depth))
    ]
    return "\n\n".join(blocks)


def _opus_paragraph(para: dict, images: list[str], depth: int) -> str:
    kind = para.get("para_type")
    nodes = as_dict(para.get("text")).get("nodes")
    if kind == 2:
        return _pics(as_dict(para.get("pic")).get("pics"), images)
    if kind == 3:
        return "---"
    if kind == 4:
        children = as_dict(para.get("blockquote")).get("children")
        return _quote(_opus_body(children, images, depth + 1) if isinstance(children, list) else _nodes(nodes).strip())
    if kind == 5:
        return _opus_list(as_dict(para.get("list")), images, depth)
    if kind == 6:
        card = as_dict(as_dict(para.get("link_card")).get("card"))
        card_kind = as_text(card.get("type")).removeprefix("LINK_CARD_TYPE_")
        label = _ATTACHMENT_LABELS.get(card_kind, "卡片")
        return _card(label, as_dict(card.get(card_kind.lower()))) if card_kind else ""
    if kind == 7:
        return _code(as_dict(para.get("code")))
    if kind == 8:
        heading = as_dict(para.get("heading"))
        return _heading(heading.get("level"), _nodes(heading.get("nodes"), bold=False))
    return _paragraph_text(nodes)


def _opus_list(spec: dict, images: list[str], depth: int) -> str:
    ordered = spec.get("style") == 1
    lines = []
    for entry in as_list(spec.get("children") if "children" in spec else spec.get("items")):
        entry = as_dict(entry)
        children = entry.get("children")
        content = _opus_body(children, images, depth + 1) if isinstance(children, list) else _nodes(entry.get("nodes"))
        if content.strip():
            lines.append(_list_item(entry.get("level"), entry.get("order") if ordered else None, content.strip()))
    return "\n".join(lines)


def _editor_body(paragraphs: list, images: list[str]) -> str:
    """Markdown of the article API's paragraphs, in the article editor's format: unlike the opus API's, with other
    type numbers and one paragraph per list item or quoted line."""
    blocks: list[tuple[str, str]] = []  # (list / quote / "", markdown)
    for para in paragraphs:
        if not isinstance(para, dict):
            continue
        kind, group = para.get("para_type"), ""
        fmt = as_dict(para.get("format"))
        text = _paragraph_text(as_dict(para.get("text")).get("nodes"))
        if kind == 2:
            block = _pics(as_dict(para.get("pic")).get("pics"), images)
        elif kind == 4:
            group, block = "quote", _quote(text.strip())
        elif kind == 6:
            spec = as_dict(fmt.get("list_format"))
            order = spec.get("order") if spec.get("theme") != "dot" else None
            group, block = "list", _list_item(spec.get("level"), order, text.strip()) if text.strip() else ""
        elif kind == 8:
            block = _code(as_dict(para.get("code")))
        elif kind == 9:
            block = _heading(fmt.get("heading_type"), _nodes(as_dict(para.get("text")).get("nodes"), bold=False))
        else:
            block = text
        if block:
            blocks.append((group, block))
    runs: list[tuple[str, list[str]]] = []  # list items or quoted lines in a row; += on a growing run is quadratic
    for group, block in blocks:
        if group and runs and runs[-1][0] == group:
            runs[-1][1].append(block)
        else:
            runs.append((group, [block]))
    return "\n\n".join(("\n" if group == "list" else "\n>\n").join(run) for group, run in runs)


def _paragraph_text(nodes: object) -> str:
    # Leading spaces stay: code pasted as plain paragraphs keeps its indentation.
    return _nodes(nodes).rstrip().lstrip("\n")


def _nodes(nodes: object, *, bold: bool = True) -> str:
    """Text of a paragraph's nodes: words, rich text (mentions, emoji, links), formulas and the editor's links."""
    parts = []
    for node in as_list(nodes):
        node = as_dict(node)
        if isinstance(word := node.get("word"), dict):
            parts.append(_word(word, bold))
        elif isinstance(rich := node.get("rich"), dict):
            parts.append(_rich(rich))
        elif isinstance(formula := node.get("formula"), dict):
            if latex := as_text(formula.get("latex_content")).strip():
                parts.append(f"${latex}$")
        elif isinstance(link := node.get("link"), dict):
            parts.append(as_text(link.get("show_text")))
    return "".join(parts)


def _word(word: dict, bold: bool) -> str:
    words = as_text(word.get("words"))
    core = words.strip()
    if not bold or as_dict(word.get("style")).get("bold") is not True or not core or "\n" in core:
        return words
    lead, trail = words[: len(words) - len(words.lstrip())], words[len(words.rstrip()) :]
    return f"{lead}**{core}**{trail}"


def _rich_text(rich: dict) -> str:
    """A dynamic's text (``desc``, an opus ``summary``) from its rich text nodes."""
    nodes = rich.get("rich_text_nodes")
    if isinstance(nodes, list) and nodes:
        return "".join(_rich(as_dict(node)) for node in nodes)
    return as_text(rich.get("text"))


def _rich(node: dict) -> str:
    text = as_text(node.get("text")) or as_text(node.get("orig_text"))
    kind = node.get("type")
    if isinstance(kind, str) and kind in _LINK_NODE_TYPES and text.strip() and (url := _link(node.get("jump_url"))):
        return f"[{text.strip()}]({url})"
    return text


def _pics(pics: object, images: list[str], key: str = "url") -> str:
    """A marker for a group of pictures; their URLs go to ``images`` while it has room."""
    urls = [url for pic in as_list(pics) if (url := _image(as_dict(pic).get(key)))]
    images.extend(urls[: max(0, MAX_IMAGES - len(images))])
    return "" if not urls else "[图片]" if len(urls) == 1 else f"[图片 ×{len(urls)}]"


def _quote(text: str) -> str:
    return "\n".join(f"> {line}" if line.strip() else ">" for line in text.splitlines())


def _list_item(level: object, order: object, content: str) -> str:
    indent = "  " * min(level - 1, 5) if isinstance(level, int) and level > 1 else ""
    marker = f"{order}." if as_count(order) is not None else "-"
    return f"{indent}{marker} " + content.replace("\n", "\n" + indent + " " * (len(marker) + 1))


def _heading(level: object, text: str) -> str:
    text = " ".join(text.split())
    size = level if isinstance(level, int) and not isinstance(level, bool) and 1 <= level <= 6 else 2
    return f"{'#' * size} {text}" if text else ""


def _code(code: dict) -> str:
    content = as_text(code.get("content")).strip("\n")
    if not content.strip():
        return ""
    lang = as_text(code.get("lang")).removeprefix("language-")
    fence = "`" * max(3, max((len(run) for run in _BACKTICKS_RE.findall(content)), default=0) + 1)
    return f"{fence}{lang if _CODE_LANG_RE.fullmatch(lang) else ''}\n{content}\n{fence}"


def _stat_counts(stat: dict) -> list[str]:
    """Likes, coins, favourites, comments and reposts of a post, those it shows."""
    facts = []
    for label, key in _POST_COUNTS:
        entry = as_dict(stat.get(key))
        if entry.get("hidden") is not True and (n := as_count(entry.get("count"))) is not None:
            facts.append(f"{label} {cn_count(n)}")
    return facts


def _link(value: object) -> str:
    link = as_text(value).strip()
    if link.startswith("//"):
        link = f"https:{link}"
    return link if link.startswith(("https://", "http://")) else ""


def _image(value: object) -> str:
    url = _link(value)
    return f"https://{url.removeprefix('http://')}" if url.startswith("http://") else url
