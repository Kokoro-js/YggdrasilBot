"""Xiaohongshu (rednote): a note's text, numbers and pictures from the state its page embeds, and xhslink links."""

import asyncio
import re
import string

import httpx
from curl_cffi.requests.exceptions import RequestException as CurlRequestError

from yggdrasil.core.errors import ToolError
from yggdrasil.core.log import LOGGER
from yggdrasil.tools.docs import decode_html
from yggdrasil.tools.post import Block, Count, Icon, Media, Post
from yggdrasil.tools.shapes import (
    MAX_COUNT,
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
from yggdrasil.tools.ssrf import impersonated_stream
from yggdrasil.tools.web.adapters.common import MAX_IMAGES, attached_pictures, main_response, parse_json
from yggdrasil.tools.web.model import MAX_HTML_BYTES, AdapterResult, Extracted, Unreadable, read_capped

HOSTS = ("www.xiaohongshu.com", "xiaohongshu.com", "www.rednote.com", "rednote.com")
SHORT_LINK_HOSTS = ("xhslink.com", "xhslink.cn")
_NOTE_PATH_RE = re.compile(r"^/(?:discovery/item|explore)/([0-9a-f]{24})/?$")
_SHORT_PATH_RE = re.compile(r"^/(?:[a-z]/)?[0-9A-Za-z]{1,32}/?$")
_ACCEPT_LANGUAGE = "zh-CN,zh;q=0.9,en;q=0.8"
_STATE_RE = re.compile(r"window\.__INITIAL_STATE__\s*=\s*(?=\{)")
# The state is a JavaScript object literal: JSON plus bare ``undefined`` and ``new Set([...])``. One token per match:
# a string (to its closing quote, or to the end when there is none: never a failed match, so linear), a constructor
# call's head, a word, a bracket, or a run of anything else.
_JS_TOKEN_RE = re.compile(
    r'"(?:[^"\\]+|\\[\s\S]?)*"?|new [A-Z][A-Za-z]{0,20}\(|[A-Za-z_$][\w$]*|[{\[]|[}\]]|[^"{}\[\]A-Za-z_$]+'
)
_WORD_START = frozenset(string.ascii_letters + "_$")
# Topics in a description: ``#旅行[话题]#``.
_TOPIC_RE = re.compile(r"#([^#\[\]\n]{1,64})\[[^#\[\]\n]{1,8}\]#")
# Counts come as display strings: "1,483", "1.2万", "10万+".
_COUNT_RE = re.compile(r"\d[\d,.]{0,12}[万亿wWkK]?\+?")
_COUNTS = (("点赞", "likedCount"), ("收藏", "collectedCount"), ("评论", "commentCount"), ("分享", "shareCount"))
_MAX_TAGS = 20
_MAX_TITLE_CHARS = 60
_MAX_REFUSAL_CHARS = 100
_REFUSAL_HINT = (
    "可能是笔记已删除、设为私密或受限，也可能是链接里没有分享令牌（xsec_token）："
    "只有从小红书 App 的分享按钮复制的完整链接，未登录的访客才能打开"
)


async def short_link(client: httpx.AsyncClient, url: httpx.URL) -> str | None:
    """The note an xhslink.com link points to, with its query: the ``xsec_token`` in it opens the note's page."""
    if not _SHORT_PATH_RE.match(url.path):
        return None
    resp = await main_response(client.get(url, follow_redirects=False), "xiaohongshu short link")
    if resp is None or not resp.is_redirect or not (location := resp.headers.get("location")):
        return None
    return str(resp.url.join(location))


def short_link_key(url: httpx.URL) -> str | None:
    return f"{url.host}{url.path}" if _SHORT_PATH_RE.match(url.path) else None


async def note(client: httpx.AsyncClient, url: httpx.URL) -> AdapterResult:
    match = _NOTE_PATH_RE.match(url.path)
    if match is None:
        return None
    note_id = match.group(1)
    found = await _note(url, note_id)
    if found is None:
        return None
    title = as_text(found.get("title")).strip() or _first_line(clean_desc(found.get("desc"))) or f"笔记 {note_id}"
    return Extracted(
        f"https://www.xiaohongshu.com/explore/{note_id}",
        f"{title} - 小红书",
        format_xiaohongshu(found),
        "xiaohongshu",
        images=_images(found)[:MAX_IMAGES],
    )


def card_key(url: httpx.URL) -> str | None:
    match = _NOTE_PATH_RE.match(url.path)
    return f"xiaohongshu:{match.group(1)}" if match is not None else None


async def card(client: httpx.AsyncClient, url: httpx.URL) -> Post | None:
    match = _NOTE_PATH_RE.match(url.path)
    found = await _note(url, match.group(1)) if match is not None else None
    if match is None or found is None:
        return None
    # The link keeps its share token: without it nobody can open the note, nor can a later read of the card's link.
    token = {k: v for k in ("xsec_token", "xsec_source") if (v := url.params.get(k))}
    link = httpx.URL(f"https://www.xiaohongshu.com/explore/{match.group(1)}").copy_merge_params(token)
    return _card_post(found, str(link).removesuffix("?"))


def _card_post(found: dict, link: str) -> Post:
    user, interact = as_dict(found.get("user")), as_dict(found.get("interactInfo"))
    place = as_text(found.get("ipLocation")).strip()
    when = epoch(found.get("time"), ms=True)
    pictures = _images(found)
    if found.get("type") == "video":
        seconds = _seconds(as_dict(as_dict(found.get("video")).get("capa")).get("duration"))
        media = [Media("video", pictures[0] if pictures else "", duration_s=seconds or None)]
    else:
        media = [Media("photo", picture) for picture in pictures]
    counts: tuple[tuple[Icon, str, str], ...] = (
        ("likes", "赞", "likedCount"),
        ("favorites", "收藏", "collectedCount"),
        ("replies", "评论", "commentCount"),
        ("shares", "分享", "shareCount"),
    )
    return Post(
        site="xiaohongshu",
        url=link,
        author=as_text(user.get("nickname")).strip() or "小红书用户",
        avatar=as_text(user.get("avatar")),
        when=cn_minute(when) if when else "",
        facts=[f"IP 属地 {place}"] if place else [],
        blocks=[Block("title", as_text(found.get("title"))), Block("text", clean_desc(found.get("desc")))],
        media=media,
        counts=[Count(icon, label, shown) for icon, label, key in counts if (shown := _count(interact.get(key)))],
    )


async def _note(url: httpx.URL, note_id: str) -> dict | None:
    """A note from the state its page embeds. The page shows it to logged-out visitors only with the share link's
    ``xsec_token``; without one it redirects to a 404 page, as it does for notes that are gone or restricted."""
    page = await _page(url)
    if page is None:
        return None
    final, html = page
    if refusal := _refusal_page(final):
        raise Unreadable(f"小红书说「{refusal}」：{_REFUSAL_HINT}")
    if html is None:
        return None
    state = await asyncio.to_thread(page_state, html)
    found = note_in_state(state, note_id)
    if found is None:
        if refusal := refusal_in_state(state):
            raise Unreadable(f"小红书说「{refusal}」：{_REFUSAL_HINT}")
        # Without a refusal it is the login page, a captcha, or a page without the state: nothing definite.
    return found


async def _page(url: httpx.URL) -> tuple[httpx.URL, str | None] | None:
    """The final URL of a note's page and its HTML (``None`` for an error status or a huge page), read like the
    generic tier reads pages: the site sends clients that do not look like Chrome to its login page. ``None`` on a
    network error."""
    try:
        async with impersonated_stream(str(url), headers={"Accept-Language": _ACCEPT_LANGUAGE}) as resp:
            final, charset = httpx.URL(resp.url), resp.charset
            if resp.status_code != 200:
                return final, None
            data, capped = await read_capped(resp.chunks, MAX_HTML_BYTES)
    except (CurlRequestError, ToolError) as exc:
        LOGGER.warning("xiaohongshu note failed: {!r}", exc)
        return None
    return final, None if capped else decode_html(data, charset)


def page_state(html: str) -> object:
    """The page's ``window.__INITIAL_STATE__`` as data; ``None`` when it has none."""
    match = _STATE_RE.search(html)
    return js_object(html, match.end()) if match is not None else None


def note_in_state(state: object, note_id: str) -> dict | None:
    """The note ``note_id`` in the page state; ``None`` when the state has no such note with content."""
    detail = as_dict(as_dict(as_dict(as_dict(state).get("note")).get("noteDetailMap")).get(note_id))
    found = as_dict(detail.get("note"))
    has_content = as_text(found.get("title")).strip() or as_text(found.get("desc")).strip() or _images(found)
    return found if has_content else None


def refusal_in_state(state: object) -> str | None:
    """What the site says when its note service refused the note (``当前内容存在限制无法展示``): the failed request's
    message, which comes as JSON in ``errMsg``."""
    info = as_dict(as_dict(as_dict(state).get("note")).get("serverRequestInfo"))
    if info.get("state") != "fail":
        return None
    raw = as_text(info.get("errMsg")).strip()
    error = parse_json(raw)
    if isinstance(error, dict):
        message = as_text(as_dict(error.get("data")).get("msg")) or as_text(error.get("msg"))
    else:
        message = raw
    return message.strip()[:_MAX_REFUSAL_CHARS] or None


def _refusal_page(final: httpx.URL) -> str | None:
    """The message of the 404 page the site redirects unavailable notes to (``当前笔记暂时无法浏览``), or the page's
    own headline with the error code when the redirect names only a code (``errorCode=-510001``). Logins and
    captchas land elsewhere (``/login``, ``/website-login/...``)."""
    if not final.path.startswith("/404"):
        return None
    if message := final.params.get("error_msg", "").strip()[:_MAX_REFUSAL_CHARS]:
        return message
    code = final.params.get("errorCode") or final.params.get("error_code") or ""
    return f"你访问的页面不见了（错误码 {code}）" if re.fullmatch(r"-?\d{1,12}", code) else None


def js_object(source: str, start: int) -> object:
    """The JavaScript object literal at ``source[start]`` (``{``) as data: ``undefined`` becomes ``None`` and
    ``new Set([...])`` its list. ``None`` when it is not one."""
    parts: list[str] = []
    depth = 0
    for match in _JS_TOKEN_RE.finditer(source, start):
        token = match.group()
        head = token[0]
        if head in "{[":
            depth += 1
        elif head in "}]":
            depth -= 1
        elif head == '"':
            pass
        elif token == "undefined":
            token = "null"
        elif token.startswith("new "):
            token = ""  # its closing parenthesis goes with the other runs below
        elif head not in _WORD_START:
            token = token.replace(")", "")
        parts.append(token)
        if depth <= 0:
            break
    return parse_json("".join(parts))


def format_xiaohongshu(found: dict) -> str:
    """Title, facts, topics and description of a note, then what it carries besides text."""
    user = as_dict(found.get("user"))
    facts = [f"作者 {as_text(user.get('nickname')).strip() or '未知'}"]
    if when := epoch(found.get("time"), ms=True):
        facts.append(cn_time(when))
    if place := as_text(found.get("ipLocation")).strip():
        facts.append(f"IP 属地 {place}")
    interact = as_dict(found.get("interactInfo"))
    facts += [f"{label} {shown}" for label, key in _COUNTS if (shown := _count(interact.get(key)))]
    title = as_text(found.get("title")).strip()
    lines = [title] if title else []
    lines.append(" · ".join(facts))
    tags = list(
        dict.fromkeys(n for t in as_list(found.get("tagList")) if (n := as_text(as_dict(t).get("name")).strip()))
    )
    if tags:
        more = f"（共 {len(tags)} 个，只列出前 {_MAX_TAGS} 个）" if len(tags) > _MAX_TAGS else ""
        lines.append("话题：" + " ".join(f"#{tag}" for tag in tags[:_MAX_TAGS]) + more)
    if label := as_text(as_dict(found.get("illegalInfo")).get("desc")).strip():
        lines.append(f"平台标注：{label}")
    desc = without_trailing_tags(clean_desc(found.get("desc")), tags[:_MAX_TAGS])
    lines += ["", desc or "（没有正文）", ""]
    attached = min(len(_images(found)), MAX_IMAGES)
    if found.get("type") == "video":
        video = as_dict(found.get("video"))
        seconds = _seconds(as_dict(video.get("capa")).get("duration"))
        length = f"，时长 {fmt_duration(seconds)}" if seconds else ""
        lines.append(f"这是视频笔记{length}：只读到了标题和文字，看不到视频画面，也听不到视频里说了什么。")
        if attached:
            lines.append("视频封面附在后面（图 1）。")
    elif count := len(as_list(found.get("imageList"))):
        lines.append(f"图片 {count} 张{attached_pictures(count, attached)}")
    lines.append("评论不在网页数据里，没有读到。")
    return "\n".join(lines)


def clean_desc(value: object) -> str:
    """A description with its topic markup turned into plain hashtags and its blank lines collapsed."""
    text = _TOPIC_RE.sub(r"#\1", as_text(value))
    text = "\n".join(line.strip() for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def without_trailing_tags(text: str, tags: list[str]) -> str:
    """``text`` without the run of hashtags it ends with, when ``tags`` (listed on their own line) has all of them.
    A hashtag belongs to the run only when whitespace or the start of the text precedes it: one right after a word
    ends a sentence and stays."""
    known = {tag.casefold() for tag in tags}
    end = cut = run_start = len(text.rstrip())
    while (start := text.rfind("#", 0, cut)) >= 0:
        word = text[start + 1 : cut]
        if not word or any(c.isspace() for c in word) or (start > 0 and not text[start - 1].isspace()):
            break  # the run ended: this "#" belongs to the text before it
        if word.casefold() not in known:
            return text
        run_start = cut = start
        while cut > 0 and text[cut - 1].isspace():
            cut -= 1
    return text[:run_start].rstrip() if run_start < end else text


def _images(found: dict) -> list[str]:
    """The note's pictures (a video note's cover), full size, over HTTPS."""
    urls = []
    for image in as_list(found.get("imageList")):
        image = as_dict(image)
        scenes = {
            as_text(i.get("imageScene")): as_text(i.get("url")) for i in as_list(image.get("infoList")) if as_dict(i)
        }
        url = as_text(image.get("urlDefault")) or scenes.get("WB_DFT") or as_text(image.get("urlPre"))
        url = f"https://{url.removeprefix('http://')}" if url.startswith("http://") else url
        if url.startswith("https://") and len(url) <= 2048:
            urls.append(url)
    return urls


def _first_line(text: str) -> str:
    line = next((line for line in text.splitlines() if line.strip()), "")
    return line if len(line) <= _MAX_TITLE_CHARS else f"{line[:_MAX_TITLE_CHARS]}…"


def _count(value: object) -> str:
    """A count as the page shows it ("1,483", "1.2万"); empty when there is none."""
    if (count := as_count(value)) is not None:
        return cn_count(count)
    return value if isinstance(value, str) and _COUNT_RE.fullmatch(value) else ""


def _seconds(value: object) -> int:
    return round(value) if isinstance(value, float) and 0 < value < MAX_COUNT else as_count(value) or 0
