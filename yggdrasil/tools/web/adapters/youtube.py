"""YouTube: what the watch page shows, and the captions as a transcript."""

import asyncio
import re
from collections.abc import Iterator
from dataclasses import dataclass
from html import unescape
from typing import Any

import httpx

from yggdrasil.tools.post import Block, Count, Media, Post
from yggdrasil.tools.shapes import as_dict, cn_count
from yggdrasil.tools.web.adapters.common import embedded_json, no_transcript, optional_json, transcript
from yggdrasil.tools.web.model import AdapterResult, Extracted

HOSTS = ("www.youtube.com", "youtube.com", "m.youtube.com", "youtu.be")
_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YT_ID_PATHS = frozenset({"shorts", "live", "embed"})
_YT_INITIAL_DATA_RE = re.compile(r"var ytInitialData = ")
_YT_MAX_CHAPTERS = 100
_YT_COVER_RE = re.compile(r'<meta property="og:image" content="(https://i\.ytimg\.com/[^"]+)"')
_YT_VIEWS_RE = re.compile(r"([\d,]{1,20})\s*次观看")
# Caption URLs from the web player need a proof-of-origin token; the Android app's player response carries URLs that
# work without one (no login, no API key). Datacenter IPs may still get a "confirm you're not a bot" answer.
_YT_PLAYER = "https://www.youtube.com/youtubei/v1/player"
_YT_ANDROID_CLIENT = {"clientName": "ANDROID", "clientVersion": "20.10.38", "androidSdkVersion": 30, "hl": "zh-CN"}
_YT_ANDROID_UA = "com.google.android.youtube/20.10.38 (Linux; U; Android 11) gzip"


@dataclass(slots=True)
class _Watch:
    """What a watch page shows below the video."""

    title: str
    channel: str
    avatar: str
    subscribers: str
    date: str
    views: str
    likes: str
    description: str
    chapters: list[str]


async def video(client: httpx.AsyncClient, url: httpx.URL) -> AdapterResult:
    vid = _youtube_video_id(url)
    if vid is None:
        return None
    resp = await client.get(f"https://www.youtube.com/watch?v={vid}&hl=zh-CN")
    if resp.status_code != 200:
        return None
    page = parse_youtube_watch(resp.text, f"https://www.youtube.com/watch?v={vid}")
    if page is not None:
        page.text += f"\n\n{await _youtube_transcript(client, vid)}"
    return page


def card_key(url: httpx.URL) -> str | None:
    vid = _youtube_video_id(url)
    return f"youtube:{vid}" if vid is not None else None


async def card(client: httpx.AsyncClient, url: httpx.URL) -> Post | None:
    vid = _youtube_video_id(url)
    if vid is None:
        return None
    resp, player = await asyncio.gather(
        client.get(f"https://www.youtube.com/watch?v={vid}&hl=zh-CN"), _youtube_player(client, vid)
    )
    watch = _parse_watch(resp.text) if resp.status_code == 200 else None
    if watch is None:
        return None
    cover = _YT_COVER_RE.search(resp.text)
    seconds = str(as_dict(as_dict(player).get("videoDetails")).get("lengthSeconds"))
    views = _YT_VIEWS_RE.fullmatch(watch.views)
    counts = [
        Count("plays", "播放", cn_count(int(views[1].replace(",", ""))) if views else watch.views),
        Count("likes", "赞", watch.likes),
    ]
    return Post(
        site="youtube",
        url=f"https://www.youtube.com/watch?v={vid}",
        author=watch.channel,
        avatar=watch.avatar,
        when=watch.date,
        facts=[watch.subscribers] if watch.subscribers else [],
        blocks=[Block("title", watch.title), Block("text", watch.description)],
        media=[
            Media(
                "video",
                unescape(cover[1]) if cover else f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg",
                duration_s=int(seconds) if seconds.isdecimal() else None,
            )
        ],
        counts=[c for c in counts if c.shown],
    )


async def _youtube_player(client: httpx.AsyncClient, vid: str) -> Any:
    """The Android app's player response; ``None`` when it could not be read."""
    return await optional_json(
        client.post(
            _YT_PLAYER,
            params={"prettyPrint": "false"},
            json={"context": {"client": _YT_ANDROID_CLIENT}, "videoId": vid},
            headers={"User-Agent": _YT_ANDROID_UA},
        ),
        "youtube player",
    )


async def _youtube_transcript(client: httpx.AsyncClient, vid: str) -> str:
    """The captions as a transcript, or a note saying why there are none."""
    player = await _youtube_player(client, vid)
    if not isinstance(player, dict):
        return no_transcript("字幕读取失败")
    status = player.get("playabilityStatus") or {}
    if status.get("status") != "OK":
        return no_transcript(f"YouTube 不给字幕（{status.get('reason') or status.get('status')}）")
    renderer = (player.get("captions") or {}).get("playerCaptionsTracklistRenderer") or {}
    tracks = [t for t in renderer.get("captionTracks") or () if isinstance(t, dict) and t.get("baseUrl")]
    if not tracks:
        return no_transcript("这个视频没有字幕")
    track = min(tracks, key=_youtube_track_rank)
    src = httpx.URL(str(track["baseUrl"])).copy_set_param("fmt", "json3")
    captions = await optional_json(client.get(src), "youtube captions")
    events = as_dict(captions).get("events")
    text = transcript(
        (int(e.get("tStartMs") or 0) / 1000, "".join(str(s.get("utf8", "")) for s in e.get("segs") or ()))
        for e in events or ()
        if isinstance(e, dict)
    )
    if not text:
        return no_transcript("字幕读取失败")
    return f"字幕（{_yt_text(track.get('name')) or track.get('languageCode')}）：\n\n{text}"


def _youtube_track_rank(track: dict) -> tuple[bool, bool, bool]:
    """Uploaded captions before auto-generated ones, then Chinese, then English."""
    lang = str(track.get("languageCode", ""))
    return track.get("kind") == "asr", not lang.startswith("zh"), not lang.startswith("en")


def _youtube_video_id(url: httpx.URL) -> str | None:
    segments = [s for s in url.path.split("/") if s]
    if url.host.lower() == "youtu.be":
        vid = segments[0] if segments else ""
    elif url.path == "/watch":
        vid = url.params.get("v", "")
    else:
        vid = segments[1] if len(segments) >= 2 and segments[0] in _YT_ID_PATHS else ""
    return vid if _YT_ID_RE.match(vid) else None


def parse_youtube_watch(html: str, final_url: str) -> Extracted | None:
    """Metadata, description and chapters from a watch page, or ``None`` without them."""
    watch = _parse_watch(html)
    if watch is None:
        return None
    lines = []
    if watch.channel:
        lines.append(f"频道：{watch.channel}（{watch.subscribers}）" if watch.subscribers else f"频道：{watch.channel}")
    if watch.date:
        lines.append(f"发布时间：{watch.date}")
    if watch.views:
        lines.append(f"播放：{watch.views}")
    if watch.description:
        lines += ["", "简介：", watch.description]
    if watch.chapters:
        lines += ["", f"章节（共 {len(watch.chapters)} 个）：", *watch.chapters[:_YT_MAX_CHAPTERS]]
    return Extracted(final_url, watch.title, "\n".join(lines), "youtube")


def _parse_watch(html: str) -> _Watch | None:
    """A watch page's ``ytInitialData``. Datacenter IPs get the page but not the player data (a "confirm you're not a
    bot" check); this still carries everything shown below the video."""
    data = embedded_json(html, _YT_INITIAL_DATA_RE)
    primary = next(_find_key(data, "videoPrimaryInfoRenderer"), None) or {}
    title = _yt_text(primary.get("title"))
    if not title:
        return None  # no data, an unavailable video, or a layout we do not know: the generic path takes over
    secondary = next(_find_key(data, "videoSecondaryInfoRenderer"), None) or {}
    owner = (secondary.get("owner") or {}).get("videoOwnerRenderer") or {}
    like_button = next(_find_key(primary, "likeButtonViewModel"), None)
    # The same markers appear in several panels; keep the first occurrence of each.
    chapters = list(
        dict.fromkeys(
            f"{_yt_text(m.get('timeDescription'))} {_yt_text(m.get('title'))}".strip()
            for m in _find_key(data, "macroMarkersListItemRenderer")
            if isinstance(m, dict)
        )
    )
    avatars = (owner.get("thumbnail") or {}).get("thumbnails") or [{}]
    return _Watch(
        title=title,
        channel=_yt_text(owner.get("title")),
        avatar=str(avatars[-1].get("url") or ""),
        subscribers=_yt_text(owner.get("subscriberCountText")),
        date=_yt_text(primary.get("dateText")),
        views=_yt_text(((primary.get("viewCount") or {}).get("videoViewCountRenderer") or {}).get("viewCount")),
        # Without a public count the button says "赞" or "顶" instead of a number.
        likes=next((t for t in _find_key(like_button, "title") if isinstance(t, str) and t[:1].isdecimal()), ""),
        description=_yt_text(secondary.get("attributedDescription")).strip(),
        chapters=chapters,
    )


def _find_key(node: object, key: str) -> Iterator[Any]:
    """Every value stored under ``key`` anywhere in a JSON tree, depth first."""
    if isinstance(node, dict):
        for k, v in node.items():
            if k == key:
                yield v
            yield from _find_key(v, key)
    elif isinstance(node, list):
        for v in node:
            yield from _find_key(v, key)


def _yt_text(node: object) -> str:
    """Text of a YouTube text object: ``simpleText``, ``runs`` or ``content`` (attributed text)."""
    if not isinstance(node, dict):
        return ""
    if isinstance(text := node.get("simpleText") or node.get("content"), str):
        return text
    return "".join(str(r.get("text", "")) for r in node.get("runs") or () if isinstance(r, dict))
