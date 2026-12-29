"""NetEase Cloud Music: a song's facts and lyrics, or an album's or a playlist's tracks, from the web player's public
API, and 163cn.tv short links."""

import asyncio
import json
import re

import httpx

from yggdrasil.core.errors import ToolError
from yggdrasil.tools.shapes import as_count, as_dict, as_list, as_text, cn_count, epoch, fmt_duration
from yggdrasil.tools.web.adapters.common import json_body, main_response, optional_json, parse_json
from yggdrasil.tools.web.model import AdapterResult, Extracted

HOSTS = ("music.163.com", "y.music.163.com", "163cn.tv", "163cn.link")
_SHORT_HOSTS = frozenset({"163cn.tv", "163cn.link"})
_MUSIC = "https://music.163.com"
_API = f"{_MUSIC}/api"
_PATH_RE = re.compile(r"^/(?:m/)?(song|album|playlist)(?:/(\d{1,20}))?/?$")
# The audio redirect people paste: /song/media/outer/url?id=<id>.mp3
_OUTER_PATH = "/song/media/outer/url"
_ID_RE = re.compile(r"(\d{1,20})(?:\.mp3)?")
_SHORT_PATH_RE = re.compile(r"^/[0-9A-Za-z]{4,16}/?$")
_COVER_RE = re.compile(r"https?://(p\d{1,2}\.music\.126\.net/\S{1,500})")
_STAMP_RE = re.compile(r"\[(\d{1,3}):(\d{1,2})(?:[.:](\d{1,3}))?\]")
_STAMPS_RE = re.compile(r"(?:\[\d{1,3}:\d{1,2}(?:[.:]\d{1,3})?\])+")
_META_RE = re.compile(r"\[[A-Za-z]{1,10}:[^\[\]]*\]")  # [by:...], [ti:...], [offset:...]
_MAX_TRACKS = 50
_MAX_LYRIC_LINES = 400
_MAX_ALIASES = 5
# What ``fee`` says about playing a song, for the values whose meaning is clear (0 is both "free" and "no rights").
_FEES = {
    1: "VIP 歌曲（非会员一般只能试听）",
    4: "付费专辑里的歌（要购买专辑才能听）",
    8: "免费可听（高音质要会员）",
}


async def page(client: httpx.AsyncClient, url: httpx.URL) -> AdapterResult:
    """A song, an album or a playlist; a short link gives the page it points at."""
    if url.host.lower() in _SHORT_HOSTS:
        return await _short_link(client, url)
    target = _target(url)
    if target is None:
        return None
    kind, music_id = target
    if kind == "song":
        return await _song(client, music_id)
    if kind == "album":
        return await _album(client, music_id)
    return await _playlist(client, music_id)


def _target(url: httpx.URL) -> tuple[str, str] | None:
    if url.path == _OUTER_PATH:
        kind, in_path = "song", None
    elif match := _PATH_RE.match(url.path):
        kind, in_path = match.groups()
    else:
        return None
    raw = in_path or url.params.get("id", "")
    found = _ID_RE.fullmatch(raw) if len(raw) <= 24 else None
    return (kind, str(int(found.group(1)))) if found else None


async def _short_link(client: httpx.AsyncClient, url: httpx.URL) -> AdapterResult:
    if not _SHORT_PATH_RE.match(url.path):
        return None
    resp = await main_response(client.get(url, follow_redirects=False), "netease short link")
    if resp is None or not resp.is_redirect or not (location := resp.headers.get("location")):
        return None
    target = resp.url.join(location)
    if target.fragment == "404":  # where the site sends short links that lead nowhere
        raise ToolError("这个网易云音乐短链接无效或已失效")
    return str(target)


async def _song(client: httpx.AsyncClient, song_id: str) -> AdapterResult:
    detail_resp, lyric = await asyncio.gather(
        main_response(client.get(f"{_API}/song/detail/", params={"ids": f"[{song_id}]"}), "netease song detail"),
        optional_json(client.get(f"{_API}/song/lyric", params={"id": song_id, "lv": 1, "tv": 1}), "netease lyric"),
    )
    detail = as_dict(json_body(detail_resp))
    songs = detail.get("songs")
    if detail.get("code") != 200 or not isinstance(songs, list):
        return None
    if not songs:
        raise ToolError("网易云音乐上没有这首歌")
    song = as_dict(songs[0])
    if not (name := as_text(song.get("name")).strip()):
        return None
    text = format_song(song, lyric if as_dict(lyric).get("code") == 200 else None)
    artists = _artists(song.get("artists"))
    cover = _cover(as_dict(song.get("album")).get("picUrl"))
    return Extracted(
        f"{_MUSIC}/song?id={song_id}",
        f"{name} - {artists}" if artists else name,
        text,
        "netease",
        images=[cover] if cover else [],
    )


async def _album(client: httpx.AsyncClient, album_id: str) -> AdapterResult:
    # The older /api/album/<id> asks a visitor to bind a phone; v1 answers.
    data = as_dict(json_body(await main_response(client.get(f"{_API}/v1/album/{album_id}"), "netease album")))
    if data.get("code") == 404:
        raise ToolError("网易云音乐上没有这张专辑")
    album = as_dict(data.get("album"))
    if data.get("code") != 200 or not (name := as_text(album.get("name")).strip()):
        return None
    artists = _artists(album.get("artists")) or as_text(as_dict(album.get("artist")).get("name"))
    cover = _cover(album.get("picUrl"))
    return Extracted(
        f"{_MUSIC}/album?id={album_id}",
        f"{name} - {artists}" if artists else name,
        format_album(album, [s for s in as_list(data.get("songs")) if isinstance(s, dict)]),
        "netease",
        images=[cover] if cover else [],
    )


async def _playlist(client: httpx.AsyncClient, playlist_id: str) -> AdapterResult:
    # ``n``: how many of the tracks to describe in full (the rest come as bare ids).
    params = {"id": playlist_id, "n": _MAX_TRACKS}
    resp = await main_response(client.get(f"{_API}/v6/playlist/detail", params=params), "netease playlist")
    data = as_dict(json_body(resp))
    if data.get("code") == 404:
        raise ToolError("网易云音乐上没有这个歌单")
    playlist = as_dict(data.get("playlist"))
    if data.get("code") != 200 or not (name := as_text(playlist.get("name")).strip()):
        return None
    tracks = [t for t in as_list(playlist.get("tracks")) if isinstance(t, dict)]
    ids = [i for t in as_list(playlist.get("trackIds"))[:_MAX_TRACKS] if (i := as_count(as_dict(t).get("id")))]
    if len(tracks) < len(ids):
        # A visitor gets only the first few tracks of a user's playlist in full, the rest as bare ids: the song API
        # describes those, in one request.
        found = await optional_json(
            client.get(f"{_API}/song/detail/", params={"ids": json.dumps(ids, separators=(",", ":"))}),
            "netease playlist tracks",
        )
        by_id = {as_count(s.get("id")): s for s in as_list(as_dict(found).get("songs")) if isinstance(s, dict)}
        if len(filled := [by_id[i] for i in ids if i in by_id]) > len(tracks):
            tracks = filled
    cover = _cover(playlist.get("coverImgUrl"))
    return Extracted(
        f"{_MUSIC}/playlist?id={playlist_id}",
        f"{name} - 网易云音乐歌单",
        format_playlist(playlist, tracks),
        "netease",
        images=[cover] if cover else [],
    )


def format_song(song: dict, lyric: dict | None) -> str:
    """Name, facts, then the lyrics with their translation (``lyric``: the lyric answer, ``None`` when it could not
    be read)."""
    album = as_dict(song.get("album"))
    facts = [f"歌手 {artists}"] if (artists := _artists(song.get("artists"))) else []
    if album_name := as_text(album.get("name")).strip():
        facts.append(f"专辑《{album_name}》")
    if duration := _ms(song.get("duration")):
        facts.append(f"时长 {duration}")
    if published := _date(album.get("publishTime")):
        facts.append(f"发行于 {published}")
    if isinstance(fee := song.get("fee"), int) and fee in _FEES:
        facts.append(_FEES[fee])
    names = [as_text(song.get("transName")), *as_list(song.get("alias"))]
    lines = [as_text(song.get("name")).strip() + _aliases(names, _MAX_ALIASES), " · ".join(facts)]
    return "\n".join([*lines, "", *_lyric_lines(lyric)])


def format_album(album: dict, songs: list[dict]) -> str:
    facts = [f"歌手 {artists}"] if (artists := _artists(album.get("artists"))) else []
    if published := _date(album.get("publishTime")):
        facts.append(f"发行于 {published}")
    if company := as_text(album.get("company")).strip():
        facts.append(f"唱片公司 {company}")
    lines = [f"{as_text(album.get('name')).strip()}（专辑）", " · ".join(facts)]
    if description := (as_text(album.get("description")) or as_text(album.get("briefDesc"))).strip():
        lines += ["", "简介：", description]
    total = as_count(album.get("size")) or len(songs)
    return "\n".join([*lines, "", *_track_lines(songs, max(total, len(songs)))])


def format_playlist(playlist: dict, tracks: list[dict]) -> str:
    """The playlist's facts and description, then ``tracks``: the first of its tracks."""
    facts = [f"创建者 {creator}"] if (creator := as_text(as_dict(playlist.get("creator")).get("nickname"))) else []
    if (plays := as_count(playlist.get("playCount"))) is not None:
        facts.append(f"播放 {cn_count(plays)} 次")
    if (subscribed := as_count(playlist.get("subscribedCount"))) is not None:
        facts.append(f"收藏 {cn_count(subscribed)}")
    if tags := [t for t in as_list(playlist.get("tags"))[:10] if isinstance(t, str) and t]:
        facts.append(f"标签 {'、'.join(tags)}")
    if updated := _date(playlist.get("updateTime")):
        facts.append(f"更新于 {updated}")
    lines = [f"{as_text(playlist.get('name')).strip()}（歌单）", " · ".join(facts)]
    if description := as_text(playlist.get("description")).strip():
        lines += ["", "简介：", description]
    total = as_count(playlist.get("trackCount")) or len(tracks)
    return "\n".join([*lines, "", *_track_lines(tracks, max(total, len(tracks)))])


def _track_lines(tracks: list[dict], total: int) -> list[str]:
    """Numbered tracks, from an album or playlist answer (``ar``, ``dt``, ``tns``) or the song API (``artists``,
    ``duration``, ``transName``)."""
    if not tracks:
        return ["（曲目没能读到）" if total else "（没有曲目）"]
    shown = tracks[:_MAX_TRACKS]
    more = f"，这里列出前 {len(shown)} 首" if total > len(shown) else ""
    lines = [f"曲目（共 {total} 首{more}）："]
    for n, track in enumerate(shown, 1):
        names = [
            *as_list(track.get("tns")),
            *as_list(track.get("alia")),
            track.get("transName"),
            *as_list(track.get("alias")),
        ]
        line = f"{n}. {as_text(track.get('name')).strip() or '（无名）'}{_aliases(names, 1)}"
        if artists := _artists(track.get("ar") or track.get("artists")):
            line += f" - {artists}"
        if duration := _ms(track.get("dt") or track.get("duration")):
            line += f"（{duration}）"
        lines.append(line)
    return lines


def _lyric_lines(lyric: dict | None) -> list[str]:
    if lyric is None:
        return ["（歌词没能读到）"]
    if lyric.get("pureMusic") is True or lyric.get("nolyric") is True:
        return ["纯音乐，没有歌词。"]
    original = _lrc(as_dict(lyric.get("lrc")).get("lyric"))
    if not original:
        return ["（网易云还没有收录这首歌的歌词）" if lyric.get("uncollected") is True else "（没有歌词）"]
    translation = _lrc(as_dict(lyric.get("tlyric")).get("lyric"))
    by_time: dict[int, str] = {}
    for at, line in translation:
        if at is not None:
            by_time.setdefault(at, line)
    paired = sum(at in by_time for at, _ in original)
    if translation and paired * 2 >= len(translation):
        header = "歌词（括号里是翻译）："
        body = [f"{line}（{by_time[at]}）" if at in by_time and by_time[at] != line else line for at, line in original]
    else:
        header = "歌词："
        body = [line for _, line in original]
        if translation:
            body += ["", "翻译：", *(line for _, line in translation)]
    if len(body) > _MAX_LYRIC_LINES:
        body = [*body[:_MAX_LYRIC_LINES], f"（歌词共 {len(body)} 行，只显示前 {_MAX_LYRIC_LINES} 行）"]
    return [header, *body]


def _lrc(text: object) -> list[tuple[int | None, str]]:
    """The lines of an LRC lyric with their start in milliseconds (``None`` when untimed), without timestamps,
    metadata tags or empty lines."""
    if not isinstance(text, str):
        return []
    lines: list[tuple[int | None, str]] = []
    for line in text.splitlines()[: _MAX_LYRIC_LINES * 2]:
        content, at = line.strip(), None
        if stamp := _STAMP_RE.match(content):
            minutes, seconds, fraction = stamp.groups()
            at = int(minutes) * 60_000 + int(seconds) * 1000 + int((fraction or "0").ljust(3, "0")[:3])
            content = _STAMPS_RE.sub("", content, count=1).strip()  # every leading stamp of a repeated line
        elif _META_RE.fullmatch(content):
            continue
        elif content.startswith("{"):
            content = _credit(content)
        if content:
            lines.append((at, content))
    return lines


def _credit(raw: str) -> str:
    """A credit line in NetEase's JSON form (``{"t":0,"c":[{"tx":"作曲: "},{"tx":"某人"}]}``) as text."""
    if (credit := parse_json(raw)) is None:
        return raw
    return "".join(as_text(as_dict(part).get("tx")) for part in as_list(as_dict(credit).get("c"))).strip()


def _aliases(names: list, limit: int) -> str:
    """Other names of a song, each in brackets as the site shows them."""
    shown = dict.fromkeys(n.strip() for n in names if isinstance(n, str) and n.strip())
    return "".join(f"（{n}）" for n in list(shown)[:limit])


def _artists(value: object) -> str:
    names = [as_text(as_dict(a).get("name")).strip() for a in as_list(value)[:10]]
    return " / ".join(n for n in names if n)


def _cover(value: object) -> str | None:
    match = _COVER_RE.fullmatch(value) if isinstance(value, str) else None
    return f"https://{match.group(1)}" if match else None


def _ms(value: object) -> str | None:
    """A duration in milliseconds as ``m:ss``."""
    count = as_count(value)
    return fmt_duration(count // 1000) if count else None


def _date(stamp: object) -> str | None:
    """A timestamp in milliseconds as a date in China time."""
    moment = epoch(stamp, ms=True)
    return f"{moment:%Y-%m-%d}" if moment else None
