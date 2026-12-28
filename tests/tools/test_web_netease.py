"""The NetEase Cloud Music adapter of ``read_url``: songs with their lyrics, albums and playlists from the public web
API instead of the site's front page, and 163cn.tv short links."""

import httpx
import pytest

from tests.support.routes import Routes
from tests.support.web import ask, read
from yggdrasil.tools.errors import ToolError
from yggdrasil.tools.web.adapters import netease

DETAIL = "https://music.163.com/api/song/detail/"
LYRIC = "https://music.163.com/api/song/lyric"
PLAYLIST = "https://music.163.com/api/v6/playlist/detail"

SONG = {
    "name": "夜行列车",
    "id": 1001,
    "alias": ["动画《示例》插曲"],
    "transName": None,
    "fee": 8,
    "duration": 245000,
    "artists": [{"name": "示例乐队"}, {"name": "客串歌手"}],
    "album": {"name": "示例专辑", "picUrl": "http://p2.music.126.net/abc==/1001.jpg", "publishTime": 1470412800000},
}
LYRICS = {
    "lrc": {"lyric": "[00:00.000] 作词 : 某人\n[00:12.50]Night train is coming\n[00:18.20][01:30.00]Hold on\n"},
    "tlyric": {"lyric": "[by:译者]\n[00:12.50]夜车来了\n[00:18.20]坚持住\n"},
    "code": 200,
}


def song_routes(lyric: httpx.Response, detail: dict | None = None) -> Routes:
    return Routes({DETAIL: httpx.Response(200, json=detail or {"songs": [SONG], "code": 200}), LYRIC: lyric})


async def test_netease_song_facts_and_lyrics_with_translation() -> None:
    routes = song_routes(httpx.Response(200, json=LYRICS))
    result = await read(netease.page, "https://music.163.com/song?id=1001&userid=42", routes)
    assert (result.final_url, result.title, result.via) == (
        "https://music.163.com/song?id=1001",
        "夜行列车 - 示例乐队 / 客串歌手",
        "netease",
    )
    assert result.images == ["https://p2.music.126.net/abc==/1001.jpg"]
    assert result.text == (
        "夜行列车（动画《示例》插曲）\n"
        "歌手 示例乐队 / 客串歌手 · 专辑《示例专辑》 · 时长 4:05 · 发行于 2016-08-06 · 免费可听（高音质要会员）\n"
        "\n"
        "歌词（括号里是翻译）：\n"
        "作词 : 某人\n"
        "Night train is coming（夜车来了）\n"
        "Hold on（坚持住）"
    )
    assert sorted(str(r.url) for r in routes.seen) == [
        "https://music.163.com/api/song/detail/?ids=%5B1001%5D",
        "https://music.163.com/api/song/lyric?id=1001&lv=1&tv=1",
    ]


async def test_netease_instrumental_says_so() -> None:
    pure = {"pureMusic": True, "lrc": {"lyric": ""}, "code": 200}
    result = await read(netease.page, "https://music.163.com/song?id=1001", song_routes(httpx.Response(200, json=pure)))
    assert result.text.endswith("\n\n纯音乐，没有歌词。")


async def test_netease_failed_lyrics_keep_the_facts() -> None:
    result = await read(netease.page, "https://music.163.com/song?id=1001", song_routes(httpx.Response(503)))
    assert "专辑《示例专辑》" in result.text
    assert result.text.endswith("（歌词没能读到）")


async def test_netease_missing_song_is_an_error() -> None:
    routes = song_routes(httpx.Response(200, json={"code": 200}), {"songs": [], "code": 200})
    with pytest.raises(ToolError, match="没有这首歌"):
        await ask(netease.page, "https://music.163.com/song?id=999999999", routes)


async def test_netease_matches_song_album_and_playlist_urls_only() -> None:
    routes = song_routes(httpx.Response(200, json=LYRICS))
    for link in (
        "https://music.163.com/song?id=1001",
        "https://music.163.com/m/song?id=1001&userid=42",
        "https://y.music.163.com/m/song?id=1001",
        "https://music.163.com/song/1001/",
        "http://music.163.com/song/media/outer/url?id=1001.mp3",
    ):
        routes.seen.clear()
        await read(netease.page, link, routes)
        assert routes.seen[0].url.params["ids"] == "[1001]", link
    routes.seen.clear()
    for link in (
        "https://music.163.com/",
        "https://music.163.com/song",
        "https://music.163.com/song?id=abc",
        "https://music.163.com/artist?id=1001",
        "https://music.163.com/user/home?id=1001",
        "https://music.163.com/song/1001/comments",
        "https://163cn.tv/",
    ):
        assert await ask(netease.page, link, routes) is None, link
    assert routes.seen == []


async def test_netease_short_link_gives_its_target() -> None:
    target = "https://y.music.163.com/m/song?id=1001&userid=42"
    routes = Routes({"https://163cn.tv/AbCd12": httpx.Response(302, headers={"location": target})})
    assert await ask(netease.page, "https://163cn.tv/AbCd12", routes) == target
    routes = Routes(
        {"https://163cn.tv/Zz99Zz": httpx.Response(302, headers={"location": "https://music.163.com/#404"})}
    )
    with pytest.raises(ToolError, match="短链接无效"):
        await ask(netease.page, "https://163cn.tv/Zz99Zz", routes)


async def test_netease_album_lists_its_tracks() -> None:
    album = {
        "name": "示例专辑",
        "artists": [{"name": "示例乐队"}],
        "publishTime": 1470412800000,
        "company": "示例唱片",
        "description": "一张关于夜晚的专辑。",
        "picUrl": "https://p1.music.126.net/xyz==/77.jpg",
        "size": 2,
    }
    songs = [
        {"name": "序曲", "ar": [{"name": "示例乐队"}], "dt": 53000, "tns": ["Overture"]},
        {"name": "夜行列车", "ar": [{"name": "示例乐队"}, {"name": "客串歌手"}], "dt": 245000},
    ]
    routes = Routes(
        {
            "https://music.163.com/api/v1/album/77": httpx.Response(
                200, json={"album": album, "songs": songs, "code": 200}
            ),
            "https://music.163.com/api/v1/album/78": httpx.Response(200, json={"resourceState": False, "code": 404}),
        }
    )
    result = await read(netease.page, "https://music.163.com/album?id=77", routes)
    with pytest.raises(ToolError, match="没有这张专辑"):
        await ask(netease.page, "https://music.163.com/m/album?id=78", routes)
    assert (result.final_url, result.title) == ("https://music.163.com/album?id=77", "示例专辑 - 示例乐队")
    assert result.text.splitlines()[1:] == [
        "歌手 示例乐队 · 发行于 2016-08-06 · 唱片公司 示例唱片",
        "",
        "简介：",
        "一张关于夜晚的专辑。",
        "",
        "曲目（共 2 首）：",
        "1. 序曲（Overture） - 示例乐队（0:53）",
        "2. 夜行列车 - 示例乐队 / 客串歌手（4:05）",
    ]


async def test_netease_playlist_fills_tracks_a_visitor_gets_as_ids() -> None:
    # A visitor gets a user's playlist with only its first tracks in full; the rest come as ids.
    playlist = {
        "name": "通勤歌单",
        "creator": {"nickname": "听歌的人"},
        "trackCount": 120,
        "playCount": 52000,
        "tracks": [{"name": "歌 1", "ar": [{"name": "歌手"}], "dt": 180000}],
        "trackIds": [{"id": 2000 + n} for n in range(60)],
    }
    songs = [
        {"id": 2000 + n, "name": f"歌 {n + 1}", "artists": [{"name": "歌手"}], "duration": 180000} for n in range(50)
    ]
    routes = Routes(
        {
            PLAYLIST: httpx.Response(200, json={"playlist": playlist, "code": 200}),
            DETAIL: httpx.Response(200, json={"songs": list(reversed(songs)), "code": 200}),
        }
    )
    result = await read(netease.page, "https://music.163.com/playlist?id=555", routes)
    lines = result.text.splitlines()
    assert lines[:2] == ["通勤歌单（歌单）", "创建者 听歌的人 · 播放 5.2万 次"]
    assert "曲目（共 120 首，这里列出前 50 首）：" in lines
    assert lines[-1] == "50. 歌 50 - 歌手（3:00）"
    playlist_request, detail_request = routes.seen
    assert playlist_request.url.params["id"] == "555"
    assert detail_request.url.params["ids"] == "[" + ",".join(str(2000 + n) for n in range(50)) + "]"

    gone = Routes({PLAYLIST: httpx.Response(200, json={"code": 404, "message": "歌单不存在"})})
    with pytest.raises(ToolError, match="没有这个歌单"):
        await ask(netease.page, "https://music.163.com/playlist?id=556", gone)
