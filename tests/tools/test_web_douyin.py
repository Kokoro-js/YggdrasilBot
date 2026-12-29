"""The Douyin adapter of ``read_url``: a video's or picture post's caption and numbers from the data its share page
embeds, and v.douyin.com short links without their tracking query."""

import json

import httpx
import pytest

from tests.support.routes import Routes
from tests.support.web import ask, read
from yggdrasil.core.errors import ToolError
from yggdrasil.tools.web.adapters import douyin
from yggdrasil.tools.web.model import Extracted

VIDEO_ID = "7300000000000000001"
NOTE_ID = "7300000000000000002"
SHARE_VIDEO = f"https://www.iesdouyin.com/share/video/{VIDEO_ID}/"
SHARE_NOTE = f"https://www.iesdouyin.com/share/note/{NOTE_ID}/"
IMAGE = "https://p3-sign.douyinpic.com/tos-cn-i-0813/0a1b2c3d~tplv-dy-aweme-images:q75"
COVER = "https://p3-sign.douyinpic.com/tos-cn-i-dy/4e5f6a7b~tplv-dy-resize-walign-adapt-aq:540:q75"
SIGNED = "?lk3s=138a59ce&x-expires=1797116400&x-signature=c2lnbmF0dXJl"

VIDEO = {
    "aweme_id": VIDEO_ID,
    "desc": "第一次做手冲咖啡，翻车了 #咖啡 #新手入门",
    "create_time": 1792000000,
    "author": {"nickname": "咖啡新手小周", "unique_id": "coffee_zhou_example"},
    "music": {"title": "@咖啡新手小周创作的原声", "author": "咖啡新手小周", "duration": 21},
    "video": {
        "duration": 21480,
        "cover": {"url_list": [f"{COVER}.webp{SIGNED}", f"{COVER}.jpeg{SIGNED}"], "width": 540, "height": 720},
        "play_addr": {"url_list": ["https://aweme.snssdk.com/aweme/v1/playwm/?video_id=v0200example"]},
    },
    "statistics": {"digg_count": 12345, "comment_count": 678, "collect_count": 90, "share_count": 12, "play_count": 0},
    "text_extra": [{"hashtag_name": "咖啡", "type": 1}, {"hashtag_name": "新手入门", "type": 1}],
    "aweme_type": 4,
    "images": None,
}
NOTE = {
    **VIDEO,
    "aweme_id": NOTE_ID,
    "desc": "秋天的公园随手拍 #秋天",
    "music": {"title": "秋日私语", "author": "示例乐队"},
    "video": {"duration": 0, "cover": {"url_list": [f"{COVER}.jpeg{SIGNED}"]}},
    "aweme_type": 68,
    "images": [{"url_list": [f"{IMAGE}.webp?n={n}", f"{IMAGE}.jpeg?n={n}"], "width": 1080} for n in range(1, 7)],
}


def answer(items: list[dict], filters: list[dict] | None = None) -> dict:
    return {"status_code": 0, "item_list": items, "filter_list": filters or [], "extra": {"now": 1795908030158}}


def share_page(info: dict | None, key: str = "video_(id)/page") -> httpx.Response:
    """The share page; ``info`` is ``None`` for the page a visitor without the site's cookie gets."""
    loader = {"ua": "Mozilla/5.0 (iPhone)", "isSpider": False, "renderInSSR": 1, "itemId": VIDEO_ID}
    if info is not None:
        loader["videoInfoRes"] = info
    data = json.dumps({"loaderData": {"video_layout": None, key: loader}, "errors": None}, ensure_ascii=False)
    escaped = data.replace("/", "\\u002F")  # as the site writes it
    html = (
        "<!doctype html><html><head><title>抖音</title></head><body><div id=root></div>"
        f"<script>window._ROUTER_DATA = {escaped}</script></body></html>"
    )
    return httpx.Response(200, html=html)


async def test_douyin_video_from_the_share_page() -> None:
    routes = Routes({SHARE_VIDEO: share_page(answer([VIDEO]))})
    result = await read(douyin.video, f"https://www.douyin.com/video/{VIDEO_ID}", routes)
    assert (result.final_url, result.title, result.via) == (
        f"https://www.douyin.com/video/{VIDEO_ID}",
        "咖啡新手小周 的抖音视频",
        "douyin",
    )
    assert result.text == (
        "作者 咖啡新手小周 · 2026-10-15 01:46（北京时间） · 时长 0:21 · 点赞 1.2万 · 评论 678 · 收藏 90 · 分享 12\n"
        "\n"
        "第一次做手冲咖啡，翻车了 #咖啡 #新手入门\n"
        "\n"
        "背景音乐：@咖啡新手小周创作的原声\n"
        "视频封面附在后面（图 1）。\n"
        "只读到了文字说明和数据：看不到视频画面，也听不到视频里说了什么，评论也没有读到。"
    )
    assert result.images == [f"{COVER}.jpeg{SIGNED}"]
    [request] = routes.seen
    assert str(request.url) == SHARE_VIDEO
    assert "iPhone" in request.headers["user-agent"]


async def test_douyin_picture_post() -> None:
    routes = Routes({SHARE_NOTE: share_page(answer([NOTE]), "note_(id)/page")})
    result = await read(douyin.video, f"https://www.douyin.com/note/{NOTE_ID}", routes)
    assert (result.final_url, result.title) == (f"https://www.douyin.com/note/{NOTE_ID}", "咖啡新手小周 的抖音图文")
    assert "时长" not in result.text
    assert "背景音乐：秋日私语 - 示例乐队" in result.text
    assert "图文作品，图片 6 张，前 4 张附在后面（图 1 到图 4），图里的内容要看图才知道。" in result.text
    assert "看不到视频画面" not in result.text
    assert result.images == [f"{IMAGE}.jpeg?n={n}" for n in range(1, 5)]


async def test_douyin_reads_again_once_the_site_set_its_visitor_cookie() -> None:
    def page(request: httpx.Request) -> httpx.Response:
        if "ttwid=" in request.headers.get("cookie", ""):
            return share_page(answer([VIDEO]))
        resp = share_page(None)
        resp.headers["Set-Cookie"] = "ttwid=1%7Cexample; Domain=.iesdouyin.com; Path=/; HttpOnly"
        return resp

    routes = Routes({SHARE_VIDEO: page})
    await read(douyin.video, SHARE_VIDEO, routes)
    assert [r.headers.get("cookie") for r in routes.seen] == [None, "ttwid=1%7Cexample"]


async def test_douyin_page_without_the_post_falls_back() -> None:
    routes = Routes({SHARE_VIDEO: share_page(None)})
    assert await ask(douyin.video, SHARE_VIDEO, routes) is None
    assert len(routes.seen) == 3
    # A challenge or captcha page has no router data: no point asking again.
    routes = Routes({SHARE_VIDEO: httpx.Response(200, html="<html><title>验证码中间页</title><body></body></html>")})
    assert await ask(douyin.video, SHARE_VIDEO, routes) is None
    assert len(routes.seen) == 1
    # An answer with neither the post nor a reason.
    routes = Routes({SHARE_VIDEO: share_page(answer([]))})
    assert await ask(douyin.video, SHARE_VIDEO, routes) is None


async def test_douyin_removed_post_says_why() -> None:
    gone = {"aweme_id": VIDEO_ID, "filter_reason": "status_deleted", "notice": "作品已删除"}
    routes = Routes({SHARE_VIDEO: share_page(answer([], [gone]))})
    with pytest.raises(ToolError, match="这个抖音作品看不了：作品已删除"):
        await ask(douyin.video, SHARE_VIDEO, routes)


async def test_douyin_matches_post_urls_only() -> None:
    routes = Routes({"www.iesdouyin.com": share_page(answer([VIDEO]))})
    async with routes.client() as client:
        for link, share in (
            (f"https://www.iesdouyin.com/share/video/{VIDEO_ID}/?region=CN&mid=1", SHARE_VIDEO),
            (f"https://www.iesdouyin.com/share/note/{NOTE_ID}", SHARE_NOTE),
            (f"https://www.iesdouyin.com/share/slides/{NOTE_ID}/", SHARE_NOTE.replace("/note/", "/slides/")),
            (f"https://www.douyin.com/video/{VIDEO_ID}?modal_id=1", SHARE_VIDEO),
            (f"https://www.douyin.com/note/{NOTE_ID}", SHARE_NOTE),
            (f"https://m.douyin.com/share/video/{VIDEO_ID}", SHARE_VIDEO),
        ):
            routes.seen.clear()
            assert isinstance(await douyin.video(client, httpx.URL(link)), Extracted), link
            assert [str(r.url) for r in routes.seen] == [share], link
        routes.seen.clear()
        for link in (
            "https://www.douyin.com/",
            "https://www.douyin.com/user/MS4wLjABAAAAexample",
            "https://www.douyin.com/search/%E5%92%96%E5%95%A1",
            "https://www.douyin.com/jingxuan?modal_id=7300000000000000001",
            "https://www.douyin.com/follow/live/123456",
            "https://www.iesdouyin.com/share/user/MS4wLjABAAAAexample",
            "https://www.douyin.com/video/abc",
            f"https://www.douyin.com/video/{VIDEO_ID}/comments",
            "https://www.douyin.com/slides/7300000000000000002",
            f"https://www.douyin.com/video/{'1' * 21}",
        ):
            assert await douyin.video(client, httpx.URL(link)) is None, link
    assert routes.seen == []


async def test_douyin_short_link_drops_the_tracking_query() -> None:
    tracked = f"{SHARE_VIDEO}?region=CN&mid=7300000000000000009&u_code=example&did=MS4wexample&utm_source=copy"
    profile = "https://www.iesdouyin.com/share/user/MS4wLjABAAAAexample?u_code=example"
    foreign = f"https://share.example.com/share/video/{VIDEO_ID}/?from=douyin"
    routes = Routes(
        {
            "https://v.douyin.com/AbC_d-12/": httpx.Response(302, headers={"Location": tracked}),
            "https://v.douyin.com/User123/": httpx.Response(302, headers={"Location": profile}),
            "https://v.douyin.com/Away123/": httpx.Response(302, headers={"Location": foreign}),
            "https://v.douyin.com/Odd1234/": httpx.Response(200, html="<html>请稍候</html>"),
            "https://v.douyin.com/Gone123/": httpx.Response(302, headers={"Location": "https://www.douyin.com/"}),
        }
    )
    async with routes.client(follow_redirects=True) as client:
        assert await douyin.short_link(client, httpx.URL("https://v.douyin.com/AbC_d-12/")) == SHARE_VIDEO
        assert await douyin.short_link(client, httpx.URL("https://v.douyin.com/User123/")) == profile
        # Only Douyin's own share pages are rewritten: another site's look-alike path goes on as it is.
        assert await douyin.short_link(client, httpx.URL("https://v.douyin.com/Away123/")) == foreign
        assert await douyin.short_link(client, httpx.URL("https://v.douyin.com/Odd1234/")) is None
        assert await douyin.short_link(client, httpx.URL("https://v.douyin.com/a/b/")) is None
        # Expired, mistyped, or the post is gone: Douyin sends the link to its home page.
        with pytest.raises(ToolError, match="短链接已经失效"):
            await douyin.short_link(client, httpx.URL("https://v.douyin.com/Gone123/"))
    # One hop each: the share page itself is read by the video adapter.
    assert [str(r.url) for r in routes.seen] == [
        "https://v.douyin.com/AbC_d-12/",
        "https://v.douyin.com/User123/",
        "https://v.douyin.com/Away123/",
        "https://v.douyin.com/Odd1234/",
        "https://v.douyin.com/Gone123/",
    ]


def test_douyin_odd_data_does_not_break_the_text() -> None:
    odd = {
        "desc": None,
        "create_time": 10**30,
        "author": "someone",
        "statistics": {"digg_count": True, "comment_count": -1, "collect_count": 10**20, "share_count": 3},
        "video": {"duration": float("nan"), "cover": {"url_list": ["http://insecure.example/c.jpeg", 5]}},
        "music": [],
        "images": None,
    }
    text = douyin.format_douyin(odd)
    assert text.startswith("作者 未知 · 分享 3\n\n（没有文字说明）\n")
    assert "视频封面" not in text
