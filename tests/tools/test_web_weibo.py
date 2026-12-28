"""The Weibo adapter of ``read_url``: a post from the JSON endpoints a visitor reaches after the site's visitor
handshake, instead of the browser-rendered page."""

import httpx
import pytest

from tests.support.routes import Routes
from tests.support.web import ask, read
from yggdrasil.tools.errors import ToolError
from yggdrasil.tools.web.adapters import weibo

VISITOR = "https://passport.weibo.com/visitor/genvisitor2"
SHOW = "https://weibo.com/ajax/statuses/show"
LONG = "https://weibo.com/ajax/statuses/longtext"
COMMENTS = "https://weibo.com/ajax/statuses/buildComments"

USER = {"id": 1000000001, "idstr": "1000000001", "screen_name": "示例用户"}
STATUS = {
    "created_at": "Tue Oct 13 11:03:45 +0800 2026",
    "id": 5300000000000001,
    "idstr": "5300000000000001",
    "mid": "5300000000000001",
    "mblogid": "Abc123XyZ",
    "user": USER,
    "source": "微博网页版",
    "region_name": "发布于 浙江",
    "text_raw": "今天去了新开的图书馆 http://t.cn/A6abcdEF \u200b\u200b\u200b",
    "url_struct": [
        {"short_url": "http://t.cn/A6abcdEF", "url_title": "城市图书馆开放时间", "long_url": "https://example.com/lib"}
    ],
    "pic_ids": ["pic0001", "pic0002"],
    "pic_infos": {
        "pic0001": {"large": {"url": "http://wx1.sinaimg.cn/orj960/pic0001.jpg"}},
        "pic0002": {"large": {"url": "https://wx2.sinaimg.cn/orj960/pic0002.jpg"}},
    },
    "pic_num": 2,
    "reposts_count": 3,
    "comments_count": 25,
    "attitudes_count": 1000000,
    "number_display_strategy": {"display_text_min_number": 1000000, "display_text": "100万+"},
    "isLongText": False,
    "ok": 1,
}
COMMENT_LIST = {
    "ok": 1,
    "total_number": 25,
    "data": [
        {
            "text_raw": "说得好",
            "source": "来自 上海",
            "like_counts": 12,
            "total_number": 3,
            "user": {"screen_name": "读者甲"},
        },
        {"text_raw": "周末也开吗？\n想去", "source": "来自 江苏", "like_counts": 0, "user": {"screen_name": "读者乙"}},
    ],
}


def visitor_ok(_: httpx.Request) -> httpx.Response:
    cookies = [("set-cookie", f"{name}=v; domain=.weibo.com; path=/") for name in ("SUB", "SUBP")]
    return httpx.Response(200, text='visitor_gray_callback({"retcode":20000000,"msg":"succ"});', headers=cookies)


def routes_for(*statuses: dict, **overrides: httpx.Response) -> Routes:
    """The visitor handshake, a show endpoint that knows ``statuses`` by bid and mid, and the hot comments."""
    by_id = {key: s for s in statuses for key in (s["mblogid"], s["idstr"])}

    def show(request: httpx.Request) -> httpx.Response:
        found = by_id.get(request.url.params["id"])
        return httpx.Response(200, json=found or {"ok": 0, "message": "该微博不存在", "error_code": 20101})

    answers = {VISITOR: visitor_ok, SHOW: show, COMMENTS: httpx.Response(200, json=COMMENT_LIST)}
    return Routes({**answers, **overrides})


async def test_weibo_post_after_the_visitor_handshake() -> None:
    routes = routes_for(STATUS)
    result = await read(weibo.post, "https://weibo.com/1000000001/Abc123XyZ?refer_flag=1001", routes)
    assert (result.final_url, result.title, result.via) == (
        "https://weibo.com/1000000001/Abc123XyZ",
        "示例用户 的微博",
        "weibo",
    )
    assert result.images == ["https://wx1.sinaimg.cn/orj960/pic0001.jpg", "https://wx2.sinaimg.cn/orj960/pic0002.jpg"]
    lines = result.text.splitlines()
    assert lines[0] == (
        "作者 示例用户 · 2026-10-13 11:03（北京时间） · 发布于 浙江 · 来自 微博网页版 · 转发 3 · 评论 25 · 赞 100万+"
    )
    assert "今天去了新开的图书馆 http://t.cn/A6abcdEF（城市图书馆开放时间）" in lines
    assert "附图 2 张，附在后面（图 1 到图 2）" in lines
    assert "热门评论（共 25 条，按热度显示前 2 条）：" in lines
    assert "- 读者甲（来自 上海 · 赞 12 · 3 条回复）：说得好" in lines
    assert "- 读者乙（来自 江苏）：周末也开吗？ 想去" in lines
    visitor, show, comments = routes.seen
    assert (visitor.method, str(visitor.url)) == ("POST", VISITOR)
    assert b"cb=visitor_gray_callback" in visitor.content
    assert show.url.params["id"] == "Abc123XyZ"
    assert "SUB=v" in show.headers["cookie"]
    assert show.headers["referer"] == "https://weibo.com/"
    assert (comments.url.params["id"], comments.url.params["uid"]) == ("5300000000000001", "1000000001")


async def test_weibo_long_text_is_fetched_only_when_flagged() -> None:
    long_post = {**STATUS, "isLongText": True, "text_raw": "开头……"}
    routes = routes_for(
        long_post, **{LONG: httpx.Response(200, json={"ok": 1, "data": {"longTextContent": "开头，中间，结尾"}})}
    )
    result = await read(weibo.post, "https://m.weibo.cn/detail/5300000000000001", routes)
    assert "开头，中间，结尾" in result.text.splitlines()
    assert [r.url.params["id"] for r in routes.seen if str(r.url.copy_with(query=None)) == LONG] == ["Abc123XyZ"]


async def test_weibo_repost_shows_the_original_and_its_video() -> None:
    original = {
        **STATUS,
        "idstr": "5300000000000002",
        "mblogid": "Def456UvW",
        "user": {"idstr": "1000000002", "screen_name": "原作者"},
        "region_name": "",
        "text_raw": "原微博的开头……",
        "isLongText": True,
        "pic_ids": [],
        "reposts_count": 40,
        "comments_count": 5,
        "attitudes_count": 300,
        "page_info": {
            "object_type": "video",
            "object_id": "1034:1",
            "media_info": {"name": "原作者的微博视频", "duration": 65, "online_users": "2.3万次观看"},
        },
    }
    repost = {**STATUS, "text_raw": "转发微博", "pic_ids": [], "url_struct": [], "retweeted_status": original}
    routes = routes_for(
        repost, **{LONG: httpx.Response(200, json={"ok": 1, "data": {"longTextContent": "原微博的全文"}})}
    )
    result = await read(weibo.post, "https://weibo.com/1000000001/Abc123XyZ", routes)
    text = result.text
    assert text.index("转发微博") < text.index("转发的原微博：") < text.index("热门评论")
    assert "作者 原作者 · 2026-10-13 11:03（北京时间） · 来自 微博网页版 · 转发 40 · 评论 5 · 赞 300" in text
    assert "原微博的全文" in text
    assert "视频：原作者的微博视频 · 时长 1:05 · 2.3万次观看" in text
    assert "无法得知视频里具体说了什么" in text
    assert [r.url.params["id"] for r in routes.seen if str(r.url.copy_with(query=None)) == LONG] == ["Def456UvW"]


async def test_weibo_deleted_post_is_an_error() -> None:
    routes = routes_for(STATUS)
    with pytest.raises(ToolError, match="不存在或已被删除"):
        await ask(weibo.post, "https://weibo.com/1000000001/Gone12345", routes)


async def test_weibo_failed_handshake_or_status_falls_back() -> None:
    no_cookie = httpx.Response(200, text='visitor_gray_callback({"retcode":50000000});')
    routes = routes_for(STATUS, **{VISITOR: no_cookie})
    assert await ask(weibo.post, "https://weibo.com/1000000001/Abc123XyZ", routes) is None
    assert [str(r.url) for r in routes.seen] == [VISITOR]

    visitor_page = httpx.Response(200, html="<html><title>Sina Visitor System</title></html>")
    routes = routes_for(STATUS, **{SHOW: visitor_page})
    assert await ask(weibo.post, "https://weibo.com/1000000001/Abc123XyZ", routes) is None


async def test_weibo_comments_failing_or_absent_keep_the_post() -> None:
    routes = routes_for(STATUS, **{COMMENTS: httpx.Response(400, text="<h2>400 Bad Request</h2>")})
    result = await read(weibo.post, "https://weibo.com/1000000001/Abc123XyZ", routes)
    assert result.text.endswith("（评论没能读到）")

    routes = routes_for({**STATUS, "comments_count": 0})
    result = await read(weibo.post, "https://weibo.com/1000000001/Abc123XyZ", routes)
    assert result.text.endswith("（还没有评论）")
    assert COMMENTS not in [str(r.url.copy_with(query=None)) for r in routes.seen]


async def test_weibo_matches_post_urls_only() -> None:
    routes = routes_for(STATUS)
    for link, post_id in (
        ("https://weibo.com/1000000001/Abc123XyZ", "Abc123XyZ"),
        ("https://www.weibo.com/1000000001/Abc123XyZ/", "Abc123XyZ"),
        ("https://weibo.com/detail/5300000000000001", "5300000000000001"),
        ("https://m.weibo.cn/detail/5300000000000001", "5300000000000001"),
        ("https://m.weibo.cn/status/Abc123XyZ", "Abc123XyZ"),
        ("https://m.weibo.cn/1000000001/5300000000000001", "5300000000000001"),
        ("https://weibo.cn/status/Abc123XyZ", "Abc123XyZ"),
    ):
        routes.seen.clear()
        await read(weibo.post, link, routes)
        assert routes.seen[1].url.params["id"] == post_id, link
    routes.seen.clear()
    for link in (
        "https://weibo.com/",
        "https://weibo.com/u/1000000001",
        "https://weibo.com/1000000001",
        "https://weibo.com/1000000001/profile",
        "https://weibo.com/1000000001/myfollow",
        "https://weibo.com/tv/show/1034:5300000000000001",
        "https://weibo.com/ttarticle/p/show?id=2309404000000000000001",
        "https://weibo.com/hot/search",
        "https://m.weibo.cn/search?containerid=100103",
        "https://weibo.com/1000000001/Abc123XyZ/edit",
    ):
        assert await ask(weibo.post, link, routes) is None, link
    assert routes.seen == []
