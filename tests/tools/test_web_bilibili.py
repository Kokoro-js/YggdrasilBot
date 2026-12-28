"""The Bilibili adapter of ``read_url``: videos with their subtitles, articles, opus posts and dynamics from the
public APIs, short links."""

import json
from typing import Any

import httpx
import pytest

from tests.support.routes import Answer, Routes
from tests.support.web import ask, read
from yggdrasil.tools.errors import ToolError
from yggdrasil.tools.web import Extracted
from yggdrasil.tools.web.adapters import bilibili
from yggdrasil.tools.web.model import API_USER_AGENT

VIEW_API = "https://api.bilibili.com/x/web-interface/view"
SUBTITLES_API = "https://api.bilibili.com/x/v2/dm/view"
ARTICLE_API = "https://api.bilibili.com/x/article/view"
OPUS_API = "https://api.bilibili.com/x/polymer/web-dynamic/v1/opus/detail"
DYNAMIC_API = "https://api.bilibili.com/x/polymer/web-dynamic/v1/detail"


async def test_bilibili_video_uses_public_api() -> None:
    payload = {
        "code": 0,
        "data": {
            "bvid": "BV1xx411c7mD",
            "title": "字幕君交流场所",
            "owner": {"name": "碧诗"},
            "pubdate": 1252458549,
            "duration": 2055,
            "desc": "www",
            "stat": {"view": 5538888, "danmaku": 129000, "like": 277000},
            "pages": [{"page": 1, "part": "P1", "duration": 1000}, {"page": 2, "part": "P2", "duration": 1055}],
        },
    }
    routes = Routes({VIEW_API: httpx.Response(200, json=payload)})
    result = await read(bilibili.page, "https://www.bilibili.com/video/BV1xx411c7mD/?p=1", routes)
    assert routes.seen[0].url.params["bvid"] == "BV1xx411c7mD"
    assert "Mozilla" not in routes.seen[0].headers["user-agent"]
    assert result.title == "字幕君交流场所"
    assert result.final_url == "https://www.bilibili.com/video/BV1xx411c7mD"
    assert "UP主：碧诗" in result.text
    assert "时长：34:15" in result.text
    assert "播放 553.9万" in result.text
    assert "P2 P2（17:35）" in result.text


async def test_bilibili_deleted_video_raises() -> None:
    routes = Routes({VIEW_API: httpx.Response(200, json={"code": -404, "message": "啥都木有"})})
    with pytest.raises(ToolError, match="不存在"):
        await ask(bilibili.video, "https://www.bilibili.com/video/BV1GJ411x7h7", routes)


async def test_bilibili_risk_control_falls_back_to_generic() -> None:
    routes = Routes({VIEW_API: httpx.Response(412, html="<html>blocked</html>")})
    assert await ask(bilibili.video, "https://www.bilibili.com/video/BV1GJ411x7h7", routes) is None


async def test_b23_short_link_resolves_to_target() -> None:
    target = "https://www.bilibili.com/video/BV1xx411c7mD?share_source=qq"
    routes = Routes({"b23.tv": httpx.Response(302, headers={"Location": target})})
    assert await ask(bilibili.short_link, "https://b23.tv/abcd123", routes) == target


# --------------------------------------------------------------------------- subtitles

BILI_VIEW: dict[str, Any] = {
    "code": 0,
    "data": {
        "bvid": "BV1xx411c7mD",
        "aid": 99,
        "cid": 111,
        "title": "测试视频",
        "owner": {"name": "UP"},
        "stat": {},
        "pages": [{"page": 1, "part": "上", "cid": 111, "duration": 60}, {"page": 2, "part": "下", "cid": 222}],
        "subtitle": {"list": []},
    },
}


def _bili_routes(dm_view: Answer, view: dict[str, Any] = BILI_VIEW) -> Routes:
    return Routes({VIEW_API: httpx.Response(200, json=view), SUBTITLES_API: dm_view})


async def test_bilibili_subtitles_become_a_timed_transcript() -> None:
    def dm_view(request: httpx.Request) -> httpx.Response:
        assert (request.url.params["oid"], request.url.params["pid"]) == ("222", "99")  # the ?p=2 part
        tracks = [
            {
                "lan": "ai-zh",
                "lan_doc": "中文（自动生成）",
                "type": 1,
                "ai_type": 0,
                "subtitle_url": "//sub.example.com/ai",
            },
            {
                "lan": "zh-CN",
                "lan_doc": "中文（中国）",
                "type": 0,
                "ai_type": 0,
                "subtitle_url": "http://sub.example.com/cc",
            },
        ]
        return httpx.Response(200, json={"code": 0, "data": {"subtitle": {"subtitles": tracks}}})

    def subtitle(request: httpx.Request) -> httpx.Response:
        assert request.url.scheme == "https"
        cues = [
            {"from": 0, "content": "第一句"},
            {"from": 30.5, "content": "第二句\n"},
            {"from": 61, "content": "第三句"},
        ]
        return httpx.Response(200, json={"body": cues})

    routes = _bili_routes(dm_view)
    routes.answers["https://sub.example.com/cc"] = subtitle
    result = await read(bilibili.video, "https://www.bilibili.com/video/BV1xx411c7mD?p=2", routes)
    assert result.final_url == "https://www.bilibili.com/video/BV1xx411c7mD?p=2"
    assert result.text.endswith("字幕（P2 · 中文（中国））：\n\n[0:00] 第一句 第二句\n\n[1:01] 第三句")
    assert "https://sub.example.com/ai" not in [str(r.url) for r in routes.seen]  # uploaded subtitles win over AI
    assert all(r.headers["user-agent"] == API_USER_AGENT for r in routes.seen)


async def test_bilibili_part_number_out_of_range_reads_the_first_part() -> None:
    def dm_view(request: httpx.Request) -> httpx.Response:
        assert request.url.params["oid"] == "111"
        return httpx.Response(200, json={"code": 0, "data": {"subtitle": {"subtitles": []}}})

    routes = _bili_routes(dm_view)
    result = await read(bilibili.video, "https://www.bilibili.com/video/BV1xx411c7mD?p=9", routes)
    assert result.final_url == "https://www.bilibili.com/video/BV1xx411c7mD"


@pytest.mark.parametrize(
    ("dm_view", "listed", "note"),
    [
        (httpx.Response(200, json={"code": 0, "data": {"subtitle": {"subtitles": []}}}), [], "这个视频没有字幕"),
        (
            httpx.Response(200, json={"code": 0, "data": {"subtitle": {"subtitles": []}}}),
            [{"lan": "zh-CN", "subtitle_url": ""}],
            "这个视频有字幕，但 B 站要求登录才能读取",
        ),
        (httpx.Response(412, html="<html>blocked</html>"), [], "字幕读取失败"),
    ],
)
async def test_bilibili_without_subtitles_says_why(dm_view: httpx.Response, listed: list, note: str) -> None:
    view = {**BILI_VIEW, "data": {**BILI_VIEW["data"], "subtitle": {"list": listed}}}
    routes = _bili_routes(dm_view, view)
    result = await read(bilibili.video, "https://www.bilibili.com/video/BV1xx411c7mD", routes)
    assert result.text.endswith(f"（{note}，只有标题和简介，无法得知视频里具体说了什么）")


# --------------------------------------------------------------------------- articles, opus posts and dynamics

POST_ID = "1100000000000000001"
STAMP = 1795679476  # 2026-11-26 15:51 in China


def word(text: str, *, bold: bool = False) -> dict:
    return {"type": "TEXT_NODE_TYPE_WORD", "word": {"words": text, "font_size": 17, "style": {"bold": bold}}}


def para(*nodes: dict) -> dict:
    return {"para_type": 1, "text": {"nodes": list(nodes)}}


def opus_item(paragraphs: list[dict], *, title: str | None = "周末折纸记录") -> dict:
    """An opus API ``item`` (also the ``detail`` in the opus page's data)."""
    modules: list[dict] = [
        {
            "module_type": "MODULE_TYPE_AUTHOR",
            "module_author": {"name": "纸鹤工坊", "mid": 10001, "pub_ts": str(STAMP)},
        },
        {"module_type": "MODULE_TYPE_TOPIC", "module_topic": {"id": 7, "name": "手工"}},
        {"module_type": "MODULE_TYPE_CONTENT", "module_content": {"paragraphs": paragraphs}},
        {
            "module_type": "MODULE_TYPE_STAT",
            "module_stat": {
                "like": {"count": 12000, "hidden": False},
                "coin": {"count": 0, "hidden": True},
                "comment": {"count": 34, "hidden": False},
            },
        },
    ]
    if title is not None:
        modules.insert(0, {"module_type": "MODULE_TYPE_TITLE", "module_title": {"text": title}})
    return {"id_str": POST_ID, "type": 1, "basic": {"comment_type": 11, "rid_str": "100001"}, "modules": modules}


def opus_answer(item: dict | None, fallback: dict | None = None) -> httpx.Response:
    return httpx.Response(200, json={"code": 0, "message": "0", "data": {"item": item, "fallback": fallback}})


def dynamic_answer(item: dict) -> httpx.Response:
    return httpx.Response(200, json={"code": 0, "message": "0", "data": {"item": item}})


def risk_control(code: int = -352) -> httpx.Response:
    return httpx.Response(200, json={"code": code, "message": str(code)})


def page_html(state: dict) -> str:
    return f"<html><script>window.__INITIAL_STATE__={json.dumps(state)};(function(){{}}());</script></html>"


def editor_para(kind: int, text: str, **fmt: Any) -> dict:
    """A paragraph of the article API, in the article editor's format."""
    return {"para_type": kind, "format": fmt, "text": {"nodes": [{"node_type": 1, "word": {"words": text}}]}}


ARTICLE: dict[str, Any] = {
    "code": 0,
    "data": {
        "id": 123,
        "title": "折纸入门",
        "author": {"mid": 10001, "name": "纸鹤工坊"},
        "publish_time": STAMP,
        "stats": {"view": 25000, "like": 300, "coin": 20, "favorite": 50, "reply": 12, "share": 3},
        "categories": [{"id": 3, "name": "生活"}, {"id": 15, "name": "手工"}],
        "tags": [{"tid": 1, "name": "折纸"}],
        "list": {"id": 9, "name": "折纸笔记"},
        "image_urls": ["https://i0.hdslb.com/bfs/article/cover.jpg"],
        "content": "<p>准备材料</p><p>正方形彩纸</p>",
        "opus": {
            "content": {
                "paragraphs": [
                    {"para_type": 1, "format": {"indent": {}}, "text": {}},
                    editor_para(9, "准备材料", heading_type=2),
                    editor_para(6, "正方形彩纸", list_format={"level": 1, "order": 1, "theme": "dot"}),
                    editor_para(6, "一把尺子", list_format={"level": 1, "order": 2, "theme": "dot"}),
                    {"para_type": 2, "pic": {"pics": [{"url": "http://i0.hdslb.com/bfs/new_dyn/step1.jpg"}]}},
                    editor_para(4, "先对折"),
                    editor_para(4, "再展开"),
                    {"para_type": 8, "code": {"lang": "python", "content": "fold(paper, times=2)\n"}},
                    {
                        "para_type": 1,
                        "text": {
                            "nodes": [
                                {"node_type": 1, "word": {"words": "做完记得告诉 "}},
                                {"node_type": 3, "link": {"show_text": "@纸鹤工坊", "link_type": 13}},
                            ]
                        },
                    },
                ]
            }
        },
    },
}


async def test_bilibili_article_from_the_article_api() -> None:
    routes = Routes({ARTICLE_API: httpx.Response(200, json=ARTICLE)})
    result = await read(bilibili.page, "https://www.bilibili.com/read/cv123?from=search", routes)
    assert (result.final_url, result.title, result.via) == (
        "https://www.bilibili.com/read/cv123",
        "折纸入门",
        "bilibili",
    )
    assert routes.seen[0].headers["user-agent"] == API_USER_AGENT
    head, body = result.text.split("\n\n", 1)
    assert head.splitlines() == [
        "折纸入门",
        "作者 纸鹤工坊 · 2026-11-26 15:51（北京时间） · 阅读 2.5万 · 点赞 300 · 投币 20 · 收藏 50 · 评论 12",
        "分类：生活 / 手工",
        "标签：折纸",
        "文集：折纸笔记",
        "链接：https://www.bilibili.com/read/cv123",
    ]
    assert body.startswith("## 准备材料\n\n- 正方形彩纸\n- 一把尺子\n\n[图片]\n\n> 先对折\n>\n> 再展开\n\n")
    assert "```python\nfold(paper, times=2)\n```" in body
    assert body.endswith("做完记得告诉 @纸鹤工坊")
    assert result.images == ["https://i0.hdslb.com/bfs/new_dyn/step1.jpg"]


def test_bilibili_article_without_paragraphs_reads_its_html_and_shows_the_cover() -> None:
    data = {**ARTICLE["data"], "opus": {"content": {}}, "content": "<h1>准备材料</h1><p>正方形彩纸</p>"}
    _, text, images = bilibili.format_bilibili_article(data, "https://www.bilibili.com/read/cv123")
    assert text.endswith("# 准备材料\n\n正方形彩纸")
    assert images == ["https://i0.hdslb.com/bfs/article/cover.jpg"]


async def test_bilibili_page_matches_articles_posts_and_dynamics_only() -> None:
    routes = Routes(
        {ARTICLE_API: httpx.Response(200, json=ARTICLE), OPUS_API: opus_answer(opus_item([para(word("正文"))]))}
    )
    cases = {
        "https://www.bilibili.com/read/cv123": (ARTICLE_API, "123"),
        "https://bilibili.com/read/CV0123/": (ARTICLE_API, "123"),
        "https://www.bilibili.com/read/mobile/123": (ARTICLE_API, "123"),
        "https://m.bilibili.com/read/mobile?id=123&share_source=qq": (ARTICLE_API, "123"),
        f"https://www.bilibili.com/opus/{POST_ID}": (OPUS_API, POST_ID),
        f"https://m.bilibili.com/opus/{POST_ID}/?spm_id_from=333": (OPUS_API, POST_ID),
        f"https://t.bilibili.com/{POST_ID}?share_source=qq": (OPUS_API, POST_ID),
        f"https://m.bilibili.com/dynamic/{POST_ID}": (OPUS_API, POST_ID),
    }
    async with routes.client() as client:
        for link, (api, wanted) in cases.items():
            routes.seen.clear()
            assert isinstance(await bilibili.page(client, httpx.URL(link)), Extracted), link
            assert [(str(r.url.copy_with(query=None)), r.url.params["id"]) for r in routes.seen] == [(api, wanted)]
        routes.seen.clear()
        for link in (
            "https://www.bilibili.com/",
            "https://www.bilibili.com/read/home",
            "https://www.bilibili.com/read/cvabc",
            "https://www.bilibili.com/read/cv1234567890123456789",
            "https://www.bilibili.com/read/mobile?id=abc",
            "https://www.bilibili.com/read/cv123/comments",
            "https://www.bilibili.com/opus/abc",
            "https://www.bilibili.com/opus/12345678901234567890",
            "https://t.bilibili.com/",
            "https://t.bilibili.com/topic/123",
            "https://space.bilibili.com/10001/dynamic",
            "https://www.bilibili.com/anime/",
        ):
            assert await bilibili.page(client, httpx.URL(link)) is None, link
    assert routes.seen == []


@pytest.mark.parametrize(
    ("link", "answers", "error"),
    [
        ("https://www.bilibili.com/read/cv999", {ARTICLE_API: risk_control(-404)}, "专栏文章不存在"),
        (
            "https://www.bilibili.com/read/cv999",
            {ARTICLE_API: httpx.Response(200, json={"code": 0, "message": "0", "data": None})},
            "专栏文章不存在",
        ),
        (
            "https://www.bilibili.com/read/cv999",
            {
                ARTICLE_API: risk_control(-412),
                "https://www.bilibili.com/read/cv999": httpx.Response(200, html="<p>什么都没找到</p>"),
            },
            "专栏文章不存在",
        ),
        (
            f"https://www.bilibili.com/opus/{POST_ID}",
            {
                OPUS_API: risk_control(-352),
                DYNAMIC_API: risk_control(-352),
                f"https://www.bilibili.com/opus/{POST_ID}": httpx.Response(404, html="<title>出错啦!</title>"),
            },
            "动态不存在",
        ),
        (f"https://t.bilibili.com/{POST_ID}", {OPUS_API: risk_control(4101105)}, "动态不存在"),
        (
            f"https://www.bilibili.com/opus/{POST_ID}",
            {OPUS_API: risk_control(-352), DYNAMIC_API: risk_control(4101105)},
            "动态不存在",
        ),
    ],
)
async def test_bilibili_missing_article_or_post_raises(link: str, answers: dict, error: str) -> None:
    with pytest.raises(ToolError, match=error):
        await ask(bilibili.page, link, Routes(answers))


async def test_bilibili_rate_limited_article_is_read_from_its_opus_page() -> None:
    opus_page = f"https://www.bilibili.com/opus/{POST_ID}"
    routes = Routes(
        {
            ARTICLE_API: risk_control(-509),
            "https://www.bilibili.com/read/cv123": httpx.Response(301, headers={"Location": opus_page}),
            opus_page: httpx.Response(200, html=page_html({"id": POST_ID, "detail": opus_item([para(word("正文"))])})),
        }
    )
    result = await read(bilibili.page, "https://www.bilibili.com/read/cv123", routes)
    assert (result.final_url, result.title) == ("https://www.bilibili.com/read/cv123", "周末折纸记录")
    assert result.text.endswith("\n\n正文")
    assert [str(r.url.copy_with(query=None)) for r in routes.seen] == [
        ARTICLE_API,
        "https://www.bilibili.com/read/cv123",
        opus_page,
    ]
    assert routes.seen[1].headers["user-agent"] != API_USER_AGENT  # the page answers honest clients with a captcha


DRAW_DYNAMIC: dict[str, Any] = {
    "id_str": POST_ID,
    "type": "DYNAMIC_TYPE_DRAW",
    "basic": {"rid_str": "100001", "comment_type": 11},
    "modules": {
        "module_author": {"name": "纸鹤工坊", "pub_ts": STAMP},
        "module_dynamic": {
            "desc": None,
            "major": {
                "type": "MAJOR_TYPE_OPUS",
                "opus": {
                    "jump_url": f"//www.bilibili.com/opus/{POST_ID}",
                    "summary": {
                        "text": "今天折了五只纸鹤 [笑]",
                        "rich_text_nodes": [
                            {"type": "RICH_TEXT_NODE_TYPE_TEXT", "text": "今天折了五只纸鹤 "},
                            {"type": "RICH_TEXT_NODE_TYPE_EMOJI", "text": "[笑]", "emoji": {"icon_url": "x"}},
                        ],
                        "has_more": False,
                    },
                    "pics": [{"url": f"http://i0.hdslb.com/bfs/new_dyn/crane{n}.png"} for n in range(1, 6)],
                },
            },
        },
        "module_stat": {"like": {"count": 8}, "comment": {"count": 2}, "forward": {"count": 1}},
    },
}


async def test_bilibili_post_reads_the_dynamic_api_when_the_opus_api_is_risk_controlled() -> None:
    routes = Routes({OPUS_API: risk_control(-352), DYNAMIC_API: dynamic_answer(DRAW_DYNAMIC)})
    result = await read(bilibili.page, f"https://www.bilibili.com/opus/{POST_ID}", routes)
    assert [str(r.url.copy_with(query=None)) for r in routes.seen] == [OPUS_API, DYNAMIC_API]
    assert all(r.headers["user-agent"] == API_USER_AGENT for r in routes.seen)
    assert (result.final_url, result.title) == (f"https://t.bilibili.com/{POST_ID}", "纸鹤工坊的动态")
    assert result.text.splitlines()[1] == "作者 纸鹤工坊 · 2026-11-26 15:51（北京时间） · 点赞 8 · 评论 2 · 转发 1"
    assert result.text.endswith("今天折了五只纸鹤 [笑]\n\n[图片 ×5]")
    assert result.images == [f"https://i0.hdslb.com/bfs/new_dyn/crane{n}.png" for n in range(1, 5)]


async def test_bilibili_post_falls_back_to_its_page_then_to_the_generic_reader() -> None:
    opus_page = f"https://www.bilibili.com/opus/{POST_ID}"
    blocked = httpx.Response(412, html="<html>blocked</html>")
    state = {"id": POST_ID, "detail": opus_item([para(word("正文"))])}
    routes = Routes(
        {OPUS_API: blocked, DYNAMIC_API: risk_control(-352), opus_page: httpx.Response(200, html=page_html(state))}
    )
    result = await read(bilibili.page, f"https://t.bilibili.com/{POST_ID}", routes)
    assert result.final_url == opus_page
    assert result.text.endswith("\n\n正文")
    assert [str(r.url.copy_with(query=None)) for r in routes.seen] == [OPUS_API, DYNAMIC_API, opus_page]
    routes.answers[opus_page] = httpx.Response(200, html="<title>验证码_哔哩哔哩</title>")
    assert await ask(bilibili.page, f"https://t.bilibili.com/{POST_ID}", routes) is None


async def test_bilibili_repost_shows_the_original_and_its_video() -> None:
    repost = {
        "id_str": "1100000000000000002",
        "type": "DYNAMIC_TYPE_FORWARD",
        "modules": {
            "module_author": {"name": "路过的读者", "pub_ts": str(STAMP)},
            "module_dynamic": {
                "desc": {
                    "text": "推荐一下 网页链接",
                    "rich_text_nodes": [
                        {"type": "RICH_TEXT_NODE_TYPE_TEXT", "text": "推荐一下 "},
                        {"type": "RICH_TEXT_NODE_TYPE_WEB", "text": "网页链接", "jump_url": "https://example.com/n"},
                    ],
                },
                "major": None,
            },
            "module_stat": {"like": {"count": 5}, "comment": {"count": 1}, "forward": {"count": 0}},
        },
        "orig": {
            "id_str": POST_ID,
            "type": "DYNAMIC_TYPE_AV",
            "modules": {
                "module_author": {"name": "纸鹤工坊", "pub_ts": str(STAMP - 3600)},
                "module_dynamic": {
                    "desc": None,
                    "major": {
                        "type": "MAJOR_TYPE_ARCHIVE",
                        "archive": {
                            "bvid": "BV1xx411c7mD",
                            "title": "纸鹤的十种折法",
                            "desc": "从基础到进阶",
                            "duration_text": "12:34",
                            "jump_url": "//www.bilibili.com/video/BV1xx411c7mD",
                        },
                    },
                },
            },
        },
    }
    routes = Routes(
        {OPUS_API: opus_answer(None, {"type": 1, "id": "1100000000000000002"}), DYNAMIC_API: dynamic_answer(repost)}
    )
    result = await read(bilibili.page, "https://t.bilibili.com/1100000000000000002", routes)
    assert result.title == "路过的读者转发的动态"
    assert result.text.split("\n\n", 1)[1] == (
        "推荐一下 [网页链接](https://example.com/n)\n"
        "\n"
        "转发的原动态：\n"
        "作者 纸鹤工坊 · 2026-11-26 14:51（北京时间）\n"
        f"链接：https://t.bilibili.com/{POST_ID}\n"
        "\n"
        "视频：纸鹤的十种折法（12:34）\n"
        "链接：https://www.bilibili.com/video/BV1xx411c7mD\n"
        "简介：从基础到进阶"
    )


async def test_bilibili_article_dynamic_is_read_from_the_article_api() -> None:
    article_dynamic = {**DRAW_DYNAMIC, "type": "DYNAMIC_TYPE_ARTICLE", "basic": {"rid_str": "123", "comment_type": 12}}
    routes = Routes(
        {
            OPUS_API: risk_control(-352),
            DYNAMIC_API: dynamic_answer(article_dynamic),
            ARTICLE_API: httpx.Response(200, json=ARTICLE),
        }
    )
    result = await read(bilibili.page, f"https://t.bilibili.com/{POST_ID}", routes)
    assert result.final_url == "https://www.bilibili.com/read/cv123"
    assert routes.seen[-1].url.params["id"] == "123"


def test_bilibili_opus_body_becomes_markdown() -> None:
    paragraphs = [
        para(word("开场白，"), word("重点在这里", bold=True)),
        {"para_type": 8, "heading": {"level": 2, "nodes": [word("第一步", bold=True)]}},
        {"para_type": 2, "pic": {"pics": [{"url": "http://i0.hdslb.com/a.jpg"}, {"url": "//i0.hdslb.com/b.jpg"}]}},
        {
            "para_type": 5,
            "list": {
                "style": 1,
                "children": [
                    {"level": 1, "order": 1, "children": [para(word("对折"))]},
                    {"level": 2, "order": 2, "children": [para(word("压平"))]},
                ],
            },
        },
        {"para_type": 4, "blockquote": {"children": [para(word("熟能生巧")), para(word("多练"))]}},
        {"para_type": 7, "code": {"lang": "language-markdown", "content": "```\nfold()\n```"}},
        {"para_type": 3, "line": {"pic": {"url": "https://i0.hdslb.com/line.png"}}},
        {
            "para_type": 6,
            "link_card": {
                "card": {
                    "type": "LINK_CARD_TYPE_UGC",
                    "ugc": {"title": "纸鹤教程", "jump_url": "https://www.bilibili.com/video/BV1xx411c7mD"},
                }
            },
        },
        para(
            {"type": "TEXT_NODE_TYPE_FORMULA", "formula": {"latex_content": "a^2+b^2=c^2"}},
            {"type": "TEXT_NODE_TYPE_RICH", "rich": {"type": "RICH_TEXT_NODE_TYPE_EMOJI", "text": "[doge]"}},
        ),
        {"para_type": 2, "pic": {"pics": [{"url": f"https://i0.hdslb.com/{n}.jpg"} for n in "cde"]}},
    ]
    title, text, images = bilibili.format_bilibili_opus(
        opus_item(paragraphs), f"https://www.bilibili.com/opus/{POST_ID}"
    )
    assert title == "周末折纸记录"
    assert text.split("\n\n", 1)[0].splitlines() == [
        "周末折纸记录",
        "作者 纸鹤工坊 · 2026-11-26 15:51（北京时间） · 点赞 1.2万 · 评论 34",
        "话题：手工",
        f"链接：https://www.bilibili.com/opus/{POST_ID}",
    ]
    assert text.split("\n\n")[1:] == [
        "开场白，**重点在这里**",
        "## 第一步",
        "[图片 ×2]",
        "1. 对折\n  2. 压平",
        "> 熟能生巧\n>\n> 多练",
        "````markdown\n```\nfold()\n```\n````",
        "---",
        "视频：纸鹤教程\n链接：https://www.bilibili.com/video/BV1xx411c7mD",
        "$a^2+b^2=c^2$[doge]",
        "[图片 ×3]",
    ]
    assert images == [
        "https://i0.hdslb.com/a.jpg",
        "https://i0.hdslb.com/b.jpg",
        "https://i0.hdslb.com/c.jpg",
        "https://i0.hdslb.com/d.jpg",
    ]


def test_bilibili_post_without_title_or_body_says_whose_it_is() -> None:
    item = opus_item([], title=None)
    item["modules"].append({"module_type": "MODULE_TYPE_BLOCKED", "module_blocked": {"hint_message": "充电专属\n加入"}})
    title, text, _ = bilibili.format_bilibili_opus(item, f"https://www.bilibili.com/opus/{POST_ID}")
    assert title == "纸鹤工坊的动态"
    assert text.endswith("（正文不公开：充电专属 加入）")


def test_bilibili_formatters_survive_odd_data() -> None:
    deep: dict = para(word("底"))
    for _ in range(50):
        deep = {"para_type": 4, "blockquote": {"children": [deep]}}
    odd_paragraphs = [
        None,
        "x",
        {"para_type": [1]},
        {"para_type": 5, "list": {"children": "x", "style": [1]}},
        {"para_type": 5, "list": {"children": [{"level": 10**30, "order": 10**30, "children": [para(word("项"))]}]}},
        {"para_type": 6, "link_card": {"card": {"type": ["x"]}}},
        {"para_type": 7, "code": {"lang": "a b`", "content": 5}},
        {"para_type": 8, "heading": {"level": True, "nodes": [{"word": {"words": None, "style": []}}]}},
        {"para_type": 2, "pic": {"pics": [{"url": "javascript:alert(1)"}, {"url": None}]}},
        para({"type": "TEXT_NODE_TYPE_RICH", "rich": {"type": {}, "text": "链接", "jump_url": 5}}),
        deep,
    ]
    item = {
        "modules": [
            None,
            {"module_author": {"name": 5, "pub_ts": "9" * 30}},
            {"module_stat": {"like": {"count": 10**20}, "comment": {"count": True}}},
            {"module_content": {"paragraphs": odd_paragraphs}},
        ]
    }
    title, text, images = bilibili.format_bilibili_opus(item, f"https://www.bilibili.com/opus/{POST_ID}")
    assert title == "未知的动态"
    assert "- 项" in text
    assert "底" not in text  # nesting this deep is no real post
    assert images == []
    dynamic = {
        "type": "DYNAMIC_TYPE_FORWARD",
        "modules": {"module_author": [], "module_dynamic": {"major": {"type": 5}, "additional": {"type": "X"}}},
        "orig": {"id_str": "../1", "modules": {"module_dynamic": {"major": {"type": "MAJOR_TYPE_LIVE_RCMD"}}}},
    }
    title, text, _ = bilibili.format_bilibili_dynamic(dynamic, f"https://t.bilibili.com/{POST_ID}")
    assert title == "未知转发的动态"
    assert text.endswith("转发的原动态：\n\n（原动态没有文字）")
    article = {
        "title": None,
        "stats": [],
        "categories": "x",
        "publish_time": -1,
        "opus": {"content": {"paragraphs": 1}},
    }
    assert bilibili.format_bilibili_article(article, "https://www.bilibili.com/read/cv1")[0] == "B 站专栏"
