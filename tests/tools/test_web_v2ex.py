"""The V2EX adapter of ``read_url``: a topic and its replies from the old JSON API instead of the Cloudflare-walled
page."""

import httpx

from tests.support.routes import Routes
from tests.support.web import ask, read
from yggdrasil.tools.web.adapters import v2ex

TOPIC_API = "https://www.v2ex.com/api/topics/show.json"
REPLIES_API = "https://www.v2ex.com/api/replies/show.json"
TOPIC = {
    "node": {"name": "create", "title": "分享创造"},
    "member": {"username": "maker"},
    "title": "做了一个把 Markdown 转成图片的小工具",
    "url": "https://www.v2ex.com/t/1000",
    "created": 1792774748,
    "content": "一个把 Markdown 转成图片的小工具。\r\n\r\nhttps://example.com/tool",
    "content_rendered": (
        "<p>一个把 Markdown 转成图片的小工具。</p>\n"
        '<p><a href="https://example.com/tool" rel="nofollow">https://example.com/tool</a></p>\n'
    ),
    "replies": 2,
    "id": 1000,
}


def reply(n: int, author: str, content: str, created: int) -> dict:
    rendered = content.replace("\r\n", "<br />")
    member = {"username": author}
    return {"member": member, "created": created, "content": content, "content_rendered": rendered, "id": 5000 + n}


REPLIES = [
    reply(1, "alice", "好用，已收藏", 1792775000),
    reply(2, "bob", "@alice 同感\r\n\r\n能开源吗？", 1792775100),
]


async def test_v2ex_topic_and_numbered_replies_from_the_api() -> None:
    routes = Routes({TOPIC_API: httpx.Response(200, json=[TOPIC]), REPLIES_API: httpx.Response(200, json=REPLIES)})
    result = await read(v2ex.topic, "https://v2ex.com/t/1000?p=2", routes)
    assert (result.final_url, result.via) == ("https://www.v2ex.com/t/1000", "v2ex")
    assert result.title == "做了一个把 Markdown 转成图片的小工具 - V2EX"
    assert result.text == (
        "做了一个把 Markdown 转成图片的小工具\n"
        "节点 分享创造 · 作者 maker · 2026-10-24 00:59（北京时间） · 2 条回复\n"
        "\n"
        "一个把 Markdown 转成图片的小工具。\n"
        "\n"
        "<https://example.com/tool>\n"
        "\n"
        "回复（共 2 条，时间为北京时间）：\n"
        "\n"
        "#1 alice（2026-10-24 01:03）：好用，已收藏\n"
        "\n"
        "#2 bob（2026-10-24 01:05）：@alice 同感\n"
        "能开源吗？"
    )
    assert sorted(str(r.url) for r in routes.seen) == [
        "https://www.v2ex.com/api/replies/show.json?topic_id=1000",
        "https://www.v2ex.com/api/topics/show.json?id=1000",
    ]


async def test_v2ex_matches_topic_urls_on_every_host_only() -> None:
    routes = Routes({TOPIC_API: httpx.Response(200, json=[TOPIC]), REPLIES_API: httpx.Response(200, json=[])})
    for link in ("https://www.v2ex.com/t/1000", "https://jp.v2ex.com/t/1000/", "https://fast.v2ex.com/t/1000"):
        await read(v2ex.topic, link, routes)
    routes.seen.clear()
    for link in (
        "https://www.v2ex.com/",
        "https://www.v2ex.com/go/create",
        "https://www.v2ex.com/member/maker",
        "https://www.v2ex.com/t/abc",
        "https://www.v2ex.com/t/1000/edit",
    ):
        assert await ask(v2ex.topic, link, routes) is None, link
    assert routes.seen == []


async def test_v2ex_empty_topic_list_falls_back() -> None:
    # Missing topics and topics in nodes that need a login both answer [].
    routes = Routes({TOPIC_API: httpx.Response(200, json=[]), REPLIES_API: httpx.Response(200, json=[])})
    assert await ask(v2ex.topic, "https://www.v2ex.com/t/999999999", routes) is None


async def test_v2ex_topic_survives_failed_replies() -> None:
    routes = Routes(
        {
            TOPIC_API: httpx.Response(200, json=[TOPIC]),
            REPLIES_API: httpx.Response(522, html="<title>v2ex.com | 522: Connection timed out</title>"),
        }
    )
    result = await read(v2ex.topic, "https://www.v2ex.com/t/1000", routes)
    assert "一个把 Markdown 转成图片的小工具。" in result.text
    assert result.text.endswith("（回复没能读到，只有主题内容）")


def test_v2ex_caps_replies_and_says_so() -> None:
    replies = [reply(n, f"user{n}", f"第 {n} 楼", 1792775000 + n) for n in range(1, 206)]
    text = v2ex.format_v2ex({**TOPIC, "replies": 205}, replies)
    assert "回复（共 205 条，只显示前 200 楼，时间为北京时间）：" in text
    assert "\n\n#200 user200（2026-10-24 01:06）：第 200 楼\n\n" in text
    assert "#201" not in text
    assert text.endswith("（后面还有 5 条回复没有显示）")
