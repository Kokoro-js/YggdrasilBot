"""The Baidu Tieba adapter of ``read_url``: a page of a thread from the mobile site's JSON endpoint instead of the
login prompt the thread page shows."""

import httpx
import pytest

from tests.support.routes import Routes
from tests.support.web import ask, read
from yggdrasil.tools.errors import ToolError
from yggdrasil.tools.web.adapters import tieba

PB_DATA = "https://tieba.baidu.com/mg/p/getPbData"
POSTER = {"id": 1001, "name": "maker", "name_show": "maker", "show_nickname": "做东西的人"}
GUEST = {"id": 2002, "name": "", "name_show": "贴吧用户_abc", "show_nickname": "路过的"}
TITLE = "自己做了一个木头书架"


def text(value: str) -> dict:
    return {"type": 0, "text": value}


def image(src: str, origin: str = "") -> dict:
    return {"type": 3, "src": src, "origin_src": origin, "bsize": "560,400"}


def post(floor: int, author: dict, content: list, **extra: object) -> dict:
    title = TITLE if floor == 1 else f"回复：{TITLE}"
    return {
        "floor": floor,
        "author": author,
        "content": content,
        "time": 1792774748 + floor * 60,
        "title": title,
        **extra,
    }


FIRST = post(
    1,
    POSTER,
    [
        text("用了三块松木板<br/>周末两天做完"),
        image("http://tiebapic.example/1s.jpg", "http://tiebapic.example/1.jpg"),
        image("http://tiebapic.example/2.jpg", "2048"),  # origin_src is sometimes just the file size
        *(image(f"http://tiebapic.example/{n}.jpg") for n in range(3, 7)),
    ],
)
GUEST_REPLY = post(
    2,
    GUEST,
    [text("做得真好")],
    sub_post_number=5,
    sub_post_list=[
        {"author": POSTER, "content": [text("谢谢")]},
        {"author": GUEST, "content": [text("回复 "), {"type": 4, "text": "做东西的人", "uid": 1001}, text(" :不客气")]},
    ],
)
POSTER_REPLY = post(4, POSTER, [text("补一张背面")])


def answer(posts: list, page: int = 1, total_page: int = 2, errno: int = 0) -> dict:
    return {
        "errno": errno,
        "errmsg": "成功",
        "data": {
            "forum": {"id": 1, "name": "木工"},
            "thread": {"id": 1234567, "reply_num": 42},
            "page": {"current_page": page, "page_size": 30, "total_page": total_page, "has_more": int(page < 2)},
            "post_list": posts,
        },
    }


def by_page(pages: dict[tuple[str, str], dict]) -> Routes:
    """The endpoint answering by ``(pn, rn)``."""

    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=pages[(request.url.params["pn"], request.url.params["rn"])])

    return Routes({PB_DATA: handle})


async def test_tieba_first_page_with_floors_replies_and_next_page() -> None:
    routes = by_page({("1", "30"): answer([FIRST, GUEST_REPLY, POSTER_REPLY])})
    result = await read(tieba.thread, "https://tieba.baidu.com/p/1234567?share=9105&fr=sharewise&see_lz=0", routes)
    assert (result.final_url, result.via) == ("https://tieba.baidu.com/p/1234567", "tieba")
    assert result.title == f"{TITLE} - 木工吧"
    assert result.text.startswith(
        f"{TITLE}\n木工吧 · 楼主 做东西的人 · 发帖 2026-10-24 01:00（北京时间） · 42 条回复 · 第 1/2 页\n"
    )
    assert "#1 做东西的人（楼主） · 2026-10-24 01:00\n用了三块松木板\n周末两天做完[图片][图片]" in result.text
    assert (
        "#2 路过的 · 2026-10-24 01:01\n做得真好\n楼中楼 5 条，这里显示前 2 条：\n"
        "  ↳ 做东西的人：谢谢\n  ↳ 路过的：回复 做东西的人 :不客气"
    ) in result.text
    assert "#4 做东西的人（楼主）" in result.text
    assert result.text.endswith("（共 2 页，每页 30 楼；下一页：https://tieba.baidu.com/p/1234567?pn=2）")
    # The first floor's pictures, full size where the endpoint has it, four at most.
    assert result.images == [
        "http://tiebapic.example/1.jpg",
        "http://tiebapic.example/2.jpg",
        "http://tiebapic.example/3.jpg",
        "http://tiebapic.example/4.jpg",
    ]
    [request] = routes.seen
    assert request.url.params["kz"] == "1234567"
    assert "iPhone" in request.headers["User-Agent"]


async def test_tieba_later_page_reads_the_first_floor_for_title_and_poster() -> None:
    routes = by_page(
        {
            ("2", "30"): answer([post(31, POSTER, [text("第二页")]), post(32, GUEST, [text("插楼")])], page=2),
            ("1", "1"): answer([FIRST]),
        }
    )
    result = await read(tieba.thread, "https://c.tieba.baidu.com/p/1234567?pn=2", routes)
    assert result.final_url == "https://tieba.baidu.com/p/1234567?pn=2"
    assert result.title == f"{TITLE} - 木工吧"
    assert "楼主 做东西的人" in result.text
    assert "第 2/2 页" in result.text
    assert "#31 做东西的人（楼主）" in result.text
    assert "#32 路过的 ·" in result.text
    assert "#1 " not in result.text
    assert "下一页" not in result.text
    assert result.images == []
    assert sorted((r.url.params["pn"], r.url.params["rn"]) for r in routes.seen) == [("1", "1"), ("2", "30")]


async def test_tieba_see_lz_keeps_the_posters_floors_of_the_page() -> None:
    routes = by_page({("1", "30"): answer([FIRST, GUEST_REPLY, POSTER_REPLY])})
    result = await read(tieba.thread, "https://wapp.baidu.com/p/1234567?see_lz=1", routes)
    assert result.final_url == "https://tieba.baidu.com/p/1234567?see_lz=1"
    assert "楼主发的 2 层" in result.text
    assert "#1 做东西的人（楼主）" in result.text
    assert "#4 做东西的人（楼主）" in result.text
    assert "#2 " not in result.text
    assert result.text.endswith("下一页：https://tieba.baidu.com/p/1234567?see_lz=1&pn=2）")


async def test_tieba_floor_link_marks_the_floor_when_it_is_on_the_page() -> None:
    routes = by_page({("1", "30"): answer([FIRST, GUEST_REPLY | {"id": 149876543210}, POSTER_REPLY])})
    result = await read(tieba.thread, "https://tieba.baidu.com/p/1234567?pid=149876543210&cid=0", routes)
    assert "（链接指向的是第 2 楼，下面标了【链接指向这一楼】）" in result.text
    assert "#2 路过的【链接指向这一楼】 ·" in result.text
    assert "可能在别的页" not in result.text


async def test_tieba_floor_link_says_the_floor_may_be_on_another_page() -> None:
    routes = by_page({("1", "30"): answer([FIRST, GUEST_REPLY, POSTER_REPLY])})
    result = await read(tieba.thread, "https://tieba.baidu.com/p/1234567?pid=149876543210&cid=0", routes)
    assert "链接指向帖子里的某一楼（或楼里的一条回复），这里是全部楼层的第 1/2 页" in result.text
    assert "那一楼可能在别的页，用 https://tieba.baidu.com/p/1234567?pn=<页码> 翻页" in result.text
    assert "【链接指向这一楼】 ·" not in result.text


def test_tieba_content_parts_read_as_text() -> None:
    parts = [
        text("看这个&amp;那个<br/>"),
        {"type": 1, "link": "https://example.com/a", "text": "网页链接"},
        text(" "),
        {"type": 1, "link": "https://example.com/b", "text": "示例站"},
        {"type": 2, "c": "滑稽", "text": "image_emoticon25", "src": "https://example.com/e.png"},
        {"type": 2, "text": "image_emoticon99"},  # no name: dropped
        {"type": 4, "text": "@路过的 ", "uid": 2002},
        {"type": 5, "during_time": 115, "text": "https://example.com/video", "link": "https://example.com/video"},
        {"type": 10, "during_time": 3000, "voice_md5": "abc"},
        image("https://example.com/p.jpg"),
        {"type": 18, "text": "#木工#"},
        {"type": 99, "src": "no text"},
    ]
    floor = tieba.format_tieba(answer([post(1, POSTER, parts)], total_page=1)["data"], None, 1, False, "1")
    assert (
        "看这个&那个\nhttps://example.com/a 示例站（https://example.com/b）[滑稽]@路过的 "
        "[视频 1:55，内容读不到][语音，内容读不到][图片]#木工#"
    ) in floor
    assert "image_emoticon" not in floor
    assert "no text" not in floor


async def test_tieba_deleted_thread_is_an_error() -> None:
    gone = {"errno": 320002, "errmsg": "主题不存在", "data": {"tbs": "x"}}
    routes = Routes({PB_DATA: httpx.Response(200, json=gone)})
    with pytest.raises(ToolError, match="不存在"):
        await ask(tieba.thread, "https://tieba.baidu.com/p/99", routes)


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, json={"errno": 110001, "errmsg": "未知错误", "data": {}}),
        httpx.Response(200, json=answer([])),
        httpx.Response(403, content=b""),  # rate limited
        httpx.Response(200, html="<title>百度安全验证</title>"),
    ],
)
async def test_tieba_falls_back_when_the_endpoint_gives_nothing(response: httpx.Response) -> None:
    routes = Routes({PB_DATA: response})
    assert await ask(tieba.thread, "https://tieba.baidu.com/p/1234567", routes) is None


async def test_tieba_matches_thread_links_only() -> None:
    routes = Routes()
    async with routes.client() as client:
        for link in (
            "https://tieba.baidu.com/f?kw=%E6%9C%A8%E5%B7%A5",
            "https://tieba.baidu.com/home/main?id=tb.1.abc",
            "https://tieba.baidu.com/p/abc",
            "https://tieba.baidu.com/p/1234567/extra",
            "https://tieba.baidu.com/p/123456789012345678901",
        ):
            assert await tieba.thread(client, httpx.URL(link)) is None, link
    assert routes.seen == []


def test_tieba_odd_data_does_not_raise() -> None:
    odd = answer(
        [
            None,
            {"floor": "1", "author": None, "content": "text", "time": 10**20, "sub_post_number": -1},
            {"floor": 10**16, "author": {"id": True}, "content": [None, {"type": 1, "link": 5}], "sub_post_list": {}},
        ]
    )
    odd["data"]["forum"] = []
    odd["data"]["page"] = {"total_page": "2"}
    out = tieba.format_tieba(odd["data"], None, 3, True, "7")
    assert "贴吧帖子 7" in out
    assert "#? 未知用户" in out
