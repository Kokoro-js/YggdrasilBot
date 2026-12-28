"""The Discourse adapter of ``read_url``: a topic and its posts from the JSON that every Discourse forum serves."""

import json

import httpx
import pytest

from tests.support.routes import Routes
from tests.support.web import ask, read
from yggdrasil.tools.web.adapters import discourse

FORUM = "https://forum.example.org"


def _post(number: int, **extra: object) -> dict:
    return {
        "id": 1000 + number,
        "post_number": number,
        "username": f"user{number}",
        "name": "",
        "created_at": "2026-10-31T13:47:47.740Z",
        "post_type": 1,
        "cooked": f"<p>Post number {number}.</p>",
        "reply_to_post_number": None,
        "actions_summary": [],
        **extra,
    }


def _topic(count: int, posts: list[dict], **extra: object) -> dict:
    return {
        "id": 7,
        "title": "Embedded Swift on old phones",
        "slug": "embedded-swift-on-old-phones",
        "posts_count": count,
        "views": 12345,
        "like_count": 18,
        "participant_count": 5,
        "created_at": "2026-10-31T13:47:47.677Z",
        "last_posted_at": "2026-11-01T03:32:47.605Z",
        "tags": [{"id": 1, "name": "embedded", "slug": "embedded"}],
        "closed": False,
        "archived": False,
        "post_stream": {"posts": posts, "stream": [1000 + n for n in range(1, count + 1)]},
        **extra,
    }


def _posts_by_id(request: httpx.Request) -> httpx.Response:
    """``/t/7/posts.json``: the posts whose ids the request names."""
    posts = [_post(int(i) - 1000) for i in request.url.params.get_list("post_ids[]")]
    return httpx.Response(200, json={"post_stream": {"posts": posts}, "id": 7})


def test_topic_path_pattern() -> None:
    def parts(path: str) -> tuple[str | None, ...] | None:
        match = discourse.TOPIC_PATH_RE.match(path)
        return match.groups() if match else None

    assert parts("/t/some-slug/123") == ("123", None)
    assert parts("/t/some-slug/123/4/") == ("123", "4")
    assert parts("/t/123") == ("123", None)
    assert parts("/t/123/4") == ("123", "4")  # slugs are never all digits
    assert parts("/t/123.json") == ("123", None)
    assert parts("/t/2024-roadmap/55.json") == ("55", None)
    long = "9" * 19  # longer than any id
    others = ("/t/", "/t/some-slug", "/t/slug/abc", "/forum/t/slug/1", "/t/slug/1/2/3", "/topics/1", "/t/1x")
    for other in (*others, f"/t/some-slug/{long}", f"/t/{long}", f"/t/7/{long}"):
        assert parts(other) is None, other


async def test_topic_reads_posts_beyond_the_first_twenty() -> None:
    first = [_post(n) for n in range(1, 21)]
    first[0] |= {"username": "alice", "name": "Alice Smith", "actions_summary": [{"id": 2, "count": 3}]}
    first[2] |= {"reply_to_post_number": 2, "cooked": '<p>Ask <a href="/u/bob">@bob</a> about it.</p>'}
    first[3] |= {"post_type": 4, "cooked": "", "action_code": "pinned.enabled"}
    first[4] |= {"accepted_answer": True}
    routes = Routes(
        {
            f"{FORUM}/t/7.json": httpx.Response(200, json=_topic(25, first)),
            f"{FORUM}/t/7/posts.json": _posts_by_id,
        }
    )
    result = await read(discourse.topic, f"{FORUM}/t/embedded-swift-on-old-phones/7", routes)
    assert [r.url.params.get_list("post_ids[]") for r in routes.seen] == [[], ["1021", "1022", "1023", "1024", "1025"]]
    assert (result.title, result.via) == ("Embedded Swift on old phones", "discourse")
    assert result.final_url == f"{FORUM}/t/embedded-swift-on-old-phones/7"
    text = result.text
    assert text.startswith(
        "Embedded Swift on old phones\n"
        "25 帖 · 浏览 1.2万 · 赞 18 · 参与者 5 人 · 创建于 2026-10-31 21:47（北京时间） · "
        "最后回复 2026-11-01 11:32（北京时间）\n"
        "标签：embedded\n"
        "已解决：#5 楼是被采纳的解答\n"
    )
    assert "\n#1 alice（Alice Smith） · 2026-10-31 21:47（北京时间） · 3 赞\nPost number 1." in text
    assert (
        "\n#3 user3 · 2026-10-31 21:47（北京时间） · 回复 #2\nAsk [@bob](https://forum.example.org/u/bob) about it."
        in text
    )
    assert "#4 " not in text  # the "pinned" note
    assert "#5 user5 · 2026-10-31 21:47（北京时间） · 被采纳的解答" in text
    assert text.endswith("#25 user25 · 2026-10-31 21:47（北京时间）\nPost number 25.")
    assert "没有显示" not in text


async def test_posts_that_fail_to_load_leave_the_first_ones() -> None:
    routes = Routes(
        {
            f"{FORUM}/t/7.json": httpx.Response(200, json=_topic(25, [_post(n) for n in range(1, 21)])),
            f"{FORUM}/t/7/posts.json": httpx.Response(429, json={"errors": ["slow down"]}),
        }
    )
    result = await read(discourse.topic, f"{FORUM}/t/7", routes)
    assert "（有 5 帖没能加载）" in result.text
    assert "Post number 20." in result.text
    assert "#21 " not in result.text


async def test_long_topic_shows_the_first_hundred_posts_and_says_so() -> None:
    routes = Routes(
        {
            f"{FORUM}/t/7.json": httpx.Response(200, json=_topic(150, [_post(n) for n in range(1, 21)])),
            f"{FORUM}/t/7/posts.json": _posts_by_id,
        }
    )
    result = await read(discourse.topic, f"{FORUM}/t/embedded-swift-on-old-phones/7", routes)
    assert len(routes.seen) == 2  # the 80 missing posts come in one request
    assert len(routes.seen[1].url.params.get_list("post_ids[]")) == 80
    assert "（这里只显示 100 帖，后面还有 50 帖没有显示）" in result.text
    assert "Post number 100." in result.text
    assert "#101 " not in result.text


async def test_link_beyond_the_first_hundred_shows_the_posts_around_it() -> None:
    chunk = _topic(150, [_post(n) for n in range(125, 145)])
    routes = Routes({f"{FORUM}/t/7/130.json": httpx.Response(200, json=chunk), f"{FORUM}/t/7/posts.json": _posts_by_id})
    result = await read(discourse.topic, f"{FORUM}/t/embedded-swift-on-old-phones/7/130", routes)
    assert [r.url.path for r in routes.seen] == ["/t/7/130.json", "/t/7/posts.json"]
    text = result.text
    assert "（链接指向 #130 楼：这里显示第一帖和 #125 楼起的帖子，跳过了中间 123 帖）" in text
    assert text.index("Post number 1.") < text.index("……（跳过了 123 帖）……") < text.index("Post number 125.")
    assert "#130 user130 · 2026-10-31 21:47（北京时间） · 链接指向这一楼" in text
    assert text.endswith("Post number 150.")
    assert "Post number 124." not in text


@pytest.mark.parametrize("slug", ["a?b", "#", "two\nlines", "\ud83d", "a/b", ""])
async def test_odd_slugs_leave_the_plain_topic_link(slug: str) -> None:
    body = json.dumps(_topic(1, [_post(1)], slug=slug))  # escapes the lone surrogate as a JSON server would
    routes = Routes({f"{FORUM}/t/7.json": httpx.Response(200, text=body)})
    result = await read(discourse.topic, f"{FORUM}/t/7", routes)
    assert result.final_url == f"{FORUM}/t/7"


async def test_topic_without_a_stream_shows_at_most_a_hundred_posts() -> None:
    data = _topic(500, [_post(n) for n in range(1, 501)])
    del data["post_stream"]["stream"]
    routes = Routes({f"{FORUM}/t/7.json": httpx.Response(200, json=data)})
    result = await read(discourse.topic, f"{FORUM}/t/7", routes)
    assert len(routes.seen) == 1
    assert "Post number 100." in result.text
    assert "#101 " not in result.text


@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(404, html="<!doctype html><title>Example Domain</title><p>Not here.</p>"),
        httpx.Response(200, html="<!doctype html><title>Shop</title><p>Welcome to our shop.</p>"),
        httpx.Response(200, json={"id": 7, "name": "a product", "price": 3}),
        httpx.Response(200, json={"id": 8, "title": "Other topic", "post_stream": {"posts": [_post(1)]}}),
        httpx.Response(200, json={"id": 7, "title": "No posts", "post_stream": {"posts": []}}),
        httpx.Response(200, json=[1, 2, 3]),
    ],
)
async def test_other_sites_with_topic_paths_take_the_generic_path(answer: httpx.Response) -> None:
    routes = Routes({"shop.example.com": answer})
    assert await ask(discourse.topic, "https://shop.example.com/t/blue-shirt/7", routes) is None
    assert len(routes.seen) == 1


async def test_unreachable_site_takes_the_generic_path() -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("unreachable", request=request)

    assert await ask(discourse.topic, "https://shop.example.com/t/7", Routes({"shop.example.com": fail})) is None
