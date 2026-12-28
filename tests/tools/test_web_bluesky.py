"""The Bluesky adapter of ``read_url``: a post with its thread, or a profile with its latest posts, from the public
AppView API."""

import httpx
import pytest

from tests.support.routes import Routes
from tests.support.web import ask, read
from yggdrasil.tools.errors import ToolError
from yggdrasil.tools.web.adapters import bluesky

THREAD_API = "https://public.api.bsky.app/xrpc/app.bsky.feed.getPostThread"
PROFILE_API = "https://public.api.bsky.app/xrpc/app.bsky.actor.getProfile"
FEED_API = "https://public.api.bsky.app/xrpc/app.bsky.feed.getAuthorFeed"
VIEW_POST = "app.bsky.feed.defs#threadViewPost"
CDN = "https://cdn.bsky.app/img/feed_fullsize/plain"


def author(name: str, display: str = "") -> dict:
    return {"did": f"did:plc:{name:a<24}", "handle": f"{name}.example.com", "displayName": display, "labels": []}


ALICE = author("alice", "Alice Example")
BOB = author("bob", "Bob")
CAROL = author("carol")


def post(who: dict, rkey: str, text: str, created: str = "2026-11-20T02:00:00Z", **extra: object) -> dict:
    return {
        "uri": f"at://{who['did']}/app.bsky.feed.post/{rkey}",
        "author": who,
        "record": {"$type": "app.bsky.feed.post", "text": text, "createdAt": created},
        "likeCount": 3,
        "repostCount": 1,
        "quoteCount": 0,
        "replyCount": 0,
        "indexedAt": created,
        **extra,
    }


def node(p: dict, replies: list | None = None, parent: dict | None = None) -> dict:
    found: dict = {"$type": VIEW_POST, "post": p, "replies": replies or []}
    if parent is not None:
        found["parent"] = parent
    return found


def images_view(*alts: str) -> dict:
    return {
        "$type": "app.bsky.embed.images#view",
        "images": [
            {"thumb": f"https://cdn.bsky.app/img/feed_thumbnail/plain/x/{n}", "fullsize": f"{CDN}/x/{n}", "alt": alt}
            for n, alt in enumerate(alts)
        ],
    }


# The main post is itself a reply.
MAIN = post(
    ALICE,
    "3maina",
    "新版本发布了！",
    likeCount=1200,
    replyCount=3,
    quoteCount=2,
    embed=images_view("A chart of downloads", ""),
)
MAIN["record"]["reply"] = {"root": {"uri": "at://root"}, "parent": {"uri": "at://parent"}}
ROOT = post(CAROL, "3roota", "Has anyone tried the new release?", "2026-11-19T10:00:00Z")
PARENT = post(BOB, "3parnt", "Not yet, waiting for the notes.", "2026-11-19T11:00:00Z")
THREAD = node(
    MAIN,
    replies=[
        node(
            post(BOB, "3reply1", "Looks good.", replyCount=2),
            replies=[node(post(ALICE, "3reply2", "Thanks!\n\nMore soon.")), node(post(CAROL, "3reply3", "Agreed."))],
        ),
        {"$type": "app.bsky.feed.defs#notFoundPost", "uri": "at://gone", "notFound": True},
        node(post(CAROL, "3reply4", "Second thread.", replyCount=4)),
    ],
    parent=node(PARENT, parent=node(ROOT)),
)


async def test_bluesky_post_reads_parents_post_and_reply_tree() -> None:
    routes = Routes({THREAD_API: httpx.Response(200, json={"thread": THREAD})})
    result = await read(bluesky.page, "https://bsky.app/profile/alice.example.com/post/3maina", routes)
    assert [r.url.params["uri"] for r in routes.seen] == ["at://alice.example.com/app.bsky.feed.post/3maina"]
    assert result.final_url == "https://bsky.app/profile/alice.example.com/post/3maina"
    assert (result.title, result.via) == ("Alice Example（@alice.example.com）在 Bluesky 上的帖子", "bluesky")
    assert result.images == [f"{CDN}/x/0", f"{CDN}/x/1"]
    text = result.text
    context, main = text.split("帖子：\n", 1)
    assert context.startswith("上文（这条帖子是一条回复")
    assert context.index("Has anyone tried the new release?") < context.index("Not yet, waiting for the notes.")
    assert "- @carol.example.com · 2026-11-19 18:00（北京时间）：Has anyone tried" in context
    assert main.startswith(
        "作者 Alice Example（@alice.example.com） · 2026-11-20 10:00（北京时间） · 1200 赞 · 1 转发 · 2 引用 · 3 回复\n"
        "\n新版本发布了！\n"
        "\n图片（2 张）：\n- 图 1：A chart of downloads\n- 图 2：（无说明文字）\n"
    )
    assert (
        "回复（这条帖子共有 3 条直接回复；以下按 Bluesky 的排序列出 2 条直接回复和其下的 2 条回复，"
        "缩进表示回复关系）：\n"
        "\n"
        "- Bob（@bob.example.com） · 3 赞：Looks good.\n"
        "  - Alice Example（@alice.example.com）（原帖作者） · 3 赞：Thanks!\n"
        "    More soon.\n"
        "  - @carol.example.com · 3 赞：Agreed.\n"
        "\n"
        "- @carol.example.com · 3 赞：Second thread.\n"
        "  （下面还有 4 条回复未显示）"
    ) in main
    assert "已到上限" not in text


async def test_bluesky_matches_post_and_profile_urls_only() -> None:
    routes = Routes()
    async with routes.client() as client:
        for link in (
            "https://bsky.app/",
            "https://bsky.app/search?q=release",
            "https://bsky.app/profile/alice.example.com/feed/whats-hot",
            "https://bsky.app/profile/alice.example.com/lists/3abc",
            "https://bsky.app/profile/alice.example.com/post/3maina/liked-by",
            "https://bsky.app/starter-pack/alice.example.com/3abc",
            "https://bsky.app/profile/localhost",
            "https://bsky.app/profile/bad%20handle.example.com",
            "https://bsky.app/profile/alice.example.com/post/bad%20key",
        ):
            assert await bluesky.page(client, httpx.URL(link)) is None, link
    assert routes.seen == []


async def test_bluesky_did_links_come_back_with_the_handle() -> None:
    lone = node(post(BOB, "3lonely", "Just this."))
    routes = Routes({THREAD_API: httpx.Response(200, json={"thread": lone})})
    result = await read(bluesky.page, f"https://bsky.app/profile/{BOB['did']}/post/3lonely/", routes)
    assert routes.seen[0].url.params["uri"] == f"at://{BOB['did']}/app.bsky.feed.post/3lonely"
    assert result.final_url == "https://bsky.app/profile/bob.example.com/post/3lonely"
    assert result.title == "Bob（@bob.example.com）在 Bluesky 上的帖子"
    assert result.text.endswith("Just this.\n\n（还没有回复）")
    assert result.images == []


async def test_bluesky_reply_tree_is_capped_with_a_note() -> None:
    nested = [node(post(CAROL, f"3n{i}", f"nested {i}")) for i in range(15)]
    replies = [node(post(BOB, "3r0", "first", replyCount=15), replies=nested)]
    replies += [node(post(BOB, f"3r{i}", f"top {i}")) for i in range(1, 150)]
    text = bluesky.format_thread(node(post(ALICE, "3busy", "Busy.", replyCount=150), replies=replies))
    assert "共有 150 条直接回复；以下按 Bluesky 的排序列出 90 条直接回复和其下的 10 条回复" in text
    assert "  - @carol.example.com · 3 赞：nested 9\n  （下面还有 5 条回复未显示）" in text
    assert "nested 10" not in text
    assert "top 89" in text
    assert "top 90" not in text
    assert text.endswith("（共显示 100 条回复，已到上限，其余没有显示）")


@pytest.mark.parametrize(
    ("embed", "expected"),
    [
        (
            {
                "$type": "app.bsky.embed.external#view",
                "external": {
                    "uri": "https://example.org/post",
                    "title": "An example article",
                    "description": "What the article is about.",
                    "thumb": "https://cdn.bsky.app/img/feed_thumbnail/plain/x/t",
                },
            },
            "链接卡片：An example article\nWhat the article is about.\n链接：https://example.org/post",
        ),
        (
            {
                "$type": "app.bsky.embed.video#view",
                "playlist": "https://video.bsky.app/watch/x/playlist.m3u8",
                "alt": "A cat walking past the camera",
            },
            "视频（说明文字：A cat walking past the camera）",
        ),
        (
            {
                "$type": "app.bsky.embed.record#view",
                "record": {
                    "$type": "app.bsky.embed.record#viewRecord",
                    "uri": "at://x/app.bsky.feed.post/3q",
                    "author": BOB,
                    "value": {"text": "The quoted words.", "createdAt": "2026-11-18T00:00:00Z"},
                    "embeds": [images_view("A sunset")],
                },
            },
            "引用的帖子：Bob（@bob.example.com） · 2026-11-18 08:00（北京时间）\n"
            "> The quoted words.\n"
            "> [图片 1 张：A sunset]",
        ),
        (
            {
                "$type": "app.bsky.embed.recordWithMedia#view",
                "media": images_view("A photo"),
                "record": {"record": {"$type": "app.bsky.embed.record#viewNotFound", "uri": "at://x"}},
            },
            "图片（1 张）：\n- 图 1：A photo\n\n[引用的帖子已删除]",
        ),
    ],
)
async def test_bluesky_post_embeds(embed: dict, expected: str) -> None:
    text = bluesky.format_thread(node(post(ALICE, "3emb", "Look.", embed=embed)))
    assert f"Look.\n\n{expected}\n\n（还没有回复）" in text


async def test_bluesky_images_include_those_beside_a_quote() -> None:
    embed = {
        "$type": "app.bsky.embed.recordWithMedia#view",
        "media": images_view("a", "b", "c", "d", "e"),
        "record": {"record": {"$type": "app.bsky.embed.record#viewNotFound"}},
    }
    routes = Routes({THREAD_API: httpx.Response(200, json={"thread": node(post(ALICE, "3m", "x", embed=embed))})})
    result = await read(bluesky.page, "https://bsky.app/profile/alice.example.com/post/3m", routes)
    assert result.images == [f"{CDN}/x/{n}" for n in range(4)]


async def test_bluesky_link_facets_show_the_full_url_where_shortened() -> None:
    text = "看这个 example.org 和 example.net/very/lo... 还有 这里"
    raw = text.encode()

    def facet(visible: str, uri: str) -> dict:
        start = raw.index(visible.encode())
        index = {"byteStart": start, "byteEnd": start + len(visible.encode())}
        return {"index": index, "features": [{"$type": "app.bsky.richtext.facet#link", "uri": uri}]}

    facets = [
        facet("example.org", "https://example.org"),
        facet("example.net/very/lo...", "https://example.net/very/long/path"),
        facet("这里", "https://example.com/here"),
        {"index": {"byteStart": 5, "byteEnd": 10**6}, "features": []},  # out of range: ignored
    ]
    p = post(ALICE, "3f", text)
    p["record"]["facets"] = facets
    assert "看这个 example.org 和 https://example.net/very/long/path 还有 这里（https://example.com/here）" in (
        bluesky.format_thread(node(p))
    )


async def test_bluesky_missing_post() -> None:
    gone = {"error": "NotFound", "message": "Post not found: at://alice.example.com/app.bsky.feed.post/3none"}
    link = "https://bsky.app/profile/alice.example.com/post/3none"
    for answer in (
        httpx.Response(400, json=gone),
        httpx.Response(200, json={"thread": {"$type": "app.bsky.feed.defs#notFoundPost", "notFound": True}}),
    ):
        with pytest.raises(ToolError, match="没有这条帖子"):
            await ask(bluesky.page, link, Routes({THREAD_API: answer}))
    for answer in (httpx.Response(502, text="bad gateway"), httpx.Response(400, json={"error": "InvalidRequest"})):
        assert await ask(bluesky.page, link, Routes({THREAD_API: answer})) is None


PROFILE = {
    **ALICE,
    "description": "Builds tools.\n\nPosts about releases.",
    "followersCount": 12345,
    "followsCount": 67,
    "postsCount": 890,
    "createdAt": "2024-01-01T00:00:00Z",
}
FEED = {
    "feed": [
        {"post": post(ALICE, "3p1", "My latest post.", embed=images_view("Screenshot"))},
        {
            "post": post(BOB, "3p2", "Bob's post."),
            "reason": {"$type": "app.bsky.feed.defs#reasonRepost", "by": ALICE, "indexedAt": "2026-11-21T00:00:00Z"},
        },
        {"post": post(ALICE, "3p3", "A follow-up."), "reply": {"parent": post(ALICE, "3p1", "My latest post.")}},
    ]
}


async def test_bluesky_profile_with_latest_posts() -> None:
    routes = Routes({PROFILE_API: httpx.Response(200, json=PROFILE), FEED_API: httpx.Response(200, json=FEED)})
    result = await read(bluesky.page, "https://bsky.app/profile/alice.example.com", routes)
    assert sorted(str(r.url.copy_with(query=None)) for r in routes.seen) == [PROFILE_API, FEED_API]
    assert all(r.url.params["actor"] == "alice.example.com" for r in routes.seen)
    assert result.final_url == "https://bsky.app/profile/alice.example.com"
    assert (result.title, result.via) == ("Alice Example（@alice.example.com）的 Bluesky 主页", "bluesky")
    assert result.text.startswith(
        "Alice Example（@alice.example.com）\nBuilds tools.\n\nPosts about releases.\n"
        "粉丝 1.2万 · 关注 67 · 帖子 890 · 注册于 2024-01-01 08:00（北京时间）\n\n最新的 3 条帖子"
    )
    assert (
        "- 2026-11-20 10:00（北京时间） · 3 赞 · 1 转发 · 0 引用 · 0 回复\n  My latest post.\n  [图片 1 张：Screenshot]"
        in (result.text)
    )
    assert "- [转发了 Bob（@bob.example.com） 的帖子] 2026-11-20 10:00（北京时间）" in result.text
    assert "- [回复 @alice.example.com] " in result.text


async def test_bluesky_profile_survives_a_failing_feed() -> None:
    routes = Routes({PROFILE_API: httpx.Response(200, json=PROFILE), FEED_API: httpx.Response(500, text="oops")})
    result = await read(bluesky.page, "https://bsky.app/profile/alice.example.com/", routes)
    assert result.text.endswith("（最新帖子没能读到）")


async def test_bluesky_missing_profile() -> None:
    missing = httpx.Response(400, json={"error": "InvalidRequest", "message": "Profile not found"})
    gone = Routes({PROFILE_API: missing, FEED_API: missing})
    with pytest.raises(ToolError, match=r"Bluesky 上没有 @nobody\.example\.com 这个用户"):
        await ask(bluesky.page, "https://bsky.app/profile/nobody.example.com", gone)
    down = Routes({PROFILE_API: httpx.Response(503, text="down")})
    assert await ask(bluesky.page, "https://bsky.app/profile/alice.example.com", down) is None


async def test_bluesky_survives_odd_fields() -> None:
    odd = {
        "$type": VIEW_POST,
        "post": {
            "author": {"handle": 5, "displayName": None, "labels": "x"},
            "record": {"text": None, "facets": "x"},
            "likeCount": 10**20,
            "replyCount": "many",
            "embed": {"$type": "app.bsky.embed.images#view", "images": [None, {"alt": 3}]},
        },
        "replies": [None, {"$type": VIEW_POST, "post": None, "replies": "x"}],
        "parent": {"$type": VIEW_POST, "post": []},
    }
    text = bluesky.format_thread(odd)
    assert "作者 未知用户 · 未知时间" in text
    assert "- 未知用户：" in text
    assert bluesky.format_profile({"followersCount": True}, [None, {"post": {}}]).startswith("未知用户")


async def test_bluesky_respects_accounts_hidden_from_logged_out_viewers() -> None:
    shy = {**BOB, "labels": [{"src": BOB["did"], "val": "!no-unauthenticated"}]}
    thread = node(post(ALICE, "3open", "Open post.", replyCount=1), replies=[node(post(shy, "3shy", "Private words."))])
    text = bluesky.format_thread(thread)
    assert "- Bob（@bob.example.com） · 3 赞：[作者设置为仅对登录用户可见]" in text
    assert "Private words." not in text
    routes = Routes({THREAD_API: httpx.Response(200, json={"thread": node(post(shy, "3shy", "Private words."))})})
    assert await ask(bluesky.page, "https://bsky.app/profile/bob.example.com/post/3shy", routes) is None
