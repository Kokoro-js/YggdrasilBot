"""The Reddit adapter of ``read_url``: posts and comment trees from the Arctic Shift archive, vxReddit's summary when
the archive does not have the post."""

import httpx
import pytest

from tests.support.routes import Routes
from tests.support.web import ask, read
from yggdrasil.tools.web.adapters import reddit
from yggdrasil.tools.web.model import Extracted
from yggdrasil.tools.web.page import paginate

POSTS_API = "https://arctic-shift.photon-reddit.com/api/posts/ids"
TREE_API = "https://arctic-shift.photon-reddit.com/api/comments/tree"


def comment(cid: str, author: str, body: str, score: int, parent: str, *replies: dict, **extra: object) -> dict:
    listing = {"kind": "Listing", "data": {"children": list(replies)}} if replies else ""
    data = {"id": cid, "author": author, "body": body, "score": score, "parent_id": parent, "replies": listing}
    return {"kind": "t1", "data": data | extra}


POST = {
    "id": "abc123",
    "title": "Show us your homemade bread",
    "author": "baker",
    "subreddit": "Breadit",
    "score": 512,
    "upvote_ratio": 0.97,
    "num_comments": 7,
    "created_utc": 1792774748,
    "link_flair_text": "Sourdough",
    "is_self": False,
    "is_gallery": True,
    "url": "https://www.reddit.com/gallery/abc123",
    "selftext": "First loaf after **six weeks** of practice.",
    "gallery_data": {
        "items": [{"id": n, "media_id": f"img{n}", **({"caption": "crumb"} if n == 1 else {})} for n in range(1, 6)]
    },
    "media_metadata": {
        f"img{n}": {"e": "Image", "m": "image/jpeg", "s": {"u": f"https://i.redd.it/img{n}.jpeg", "x": 640, "y": 480}}
        for n in range(1, 6)
    },
}
LINKED = comment("c2", "baker", "King Arthur bread flour.", 12, "t1_c1", is_submitter=True)
TREE = [
    comment(
        "c1",
        "alice",
        "Nice crumb!\n\nWhat flour did you use?",
        40,
        "t3_abc123",
        comment(
            "c2",
            "baker",
            "King Arthur bread flour.",
            12,
            "t1_c1",
            comment("c3", "[deleted]", "[deleted]", 1, "t1_c2"),
            is_submitter=True,
        ),
        {"kind": "more", "data": {"count": 3, "id": "m1", "parent_id": "t1_c1", "children": ["m1", "m2"]}},
    ),
    comment("c4", "[deleted]", "[removed]", 5, "t3_abc123", comment("c5", "carol", "orphan reply", 3, "t1_c4")),
    comment("c6", "dave", "Best loaf this week ![gif](giphy|abc)", 90, "t3_abc123"),
]


def vx_page(site_name: str, url: str, title: str, description: str, *images: str) -> str:
    """A vxReddit answer to a link-preview bot, trimmed."""
    tags = [
        f'<meta property="og:site_name" content="{site_name}" />',
        f'<meta property="og:url" content="{url}" />',
        f'<meta property="og:title" content="{title}" />',
        f'<meta property="og:description" content="{description}" />',
        '<meta property="og:type" content="website" />',
        *(f'<meta property="og:image" content="{image}" />' for image in images),
    ]
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="UTF-8" />\n'
        + "\n".join(tags)
        + f'\n</head><body>Redirecting...\n<a href="{url}">or click here.</a></body></html>'
    )


VX_POST = vx_page(
    "u/baker on r/Breadit - ⬆️ 530 | 💬 9",
    "https://www.reddit.com/comments/abc123",
    "Show us your homemade bread",
    "First loaf after six weeks of practice.",
    "https://i.redd.it/img1.jpeg",
    "https://external-preview.redd.it/thumb.jpeg?auto=webp&amp;s=1",
)
VX_FAILED = (
    '<!doctype html><html lang="en"><head><meta property="og:title" content="vxReddit" />'
    '<meta property="og:url" content="https://www.reddit.com/comments/abc123" />'
    '<meta property="og:description" content="Failed to get data from Reddit" /></head></html>'
)


def archive_tree(request: httpx.Request) -> httpx.Response:
    thread = request.url.params.get("parent_id") == "c2"
    return httpx.Response(200, json={"data": [LINKED] if thread else TREE})


def test_reddit_post_text_and_comment_tree_shape() -> None:
    text = reddit.format_reddit(POST, TREE)
    assert text.startswith(
        "Show us your homemade bread\n"
        "r/Breadit · u/baker · 512 分（97% 赞成） · 7 条评论 · 2026-10-24 00:59（北京时间）\n"
    )
    assert "Arctic Shift" in text.splitlines()[2]  # the archive note, before the content
    assert (
        "标签：Sourdough\n图集（5 张）：\nhttps://i.redd.it/img1.jpeg（crumb）\nhttps://i.redd.it/img2.jpeg\n" in text
    )
    assert "\n\nFirst loaf after **six weeks** of practice.\n\n评论（帖子共 7 条评论，这里显示其中 4 条" in text
    # Best first; deleted leaves vanish, deleted parents stay so their replies keep context; indents survive pages.
    threads = (
        "- dave（90 分）：Best loaf this week [动图]\n\n"
        "- alice（40 分）：Nice crumb!\n"
        "  What flour did you use?\n"
        "  - baker（楼主，12 分）：King Arthur bread flour.\n\n"
        "- [已删除]：[已被移除]\n"
        "  - carol（3 分）：orphan reply"
    )
    assert paginate(text, 10_000) == [text]
    assert text.endswith(threads)


def test_reddit_comment_cap_shows_top_level_comments_first() -> None:
    tree = [
        comment(f"t{i}", f"user{i}", f"top {i}", 10, "t3_abc123", comment(f"r{i}", "replier", f"reply {i}", 10, ""))
        for i in range(150)
    ]
    text = reddit.format_reddit({"id": "abc123", "title": "Busy thread", "num_comments": 300}, tree)
    assert "评论（帖子共 300 条评论，这里显示其中 200 条" in text
    assert all(f"- user{i}（10 分）：top {i}" in text for i in range(150))
    assert sum(line.lstrip().startswith("- ") for line in text.splitlines()) == 200


async def test_reddit_post_urls_are_read_from_the_archive_and_other_pages_fall_back() -> None:
    routes = Routes(
        {
            POSTS_API: httpx.Response(200, json={"data": [POST]}),
            TREE_API: archive_tree,
        }
    )
    matches = {
        "https://www.reddit.com/r/Breadit/comments/abc123/show_us_your_bread/": "",
        "https://old.reddit.com/comments/abc123": "",
        "https://reddit.com/r/Breadit/comments/abc123/show_us_your_bread/c2/": "c2",
        "https://www.reddit.com/r/Breadit/comments/abc123/comment/c2/?context=3": "c2",
        "https://new.reddit.com/user/baker/comments/abc123/my_loaf/": "",
        "https://m.reddit.com/u/baker/comments/abc123": "",
        "https://np.reddit.com/gallery/abc123": "",
        "https://redd.it/abc123": "",
        "https://sh.reddit.com/r/Breadit/comments/abc123/show_us_your_bread/.json": "",
        "https://www.reddit.com/r/Breadit/comments/abc123.json": "",
    }
    others = (
        "https://www.reddit.com/",
        "https://www.reddit.com/r/Breadit/",
        "https://www.reddit.com/r/Breadit/top/?t=week",
        "https://www.reddit.com/user/baker/",
        "https://www.reddit.com/search/?q=bread",
        "https://www.reddit.com/r/Breadit/wiki/index",
        "https://www.reddit.com/r/Breadit/comments/abc123/slug/c2/extra",
    )
    async with routes.client() as client:
        for link, comment_id in matches.items():
            routes.seen.clear()
            result = await reddit.post(client, httpx.URL(link))
            assert isinstance(result, Extracted), link
            assert (result.final_url, result.via) == ("https://www.reddit.com/r/Breadit/comments/abc123/", "reddit")
            assert [r.url.params["ids"] for r in routes.seen if str(r.url).startswith(POSTS_API)] == ["abc123"]
            trees = [r.url.params.get("parent_id", "") for r in routes.seen if str(r.url).startswith(TREE_API)]
            assert sorted(trees) == sorted({"", comment_id}), link
        routes.seen.clear()
        for link in others:
            assert await reddit.post(client, httpx.URL(link)) is None, link
    assert routes.seen == []
    assert result.title == "Show us your homemade bread : r/Breadit"
    assert result.images == [f"https://i.redd.it/img{n}.jpeg" for n in range(1, 5)]  # the gallery's, at most 4


async def test_reddit_share_link_resolves_through_vxreddit_to_the_linked_comment() -> None:
    share = vx_page(
        "u/baker on r/Breadit - ⬆️ 12",
        "https://www.reddit.com/comments/abc123/_/c2",
        "RE: Show us your homemade bread",
        "King Arthur bread flour.",
    )
    routes = Routes(
        {
            "https://vxreddit.com/r/Breadit/s/AbCd123": httpx.Response(200, html=share),
            POSTS_API: httpx.Response(200, json={"data": [POST]}),
            TREE_API: archive_tree,
        }
    )
    result = await read(reddit.post, "https://www.reddit.com/r/Breadit/s/AbCd123", routes)
    assert "Discordbot" in routes.seen[0].headers["User-Agent"]
    text = result.text
    assert (
        "链接指向的评论及其回复（前几层是它所回复的评论）：\n\n"
        "- alice（40 分）：Nice crumb!\n"
        "  What flour did you use?\n"
        "  - baker（楼主，12 分，链接指向这条）：King Arthur bread flour.\n\n"
        "其他评论（帖子共 7 条评论，这里显示其中 3 条"
    ) in text
    assert text.count("King Arthur bread flour.") == 1  # the linked comment is not repeated among the others


@pytest.mark.parametrize(
    ("posts", "wording"),
    [
        (httpx.Response(200, json={"data": []}), "存档站 Arctic Shift 里也没有这个帖子"),
        (
            httpx.Response(422, json={"data": None, "error": "Timeout. Maybe slow down a bit"}),
            "存档站 Arctic Shift 暂时读不到",
        ),
    ],
)
async def test_reddit_falls_back_to_the_vxreddit_summary_without_comments(posts: httpx.Response, wording: str) -> None:
    routes = Routes(
        {
            POSTS_API: posts,
            TREE_API: httpx.Response(429, json={"error": "rate limited"}),
            "https://vxreddit.com/comments/abc123": httpx.Response(200, html=VX_POST),
        }
    )
    result = await read(reddit.post, "https://www.reddit.com/r/Breadit/comments/abc123/x/", routes)
    assert result.final_url == "https://www.reddit.com/r/Breadit/comments/abc123/"
    assert result.text.startswith("Show us your homemade bread\nr/Breadit · u/baker · 530 分 · 9 条评论\n")
    assert wording in result.text.splitlines()[2]
    assert "评论读不到" in result.text
    assert result.text.endswith("\n\nFirst loaf after six weeks of practice.")
    assert result.images == ["https://i.redd.it/img1.jpeg"]


async def test_reddit_gives_up_when_neither_source_answers() -> None:
    routes = Routes(
        {
            POSTS_API: httpx.Response(429, json={"error": "rate limited"}),
            TREE_API: httpx.Response(429, json={"error": "rate limited"}),
            "vxreddit.com": httpx.Response(200, html=VX_FAILED),
        }
    )
    assert await ask(reddit.post, "https://www.reddit.com/r/Breadit/comments/abc123/", routes) is None
    routes.seen.clear()
    assert await ask(reddit.post, "https://www.reddit.com/r/Breadit/s/Gone123", routes) is None
    assert [r.url.host for r in routes.seen] == ["vxreddit.com"]  # an unresolved share link asks nothing else


async def test_reddit_post_survives_a_failed_comment_tree() -> None:
    routes = Routes(
        {POSTS_API: httpx.Response(200, json={"data": [POST]}), TREE_API: httpx.Response(500, text="Query timed out")}
    )
    result = await read(reddit.post, "https://www.reddit.com/r/Breadit/comments/abc123/", routes)
    assert "First loaf after **six weeks** of practice." in result.text
    assert result.text.endswith("（评论没能从存档读到）")
