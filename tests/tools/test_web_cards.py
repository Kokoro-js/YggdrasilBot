"""``read_post``: the post each site's answers make for a card, from a link as people share it."""

import json

import httpx
import pytest

from tests.support.routes import Routes
from yggdrasil.core.errors import ToolError
from yggdrasil.tools.post import Block, Media, Post
from yggdrasil.tools.web.adapters import card_target
from yggdrasil.tools.web.fetch import read_post


def shown(post: Post) -> dict[str, str]:
    return {c.label: c.shown for c in post.counts}


async def test_weibo_repost_with_the_originals_pictures_and_video(web_page: Routes) -> None:
    original = {
        "mblogid": "Def456UvW",
        "user": {"idstr": "1000000002", "screen_name": "原作者"},
        "text_raw": "看图",
        "pic_ids": ["p1"],
        "pic_infos": {"p1": {"large": {"url": "http://wx1.sinaimg.cn/orj960/p1.jpg"}}},
        "page_info": {
            "object_type": "video",
            "page_pic": "https://wx2.sinaimg.cn/orj480/cover.jpg",
            "media_info": {"duration": 65},
        },
    }
    status = {
        "ok": 1,
        "created_at": "Tue Oct 13 11:03:45 +0800 2026",
        "idstr": "5300000000000001",
        "mblogid": "Abc123XyZ",
        "user": {"idstr": "1000000001", "screen_name": "示例用户", "avatar_large": "https://tvax1.sinaimg.cn/a.jpg"},
        "region_name": "发布于 浙江",
        "text_raw": "转发微博",
        "attitudes_count": 1000000,
        "number_display_strategy": {"display_text_min_number": 1000000, "display_text": "100万+"},
        "retweeted_status": original,
    }
    web_page.answers |= {
        "passport.weibo.com": httpx.Response(200, headers={"Set-Cookie": "SUB=1; Domain=.weibo.com; Path=/"}),
        "https://weibo.com/ajax/statuses/show": httpx.Response(200, json=status),
    }
    post = await read_post("https://weibo.com/2/detail/5300000000000001")
    assert (post.author, post.when, post.facts) == ("示例用户", "2026-10-13 11:03", ["发布于 浙江"])
    assert post.url == "https://weibo.com/1000000001/Abc123XyZ"
    assert shown(post) == {"赞": "100万+"}
    assert post.quote is not None
    assert (post.quote.author, post.quote.blocks) == ("原作者", [Block("text", "看图")])
    assert post.quote.media == [
        Media("photo", "https://wx1.sinaimg.cn/orj960/p1.jpg"),
        Media("video", "https://wx2.sinaimg.cn/orj480/cover.jpg", duration_s=65),
    ]

    # The author deleted the original: Weibo sends a text without its author.
    status["retweeted_status"] = {"text_raw": "抱歉，作者已设置仅展示半年内微博", "user": None}
    web_page.answers["https://weibo.com/ajax/statuses/show"] = httpx.Response(200, json=status)
    post = await read_post("https://weibo.com/2/detail/5300000000000001")
    assert post.quote is None
    assert "仅展示半年内" in post.quote_gone


async def test_xiaohongshu_short_link_of_a_video_note_keeps_the_share_token(web_page: Routes) -> None:
    note_id = "6a1b2c3d000000001e00f00d"
    note = {
        "type": "video",
        "title": "日落",
        "desc": "第一次拍\n#摄影[话题]#",
        "time": 1792060720000,
        "ipLocation": "浙江",
        "user": {"nickname": "山野小记", "avatar": "https://sns-avatar-qc.xhscdn.com/a.jpg"},
        "interactInfo": {"likedCount": "1.2万", "collectedCount": "3,456", "commentCount": "78", "shareCount": ""},
        "imageList": [{"urlDefault": "http://sns-webpic-qc.xhscdn.com/cover"}],
        "video": {"capa": {"duration": 95}},
    }
    state = json.dumps({"note": {"noteDetailMap": {note_id: {"note": note}}}}, ensure_ascii=False)
    page = f"https://www.xiaohongshu.com/discovery/item/{note_id}"
    web_page.answers |= {
        "xhslink.com": httpx.Response(302, headers={"Location": f"{page}?type=video&xsec_token=CBabc%3D&shareRedId=x"}),
        page: httpx.Response(200, html=f"<script>window.__INITIAL_STATE__={state}</script>"),
    }
    post = await read_post("http://xhslink.com/o/1abcDEF")
    assert post.url == f"https://www.xiaohongshu.com/explore/{note_id}?xsec_token=CBabc%3D"
    assert post.blocks == [Block("title", "日落"), Block("text", "第一次拍\n#摄影")]
    assert post.media == [Media("video", "https://sns-webpic-qc.xhscdn.com/cover", duration_s=95)]
    assert shown(post) == {"赞": "1.2万", "收藏": "3,456", "评论": "78"}


async def test_bilibili_short_link_leads_to_the_video(web_page: Routes) -> None:
    data = {
        "bvid": "BV1xx411c7mD",
        "title": "字幕君交流场所",
        "owner": {"name": "碧诗", "face": "http://i2.hdslb.com/face.jpg"},
        "pic": "http://i1.hdslb.com/cover.jpg",
        "pubdate": 1252458549,
        "duration": 2055,
        "desc": "-",
        "stat": {"view": 5538888, "danmaku": 129000, "like": 0},
    }
    web_page.answers |= {
        "b23.tv": httpx.Response(302, headers={"Location": "https://www.bilibili.com/video/BV1xx411c7mD?p=1"}),
        "api.bilibili.com": httpx.Response(200, json={"code": 0, "data": data}),
    }
    post = await read_post("https://b23.tv/abc123")
    assert (post.author, post.avatar) == ("碧诗", "https://i2.hdslb.com/face.jpg")
    assert post.media == [Media("video", "https://i1.hdslb.com/cover.jpg", duration_s=2055)]
    assert shown(post) == {"播放": "553.9万", "弹幕": "12.9万", "赞": "0"}

    # A share link can lead to something else on the site.
    web_page.answers["b23.tv"] = httpx.Response(302, headers={"Location": "https://live.bilibili.com/1"})
    with pytest.raises(ToolError):
        await read_post("https://b23.tv/live99")


async def test_reddit_post_from_the_archive_or_its_summary(web_page: Routes) -> None:
    origin = {
        "id": "orig1",
        "title": "Bread",
        "author": "baker",
        "subreddit": "Breadit",
        "is_video": True,
        "url": "https://v.redd.it/xyz",
        "preview": {"images": [{"source": {"url": "https://external-preview.redd.it/c.png?a=1&amp;s=2"}}]},
        "media": {"reddit_video": {"duration": 12}},
    }
    archived = {
        "id": "abc123",
        "title": "Look",
        "author": "friend",
        "subreddit": "aww",
        "score": 512,
        "num_comments": 7,
        "created_utc": 1792774748,
        "over_18": True,
        "crosspost_parent_list": [origin],
        "url": "/r/Breadit/comments/orig1/bread/",
    }
    archive = "https://arctic-shift.photon-reddit.com/api/posts/ids"
    web_page.answers[archive] = httpx.Response(200, json={"data": [archived]})
    post = await read_post("https://redd.it/abc123")
    assert (post.author, post.facts, shown(post)) == ("u/friend", ["r/aww", "NSFW"], {"得分": "512", "评论": "7"})
    assert (post.media, [b.text for b in post.blocks if b.text]) == ([], ["Look"])
    assert post.quote is not None
    assert post.quote.media == [Media("video", "https://external-preview.redd.it/c.png?a=1&s=2", duration_s=12)]

    tags = {
        "og:site_name": "u/friend on r/aww - ⬆️ 530 | 💬 9",
        "og:url": "https://www.reddit.com/comments/abc123",
        "og:title": "Look",
        "og:description": "so **cute**",
        "og:image": "https://i.redd.it/cat.jpeg",
    }
    page = "".join(f'<meta property="{name}" content="{value}" />' for name, value in tags.items())
    web_page.answers |= {archive: httpx.Response(500), "vxreddit.com": httpx.Response(200, html=page)}
    post = await read_post("https://www.reddit.com/r/aww/comments/abc123/look/")
    assert (post.author, post.facts, shown(post)) == ("u/friend", ["r/aww"], {"得分": "530", "评论": "9"})
    assert post.media == [Media("photo", "https://i.redd.it/cat.jpeg")]


async def test_youtube_cover_length_and_counts(web_page: Routes) -> None:
    likes = {"likeButtonViewModel": {"toggle": {"title": "点赞", "inner": {"title": "1960万"}}}}
    primary = {
        "title": {"runs": [{"text": "Never"}]},
        "viewCount": {"videoViewCountRenderer": {"viewCount": {"simpleText": "1,850,611,113次观看"}}},
        "dateText": {"simpleText": "2009年10月24日"},
        "videoActions": likes,
    }
    thumbnails = [{"url": "https://yt3.ggpht.com/s48"}, {"url": "https://yt3.ggpht.com/s176"}]
    owner = {"title": {"simpleText": "Rick"}, "thumbnail": {"thumbnails": thumbnails}}
    data = {"a": {"videoPrimaryInfoRenderer": primary}, "b": {"videoSecondaryInfoRenderer": {"owner": {}}}}
    data["b"]["videoSecondaryInfoRenderer"]["owner"]["videoOwnerRenderer"] = owner
    html = (
        '<meta property="og:image" content="https://i.ytimg.com/vi/dQw4w9WgXcQ/hq.jpg?sqp=a&amp;rs=b">'
        f"<script>var ytInitialData = {json.dumps(data)};</script>"
    )
    player = {"videoDetails": {"lengthSeconds": "213"}}
    web_page.answers |= {
        "https://www.youtube.com/watch": httpx.Response(200, html=html),
        "https://www.youtube.com/youtubei/v1/player": httpx.Response(200, json=player),
    }
    post = await read_post("https://youtu.be/dQw4w9WgXcQ?si=x")
    assert (post.author, post.avatar, post.when) == ("Rick", "https://yt3.ggpht.com/s176", "2009年10月24日")
    assert post.media == [Media("video", "https://i.ytimg.com/vi/dQw4w9WgXcQ/hq.jpg?sqp=a&rs=b", duration_s=213)]
    assert shown(post) == {"播放": "18.5亿", "赞": "1960万"}


async def test_an_x_conversation_is_split_around_the_post(web_page: Routes) -> None:
    posts = [{"type": "status", "id": n, "text": n, "quotes": 0} for n in ("9", "50", "100", "101")]
    web_page.answers["api.fxtwitter.com"] = httpx.Response(200, json={"code": 200, "status": posts[2], "thread": posts})
    card = await read_post("https://x.com/a/status/100")
    assert [p.blocks[0].text for p in card.above] == ["9", "50"]  # by number, not by spelling
    assert [p.blocks[0].text for p in card.below] == ["101"]
    assert shown(card) == {"引用": "0"}


@pytest.mark.parametrize(
    ("link", "key"),
    [
        ("https://fxtwitter.com/CNET/status/1349129974473764867?s=46", "x:1349129974473764867"),
        ("m.weibo.cn/status/AbCdEf123", "weibo:AbCdEf123"),
        ("https://weibo.com/u/3702660290", None),
        ("https://www.bilibili.com/video/BV1xx411c7mD/?p=2", "bilibili:BV1xx411c7mD"),
        ("https://www.bilibili.com/read/cv40245953", None),
        ("https://www.reddit.com/r/Python/s/dYcrpxbasY", "reddit:/r/Python/s/dYcrpxbasY"),
        ("https://www.reddit.com/r/Python/", None),
        ("https://youtube.com/shorts/mRY8lwzjITo?si=X", "youtube:mRY8lwzjITo"),
        ("https://www.youtube.com/@setn", None),
        ("https://example.com/video/BV1xx411c7mD", None),
        ("和/或", None),
    ],
)
def test_card_target_knows_a_post_by_its_link(link: str, key: str | None) -> None:
    target = card_target(link)
    assert (target.key if target is not None else None) == key
