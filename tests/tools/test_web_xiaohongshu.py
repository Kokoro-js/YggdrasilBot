"""The Xiaohongshu adapter of ``read_url``: a note from the state its page embeds (a JavaScript literal), and xhslink
short links that keep the share token."""

import json
from urllib.parse import quote

import httpx
import pytest

from tests.support.routes import Routes
from tests.support.web import ask, read
from yggdrasil.tools.web import Extracted
from yggdrasil.tools.web.adapters import xiaohongshu
from yggdrasil.tools.web.model import Unreadable

NOTE_ID = "6a1b2c3d000000001e00f00d"
TOKEN = "CBexampleShareToken0123456789abcdef="
PAGE = f"https://www.xiaohongshu.com/discovery/item/{NOTE_ID}"
LINK = f"{PAGE}?xsec_source=app_share&type=normal&xsec_token={TOKEN}"
CDN = "http://sns-webpic-qc.xhscdn.com/202611290730/0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f/notes_pre_post"


def picture(n: int) -> dict:
    default, preview = (f"{CDN}/1040g00000000000000{n}!nd_{kind}_wlteh_jpg_3" for kind in ("dft", "prv"))
    return {
        "width": 1080,
        "height": 1440,
        "url": "",
        "urlPre": preview,
        "urlDefault": default,
        "infoList": [{"imageScene": "WB_PRV", "url": preview}, {"imageScene": "WB_DFT", "url": default}],
        "livePhoto": False,
    }


NOTE = {
    "noteId": NOTE_ID,
    "type": "normal",
    "title": "周末爬山路线分享",
    "desc": "早上七点出发，全程大约 12 公里。\n\t\n记得带够水。\n#徒步[话题]# #周末去哪儿[话题]#",
    "time": 1792060720000,
    "ipLocation": "浙江",
    "user": {"userId": "5f0000000000000000000001", "nickname": "山野小记"},
    "interactInfo": {"likedCount": "1.2万", "collectedCount": "3,456", "commentCount": "78", "shareCount": ""},
    "tagList": [{"name": "徒步", "type": "topic"}, {"name": "周末去哪儿", "type": "topic"}],
    "imageList": [picture(n) for n in range(1, 7)],
}


def state_js(note_entry: str, server: str = '{"state":"success","errorCode":0,"errMsg":""}') -> str:
    """The page state as the site writes it: JSON plus bare ``undefined`` and ``new Set(...)``."""
    return (
        '{"global":{"appSettings":{"notificationInterval":30,"lastVisit":undefined}},'
        '"translate":{"originalCommentIds":new Set([]),"bannerVisible":false},'
        f'"note":{{"noteDetailMap":{{"{NOTE_ID}":{{"comments":{{"list":[],"cursor":""}},"currentTime":undefined,'
        f'"note":{note_entry}}}}},"serverRequestInfo":{server}}}}}'
    )


def page_html(state: str) -> str:
    return (
        "<!doctype html><html><head><title>小红书 - 你的生活兴趣社区</title></head><body><div id=app></div>"
        f"<script>window.__SSR__=true</script><script>window.__INITIAL_STATE__={state}</script>"
        "<script>window.__FOOTER__={}</script></body></html>"
    )


def note_page(note: dict) -> httpx.Response:
    return httpx.Response(200, html=page_html(state_js(json.dumps(note, ensure_ascii=False))))


async def test_xiaohongshu_note_from_the_page_state(web_page: Routes) -> None:
    web_page.answers[PAGE] = note_page(NOTE)
    result = await read(xiaohongshu.note, LINK, web_page)
    assert (result.final_url, result.title, result.via) == (
        f"https://www.xiaohongshu.com/explore/{NOTE_ID}",
        "周末爬山路线分享 - 小红书",
        "xiaohongshu",
    )
    assert result.text == (
        "周末爬山路线分享\n"
        "作者 山野小记 · 2026-10-15 18:38（北京时间） · IP 属地 浙江 · 点赞 1.2万 · 收藏 3,456 · 评论 78\n"
        "话题：#徒步 #周末去哪儿\n"
        "\n"
        "早上七点出发，全程大约 12 公里。\n"
        "\n"
        "记得带够水。\n"
        "\n"
        "图片 6 张，前 4 张附在后面（图 1 到图 4），图里的内容要看图才知道。\n"
        "评论不在网页数据里，没有读到。"
    )
    https = CDN.replace("http://", "https://")
    assert result.images == [f"{https}/1040g00000000000000{n}!nd_dft_wlteh_jpg_3" for n in range(1, 5)]
    # The page opens only with the share token: the query goes out as it came.
    assert [str(r.url) for r in web_page.seen] == [LINK]


async def test_xiaohongshu_video_note_says_only_its_text_was_read(web_page: Routes) -> None:
    video = {
        **NOTE,
        "type": "video",
        "title": "",
        "desc": "第一次用延时摄影拍日落\n#摄影[话题]#",
        "imageList": [picture(1)],
        "video": {"capa": {"duration": 95}, "media": {"video": {"duration": 96}}},
    }
    web_page.answers[PAGE] = note_page(video)
    result = await read(xiaohongshu.note, LINK, web_page)
    assert result.title == "第一次用延时摄影拍日落 - 小红书"
    assert result.text.startswith("作者 山野小记 · ")
    assert "这是视频笔记，时长 1:35：只读到了标题和文字，看不到视频画面，也听不到视频里说了什么。" in result.text
    assert "视频封面附在后面（图 1）。" in result.text
    assert len(result.images) == 1


def test_xiaohongshu_state_is_read_as_a_javascript_literal() -> None:
    # Escaped quotes and backslashes, the word undefined in a string, and </script> in a string: raw (the parser
    # must not cut there) and in the two escaped forms the page uses.
    desc = r'"他说\"undefined 不是 bug\"，代码里写 </script> 也没事 \u003C/script\u003E <\/script>"'
    entry = (
        f'{{"noteId":"{NOTE_ID}","type":"normal","title":"引号\\"测试\\"","desc":{desc},'
        '"lastUpdateTime":undefined,"atUserList":[],"user":{"nickname":"a\\\\b"}}'
    )
    html = page_html(state_js(entry))
    found = xiaohongshu.note_in_state(xiaohongshu.page_state(html), NOTE_ID)
    assert found is not None
    assert found["title"] == '引号"测试"'
    assert found["desc"] == '他说"undefined 不是 bug"，代码里写 </script> 也没事 </script> </script>'
    assert found["lastUpdateTime"] is None
    assert found["user"] == {"nickname": "a\\b"}
    start = html.index("window.__INITIAL_STATE__=") + len("window.__INITIAL_STATE__=")
    state = xiaohongshu.js_object(html, start)
    assert isinstance(state, dict)
    assert state["translate"]["originalCommentIds"] == []
    assert xiaohongshu.js_object('{"a":"never closed', 0) is None
    assert xiaohongshu.js_object('{"a":function(){return 1}}', 0) is None


NOT_FOUND = "https://www.rednote.com/404"
NOT_FOUND_MESSAGE = "当前笔记暂时无法浏览"
RESTRICTED = json.dumps(
    {
        "state": "fail",
        "errorCode": -510014,
        "errMsg": json.dumps(
            {"name": "HTTPBizError", "code": -510014, "data": {"success": False, "msg": "当前内容存在限制无法展示"}},
            ensure_ascii=False,
        ),
    },
    ensure_ascii=False,
)


@pytest.mark.parametrize(
    ("answers", "message"),
    [
        # The note service refuses the note where the request comes from: the state says why.
        ({PAGE: httpx.Response(200, html=page_html(state_js("{}", RESTRICTED)))}, "当前内容存在限制无法展示"),
        # A link without its share token (or a note that is gone): redirected to the 404 page with a message.
        (
            {
                PAGE: httpx.Response(302, headers={"Location": f"{NOT_FOUND}/sec_Ab12Cd34?redirectPath=x"}),
                f"{NOT_FOUND}/sec_Ab12Cd34": httpx.Response(
                    302,
                    headers={
                        "Location": f"{NOT_FOUND}?source=/404/sec_Ab12Cd34&error_code=300031"
                        f"&error_msg={quote(NOT_FOUND_MESSAGE)}"
                    },
                ),
                NOT_FOUND: httpx.Response(200, html="<html><body>发现 发布 通知</body></html>"),
            },
            NOT_FOUND_MESSAGE,
        ),
        # The same page with a code and no message, seen for a share link that had its token.
        (
            {
                PAGE: httpx.Response(302, headers={"Location": f"{NOT_FOUND}?source=note&errorCode=-510001"}),
                NOT_FOUND: httpx.Response(200, html="<html><body>你访问的页面不见了</body></html>"),
            },
            "你访问的页面不见了（错误码 -510001）",
        ),
    ],
)
async def test_xiaohongshu_note_the_site_refuses_is_unreadable(web_page: Routes, answers: dict, message: str) -> None:
    # Unreadable, not gone: a link without its share token gets the same answer, and a remote fetcher may do better.
    web_page.answers.update(answers)
    with pytest.raises(Unreadable) as caught:
        await ask(xiaohongshu.note, LINK, web_page)
    assert f"小红书说「{message}」" in str(caught.value)
    assert "只有从小红书 App 的分享按钮复制的完整链接，未登录的访客才能打开" in str(caught.value)


@pytest.mark.parametrize(
    "answers",
    [
        # A state without the note and without a word on why.
        {PAGE: httpx.Response(200, html=page_html('{"note":{"noteDetailMap":{"undefined":{"note":{}}}}}'))},
        # The login page.
        {
            PAGE: httpx.Response(302, headers={"Location": "https://www.rednote.com/login?redirectPath=x"}),
            "https://www.rednote.com/login": httpx.Response(200, html="<html>登录后查看更多内容</html>"),
        },
        # A captcha.
        {
            PAGE: httpx.Response(302, headers={"Location": "https://www.rednote.com/website-login/captcha?a=1"}),
            "https://www.rednote.com/website-login/captcha": httpx.Response(200, html="<html>安全验证</html>"),
        },
    ],
)
async def test_xiaohongshu_page_without_the_note_falls_back(web_page: Routes, answers: dict) -> None:
    web_page.answers.update(answers)
    assert await ask(xiaohongshu.note, LINK, web_page) is None


def test_xiaohongshu_drops_the_trailing_hashtags_the_topics_line_lists() -> None:
    note = {
        **NOTE,
        "desc": "今天在#西湖[话题]# 走了一圈，很开心\n#徒步[话题]# #周末去哪儿[话题]# ",
        "tagList": [{"name": "西湖"}, {"name": "徒步"}, {"name": "周末去哪儿"}],
    }
    text = xiaohongshu.format_xiaohongshu(note)
    assert "话题：#西湖 #徒步 #周末去哪儿\n\n今天在#西湖 走了一圈，很开心\n\n" in text
    tags = ["旅行", "美食", "徒步"]
    # A hashtag right after a word ends its sentence and stays; the run after it goes.
    assert xiaohongshu.without_trailing_tags("价格见#旅行 #美食", tags) == "价格见#旅行"
    # A trailing hashtag the topics line does not list keeps the whole run.
    assert xiaohongshu.without_trailing_tags("走了一圈 #徒步 #夜爬", tags) == "走了一圈 #徒步 #夜爬"
    assert xiaohongshu.without_trailing_tags("我在学 C#", tags) == "我在学 C#"
    assert xiaohongshu.without_trailing_tags("#徒步", tags) == ""


async def test_xiaohongshu_matches_note_urls_only(web_page: Routes) -> None:
    web_page.answers.update({"www.xiaohongshu.com": note_page(NOTE), "www.rednote.com": note_page(NOTE)})
    async with web_page.client() as client:
        for link in (
            LINK,
            f"https://www.xiaohongshu.com/explore/{NOTE_ID}?xsec_token={TOKEN}",
            f"https://www.rednote.com/explore/{NOTE_ID}/",
        ):
            assert isinstance(await xiaohongshu.note(client, httpx.URL(link)), Extracted), link
        web_page.seen.clear()
        for link in (
            "https://www.xiaohongshu.com/explore",
            "https://www.xiaohongshu.com/explore/6a1b2c3d",
            f"https://www.xiaohongshu.com/explore/{NOTE_ID}0",
            "https://www.xiaohongshu.com/user/profile/5f0000000000000000000001",
            "https://www.xiaohongshu.com/search_result?keyword=%E7%88%AC%E5%B1%B1",
            f"https://www.xiaohongshu.com/explore/{NOTE_ID}/comments",
        ):
            assert await xiaohongshu.note(client, httpx.URL(link)) is None, link
    assert web_page.seen == []


async def test_xiaohongshu_short_link_keeps_the_share_token() -> None:
    routes = Routes(
        {
            "https://xhslink.cn/o/AbCdEf12345": httpx.Response(302, headers={"Location": LINK}),
            "https://xhslink.com/m/ExpiredCode": httpx.Response(200, html="<html>链接已失效</html>"),
        }
    )
    async with routes.client(follow_redirects=True) as client:
        assert await xiaohongshu.short_link(client, httpx.URL("https://xhslink.cn/o/AbCdEf12345")) == LINK
        assert await xiaohongshu.short_link(client, httpx.URL("https://xhslink.com/m/ExpiredCode")) is None
        assert await xiaohongshu.short_link(client, httpx.URL("https://xhslink.com/a/b/c/d")) is None
    assert [str(r.url) for r in routes.seen] == [
        "https://xhslink.cn/o/AbCdEf12345",
        "https://xhslink.com/m/ExpiredCode",
    ]


def test_xiaohongshu_odd_data_does_not_break_the_text() -> None:
    odd = {
        "title": None,
        "desc": 42,
        "time": "yesterday",
        "user": [],
        "interactInfo": {"likedCount": True, "collectedCount": "9" * 40, "commentCount": 10**20, "shareCount": 5},
        "tagList": [None, {"name": 1}, {"name": "猫"}],
        "imageList": [None, {"urlDefault": "javascript:alert(1)"}],
        "type": "video",
        "video": {"capa": {"duration": "long"}},
    }
    text = xiaohongshu.format_xiaohongshu(odd)
    assert text.startswith("作者 未知 · 分享 5\n话题：#猫\n\n（没有正文）\n")
    assert "这是视频笔记：只读到了标题和文字" in text
