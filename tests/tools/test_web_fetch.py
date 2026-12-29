"""How ``read_url`` gets a page: pages and the cache, the plain-HTTP tier (HTML, documents, JSON, walls), the browser
service, the remote fetcher and the fetch deadline. Last, the pictures the ``read_url`` tool makes handles for."""

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable

import httpx
import pytest

from tests.support.agent import run_ctx
from tests.support.files import text_pdf
from tests.support.qq import FakeQQ
from tests.support.routes import Routes
from yggdrasil.core.errors import ToolError
from yggdrasil.domain import media
from yggdrasil.runs.agent.tools import web as web_tools
from yggdrasil.tools.web.fetch import read_url
from yggdrasil.tools.web.model import Extracted, ImageLink, RemoteFetch, Unreadable

type LocalTier = Callable[[Extracted | Exception], list[str]]

ARTICLE = "<html><head><title>测试文章</title></head><body><article>{}</article></body></html>".format(
    "".join(
        f"<p>这是第 {i} 段正文，内容足够长以便抽取器认为它是正文的一部分，而不是导航或者页脚。</p>" for i in range(20)
    )
)
PAGE = "https://example.com/a"
BLOCK_PAGE = (
    "<html><head><title>Reddit - Dive into anything</title></head><body>"
    "<p>You've been blocked by network security.</p><p>To continue, log in to your Reddit account.</p></body></html>"
)


def _page(title: str, body: str) -> str:
    return f"<html><head><title>{title}</title></head><body>{body}</body></html>"


# --------------------------------------------------------------------------- pages and cache

THREE_PAGES = Extracted("https://example.com/a", "标题", "\n\n".join(["甲" * 40, "乙" * 40, "丙" * 40]), "http")


async def test_read_url_selects_page_and_caches(local_tier: LocalTier) -> None:
    reads = local_tier(THREE_PAGES)
    first = await read_url("https://example.com/a", max_chars=50)
    last = await read_url("https://example.com/a", max_chars=50, page=3)
    assert (first.page, first.pages, first.truncated, first.text) == (1, 3, True, "甲" * 40)
    assert (last.page, last.truncated, last.text) == (3, False, "丙" * 40)
    assert reads == ["https://example.com/a"]


async def test_read_url_page_out_of_range(local_tier: LocalTier) -> None:
    local_tier(THREE_PAGES)
    with pytest.raises(ToolError, match="共 3 页"):
        await read_url("https://example.com/a", max_chars=50, page=4)


async def test_read_url_reads_a_hash_route_as_its_page(local_tier: LocalTier) -> None:
    reads = local_tier(THREE_PAGES)
    await read_url("https://music.163.com/#/song?id=123456")
    assert reads == ["https://music.163.com/song?id=123456"]


# --------------------------------------------------------------------------- plain HTTP


async def test_gbk_page_without_header_charset_uses_meta(web_page: Routes) -> None:
    html = ARTICLE.replace("<head>", '<head><meta charset="gbk">').encode("gbk")
    web_page.answers["example.com"] = httpx.Response(200, content=html, headers={"content-type": "text/html"})
    assert "这是第 3 段正文" in (await read_url("https://example.com/post")).text


async def test_a_page_lists_its_pictures_with_page_one(web_page: Routes) -> None:
    pictures = (
        '<img src="/logo.png" width="40" height="40" alt="logo">'
        '<img alt="立绘" width="893" height="1600" src="/a-640.webp" srcSet="/a-640.webp 640w, /a-1920.webp 1920w">'
        '<img src="data:image/gif;base64,R0lGOD" data-src="https://cdn.example.com/lazy.jpg" alt="懒加载">'
        '<img src="/icon.svg" alt="图标"><img src="/a-640.webp">'
        '<picture><source srcset="/p-200.webp 200w,/p-400.webp 400w" type="image/webp">'
        '<img src="/1x1.gif" width="200" height="200" alt="应用图标"></picture>'
        '<img srcset="https://cdn.example.com/w_200,h_300/c.jpg 1x, https://cdn.example.com/w_400,h_600/c.jpg 2x">'
    )
    html = ARTICLE.replace(
        "<head>", '<head><meta property="og:image" content="https://cdn.example.com/hero.webp">'
    ).replace("<article>", f"<article>{pictures}")
    web_page.answers["example.com"] = httpx.Response(200, html=html)
    first = await read_url("https://example.com/post", max_chars=200)
    assert first.images == [
        "https://cdn.example.com/hero.webp",
        "https://example.com/a-1920.webp",
        "https://cdn.example.com/lazy.jpg",
        "https://example.com/a-640.webp",
        "https://example.com/p-400.webp",
        "https://cdn.example.com/w_400,h_600/c.jpg",
    ]
    assert first.image_labels == ["页面主图", "立绘 · 893×1600", "懒加载", "", "应用图标 · 200×200", ""]
    later = await read_url("https://example.com/post", max_chars=200, page=2)
    assert (later.images, later.image_labels) == ([], [])


async def test_block_page_without_browser_raises(web_page: Routes) -> None:
    web_page.answers["example.com"] = httpx.Response(200, html=BLOCK_PAGE)
    with pytest.raises(ToolError, match="拒绝"):
        await read_url(PAGE)


@pytest.mark.parametrize(
    ("ctype", "says"),
    [("video/mp4", "音视频"), ("application/x-msdownload", "无法识别"), ("text/event-stream", "不支持")],
)
async def test_non_page_responses_raise(web_page: Routes, ctype: str, says: str) -> None:
    web_page.answers["example.com"] = httpx.Response(200, content=b"\x00", headers={"content-type": ctype})
    with pytest.raises(ToolError, match=says):
        await read_url("https://example.com/x")


async def test_pdf_link_is_parsed_as_document(web_page: Routes) -> None:
    pdf = text_pdf("Linked PDF body")
    web_page.answers["example.com"] = httpx.Response(200, content=pdf, headers={"content-type": "application/pdf"})
    result = await read_url("https://example.com/files/paper.pdf")
    assert (result.via, result.title) == ("document:pdf", "paper.pdf")
    assert "Linked PDF body" in result.text


@pytest.mark.parametrize(
    ("path", "ctype", "body"),
    [
        ("feed", "application/rss+xml", "<?xml version='1.0'?><rss><channel><title>更新日志</title></channel></rss>"),
        ("sitemap.xml", "text/xml", "<urlset><url><loc>https://example.com/更新日志</loc></url></urlset>"),
        ("values.yaml", "application/yaml", "name: 更新日志\n"),
        ("notes.md", "application/octet-stream", "# 更新日志\n"),
        ("README.md", "text/html", "# 更新日志\n"),
    ],
)
async def test_text_files_are_read_as_they_are(web_page: Routes, path: str, ctype: str, body: str) -> None:
    web_page.answers["example.com"] = httpx.Response(200, content=body.encode(), headers={"content-type": ctype})
    result = await read_url(f"https://example.com/{path}")
    assert (result.via, result.text) == ("document:text", body.strip())


async def test_a_page_about_a_file_is_read_as_a_page(web_page: Routes) -> None:
    # A code host's view of a file: HTML under the file's own name.
    web_page.answers["example.com"] = httpx.Response(200, html="<!-- view -->\n" + ARTICLE)
    result = await read_url("https://example.com/acme/widget/README.md")
    assert result.via == "http"
    assert "<p>" not in result.text


async def test_an_image_link_reports_its_final_url(web_page: Routes) -> None:
    web_page.answers["example.com"] = httpx.Response(200, content=b"\x89PNG", headers={"content-type": "image/png"})
    with pytest.raises(ImageLink) as raised:
        await read_url("https://example.com/pic")
    assert raised.value.url == "https://example.com/pic"


@pytest.mark.parametrize(("status", "remote_calls"), [(404, []), (410, []), (500, ["https://example.com/x"])])
async def test_only_a_gone_page_skips_the_remote_fetcher(
    web_page: Routes, status: int, remote_calls: list[str]
) -> None:
    web_page.answers["example.com"] = httpx.Response(status, html="<p>error</p>")
    calls: list[str] = []
    with pytest.raises(ToolError, match=f"HTTP {status}"):
        await read_url("https://example.com/x", remote=_remote(None, calls))
    assert calls == remote_calls


def _commit(sha: str, message: str) -> dict:
    user = {
        "login": "octocat",
        "id": 10001,
        "node_id": "MDQ6VXNlcjEwMDAx",
        "avatar_url": "https://avatars.example.com/u/10001?v=4",
        "gravatar_id": "",
        "url": "https://api.example.com/users/octocat",
        "html_url": "https://example.com/octocat",
        "followers_url": "https://api.example.com/users/octocat/followers",
        "following_url": "https://api.example.com/users/octocat/following{/other_user}",
        "type": "User",
    }
    return {
        "sha": sha,
        "node_id": "C_kwDOAAAB",
        "commit": {
            "author": {"name": "Octo Cat", "email": "octo@example.com", "date": "2026-01-02T03:04:05Z"},
            "message": message,
            "url": f"https://api.example.com/repos/acme/widget/git/commits/{sha}",
            "comment_count": 0,
            "verification": {
                "verified": True,
                "reason": "valid",
                "signature": "-----BEGIN PGP SIGNATURE-----\n\niHUEABYKAB0WIQ\n-----END PGP SIGNATURE-----",
                "payload": f"tree {sha}\nauthor Octo Cat <octo@example.com> 1767323045 +0000\n\n{message}",
            },
        },
        "html_url": f"https://example.com/acme/widget/commit/{sha}",
        "author": user,
        "parents": [],
        "homepage": None,
    }


async def test_json_api_response_keeps_values_and_drops_noise(web_page: Routes) -> None:
    payload = [_commit("a" * 40, "fix: handle empty input"), _commit("b" * 40, "docs: usage\n\nMore detail.")]
    body = json.dumps(payload, indent=2).encode()
    ctype = "application/vnd.github+json"  # vendor "+json" types are read as JSON too
    web_page.answers["api.example.com"] = httpx.Response(200, content=body, headers={"content-type": ctype})
    result = await read_url("https://api.example.com/repos/acme/widget/commits")
    assert result.via == "document:json"
    note, text = result.text.split("\n\n", 1)
    assert note == "（JSON 数据，已精简：去掉了空值、node_id、头像、API 链接和签名等字段）"
    for kept in (
        "- sha: " + "a" * 40,
        "message: fix: handle empty input",
        'message: "docs: usage\\n\\nMore detail."',
        "verification: {verified: true, reason: valid}",
        "author: {login: octocat, id: 10001, html_url: https://example.com/octocat, type: User}",
        "comment_count: 0",
    ):
        assert kept in text
    for noise in ("node_id", "avatar", "gravatar", "followers_url", "api.example.com", "PGP", "tree aaaa", "null"):
        assert noise not in text
    assert f"\n\n- sha: {'b' * 40}" in text  # one paragraph per item: pages break between items
    assert len(text) < len(body) / 2


async def test_compacted_json_keeps_every_list_element(web_page: Routes) -> None:
    payload = {"t": [1, 2, 3, 4], "v": [10.5, None, 0, 7], "rows": [["a", None], [], {}], "gone": None, "none": []}
    web_page.answers["api.example.com"] = httpx.Response(200, json=payload)
    result = await read_url("https://api.example.com/series")
    text = result.text.split("\n\n", 1)[1]
    assert text == "t: [1, 2, 3, 4]\nv: [10.5, null, 0, 7]\nrows:\n  - [a, null]\n  - []\n  - {}"


# --------------------------------------------------------------------------- browser service

BROWSER = "http://browser.example.com"


def _site(routes: Routes, plain: str, status: int = 200, **rendered: str) -> None:
    """``example.com`` as plain HTTP gets it, and the HTML each browser engine renders (engines not named fail)."""

    def render(request: httpx.Request) -> httpx.Response:
        asked = json.loads(request.content)
        if (html := rendered.get(asked["engine"])) is None:
            return httpx.Response(500, text="chrome crashed")
        return httpx.Response(200, json={"final_url": asked["url"], "html": html})

    routes.answers.update({"example.com": httpx.Response(status, html=plain), "browser.example.com": render})


def _engines(routes: Routes) -> list[str]:
    """The engines the browser service was asked to render with, in order."""
    return [json.loads(r.content)["engine"] for r in routes.seen if r.url.host == "browser.example.com"]


async def test_block_page_escalates_to_the_next_browser_engine(web_page: Routes) -> None:
    _site(web_page, BLOCK_PAGE, patchright=BLOCK_PAGE, nodriver=ARTICLE)
    result = await read_url(PAGE, browser_url=BROWSER)
    assert _engines(web_page) == ["patchright", "nodriver"]
    assert (result.via, result.title) == ("browser:nodriver", "测试文章")


async def test_block_page_is_never_kept_when_the_browser_fails(web_page: Routes) -> None:
    _site(web_page, BLOCK_PAGE)
    with pytest.raises(Unreadable, match="渲染失败"):
        await read_url(PAGE, browser_url=BROWSER)
    assert _engines(web_page) == ["patchright", "nodriver"]


async def test_browser_failures_keep_the_plain_http_text(web_page: Routes) -> None:
    _site(web_page, _page("t", "<p>short plain text</p>"))
    result = await read_url(PAGE, browser_url=BROWSER)
    assert _engines(web_page) == ["patchright", "nodriver"]
    assert (result.via, result.text) == ("http", "short plain text")


async def test_browser_stops_at_a_captcha_wall(web_page: Routes) -> None:
    _site(web_page, BLOCK_PAGE, patchright=_page("安全验证", "<p>请完成下方验证码</p>"), nodriver=ARTICLE)
    with pytest.raises(ToolError, match="验证"):
        await read_url(PAGE, browser_url=BROWSER)
    assert _engines(web_page) == ["patchright"]  # no captcha fighting: the second engine is not tried


async def test_browser_does_not_escalate_on_plain_empty_shell(web_page: Routes) -> None:
    _site(web_page, SPA_SHELL, patchright=SPA_SHELL, nodriver=ARTICLE)
    calls: list[str] = []
    result = await read_url("https://example.com/app", browser_url=BROWSER, remote=_remote(REMOTE_PAGE, calls))
    assert _engines(web_page) == ["patchright"]
    assert result.via == "remote:deepseek"
    assert calls == ["https://example.com/app"]


async def test_browser_reports_a_challenge_both_engines_saw(web_page: Routes) -> None:
    challenge = _page("Just a moment...", "<p>Checking if the site connection is secure</p>")
    _site(web_page, challenge, patchright=challenge, nodriver=challenge)
    with pytest.raises(ToolError, match="just a moment"):
        await read_url("https://example.com/a", browser_url=BROWSER)
    assert _engines(web_page) == ["patchright", "nodriver"]


async def test_cloudflare_challenge_in_chinese_escalates_like_the_english_one(web_page: Routes) -> None:
    # The plain tier gets the English page with a 403; the browser service's Chrome is zh-CN and gets this one.
    challenge = _page("请稍候…", "<p>www.example.com 正在进行安全验证</p><p>本网站使用安全服务防护恶意自动程序。</p>")
    _site(web_page, _page("Just a moment...", ""), 403, patchright=challenge, nodriver=ARTICLE)
    result = await read_url(PAGE, browser_url=BROWSER)
    assert _engines(web_page) == ["patchright", "nodriver"]
    assert result.via == "browser:nodriver"


async def test_adapter_tripping_on_odd_api_data_leaves_the_page_to_the_generic_reader(web_page: Routes) -> None:
    web_page.answers.update(
        {
            "hn.algolia.com": httpx.Response(200, json=["soon"]),
            "news.ycombinator.com": httpx.Response(200, html=ARTICLE),
        }
    )
    result = await read_url("https://news.ycombinator.com/item?id=1")
    assert (result.via, result.title) == ("http", "测试文章")


SPA_SHELL = (
    '<html><head><title>Ore</title><script type="module" src="/app.js"></script></head>'
    '<body><div id="root"></div></body></html>'
)


async def test_a_404_app_shell_is_rendered(web_page: Routes) -> None:
    # A single-page app on GitHub Pages: every deep link is the app's 404.html, which renders the page.
    _site(web_page, SPA_SHELL, 404, patchright=ARTICLE)
    result = await read_url("https://example.com/docs/content", browser_url=BROWSER)
    assert (result.via, result.title) == ("browser", "测试文章")
    assert result.text.startswith("（服务器对这个地址回复 HTTP 404")
    assert "这是第 3 段正文" in result.text


@pytest.mark.parametrize(
    ("page", "rendered"),
    [
        (_page("404", "<p>File not found</p><script>track()</script>"), ARTICLE),  # a real error page has text
        (SPA_SHELL, ""),  # the app renders nothing
    ],
)
async def test_a_404_stays_gone_unless_an_app_renders_it(web_page: Routes, page: str, rendered: str) -> None:
    _site(web_page, page, 404, patchright=rendered, nodriver=rendered)
    with pytest.raises(ToolError, match="不存在或已删除"):
        await read_url("https://example.com/docs/content", browser_url=BROWSER)


# Anubis' proof-of-work page, localized from Accept-Language: long enough to pass as an article.
ANUBIS_PAGE = _page(
    "LiberNT",
    "<h1>正在确认你是不是机器人！</h1><p>加载中...</p><p>"
    + "您会看到这个画面，是因为网站管理员启用了 Anubis 来保护服务器，避免 AI 公司大量爬取网站内容。" * 4
    + "</p>",
)


@pytest.mark.parametrize(
    ("html", "renders"),
    [
        (_page("Just a moment...", "<p>Checking if the site connection is secure</p>"), True),
        (ANUBIS_PAGE, True),
        (_page("安全验证", "<p>请完成下方验证码</p>"), False),
    ],
)
async def test_plain_http_sends_js_challenges_but_not_captchas_to_the_browser(
    web_page: Routes, html: str, renders: bool
) -> None:
    _site(web_page, html, patchright=ARTICLE)
    if renders:
        assert (await read_url(PAGE, browser_url=BROWSER)).via == "browser"
    else:
        with pytest.raises(ToolError, match="验证"):
            await read_url(PAGE, browser_url=BROWSER)
        assert _engines(web_page) == []


async def test_a_forced_browser_read_skips_plain_http(web_page: Routes) -> None:
    _site(web_page, _page("plain", "<p>plain text</p>"), patchright=ARTICLE)
    result = await read_url(PAGE, browser_url=BROWSER, browser=True)
    assert (result.via, result.title) == ("browser", "测试文章")
    assert [r.url.host for r in web_page.seen] == ["browser.example.com"]


async def test_a_forced_browser_read_without_the_browser_tier_says_so(web_page: Routes) -> None:
    with pytest.raises(ToolError, match="浏览器"):
        await read_url("https://example.com/b", browser=True)
    assert web_page.seen == []


# --------------------------------------------------------------------------- remote fetcher


def _remote(answer: Extracted | None, calls: list[str]) -> RemoteFetch:
    async def fetch(url: str) -> Extracted | None:
        calls.append(url)
        return answer

    return fetch


REMOTE_PAGE = Extracted("https://example.com/a", "远程", "远程正文。" * 100, "remote:deepseek")


async def test_remote_reads_what_the_local_tiers_could_not(local_tier: LocalTier) -> None:
    local_tier(Unreadable("网站拒绝了自动访问"))
    calls: list[str] = []
    result = await read_url("https://example.com/a", remote=_remote(REMOTE_PAGE, calls))
    assert (result.via, result.title, result.text) == ("remote:deepseek", "远程", REMOTE_PAGE.text)
    assert calls == ["https://example.com/a"]


@pytest.mark.parametrize(
    "answer",
    [None, Extracted("https://example.com/a", "安全验证", "请完成验证码", "remote:deepseek")],
)
async def test_remote_without_content_or_with_a_wall_keeps_the_local_error(
    local_tier: LocalTier, answer: Extracted | None
) -> None:
    local_tier(Unreadable("网站拒绝了自动访问"))
    with pytest.raises(Unreadable, match="拒绝"):
        await read_url("https://example.com/a", remote=_remote(answer, []))


async def test_remote_replaces_a_rendered_shell_but_not_a_short_adapter_answer(local_tier: LocalTier) -> None:
    calls: list[str] = []
    local_tier(Extracted("https://example.com/a", "米游社", "Loading...\n\n数据加载中", "browser"))
    assert (await read_url("https://example.com/a", remote=_remote(REMOTE_PAGE, calls))).via == "remote:deepseek"
    local_tier(Extracted("https://t.me/c/1", "频道", "频道：c\n\n短消息", "telegram"))
    assert (await read_url("https://t.me/c/1", remote=_remote(REMOTE_PAGE, calls))).via == "telegram"
    assert calls == ["https://example.com/a"]


# --------------------------------------------------------------------------- deadline


async def test_stalled_adapter_or_download_times_out(web_page: Routes) -> None:
    async def stalled(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(60)
        return httpx.Response(504)

    async def trickle() -> AsyncIterator[bytes]:
        while True:
            await asyncio.sleep(0.001)
            yield b"x"

    web_page.answers.update(
        {
            "status.example.com": stalled,  # the Statuspage adapter's API call
            "example.com": lambda r: httpx.Response(200, headers={"content-type": "text/html"}, content=trickle()),
        }
    )
    started = time.perf_counter()
    for url in ("https://status.example.com/incidents/abcd1234efgh", "https://example.com/slow"):
        with pytest.raises(Unreadable, match="网页加载超时"):
            await read_url(url, timeout=0.01)
    assert time.perf_counter() - started < 10


# --------------------------------------------------------------------------- pictures as handles


async def test_an_image_link_becomes_an_image_handle(web_page: Routes) -> None:
    web_page.answers["example.com"] = httpx.Response(200, content=b"\x89PNG", headers={"content-type": "image/png"})
    ctx = run_ctx()
    assert "img#1" in str(await web_tools.read_url(ctx, "https://example.com/cat"))
    assert ctx.deps.handles.items["img#1"].data == {"url": "https://example.com/cat", "source": "web"}


async def test_a_pages_picture_is_downloaded_with_the_pages_site_as_referer(
    local_tier: LocalTier, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Weibo's image host answers 403 to a browser-like request that does not come from a Weibo page.
    local_tier(Extracted("https://weibo.com/1/Abc", "帖子", "正文", "weibo", images=["https://img.example.com/a.jpg"]))
    ctx = run_ctx()
    assert "图 1 = img#1" in str(await web_tools.read_url(ctx, "https://weibo.com/1/Abc"))
    cdn = Routes({"img.example.com": httpx.Response(200, content=b"jpg")})
    monkeypatch.setattr(media, "guarded_client", cdn.client)
    assert await media.media_bytes(FakeQQ(), 1, 2, ctx.deps.handles.items["img#1"], 1024) == (b"jpg", "file")
    assert [r.headers.get("referer") for r in cdn.seen] == ["https://weibo.com/"]
