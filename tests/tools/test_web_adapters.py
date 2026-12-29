"""Which site adapter reads a URL (host table, then host suffixes, then the path rules of hosted platforms), and
the helpers the adapters share."""

import httpx
import pytest

from yggdrasil.tools.shapes import cn_datetime
from yggdrasil.tools.web.adapters import (
    adapter_for,
    bilibili,
    bluesky,
    discourse,
    douyin,
    netease,
    scholar,
    stackexchange,
    statuspage,
    steam,
    tieba,
    unhashed,
    v2ex,
    weibo,
    xiaohongshu,
)
from yggdrasil.tools.web.adapters.common import fragment_text


@pytest.mark.parametrize(
    ("url", "adapter"),
    [
        ("https://space.stackexchange.com/questions/37775", stackexchange.question),
        ("https://Space.Meta.StackExchange.com/q/1439", stackexchange.question),
        ("https://dl.acm.org/doi/10.1145/3859372", scholar.paper),
        ("https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2019GL086890", scholar.paper),
        ("https://doi.org/10.1145/3859372", scholar.doi_link),
        ("https://forums.swift.org/t/embedded-swift/90355", discourse.topic),
        ("https://status.example.com/incidents/abcdefgh1234", statuspage.incident),
        # A site's own adapter wins over the path rules: V2EX topics have Discourse's path shape.
        ("https://www.v2ex.com/t/694359", v2ex.topic),
        ("https://t.bilibili.com/1274922713566150656", bilibili.page),
        ("https://www.bilibili.com/read/cv40245953", bilibili.page),
        ("https://b23.tv/4ndHiM8", bilibili.short_link),
        ("https://store.steampowered.com/app/895870/", steam.app),
        ("https://bsky.app/profile/bsky.app", bluesky.page),
        ("https://tieba.baidu.com/p/1234567890", tieba.thread),
        ("https://m.weibo.cn/status/AbCdEf123", weibo.post),
        ("https://y.music.163.com/m/song?id=1", netease.page),
        ("https://163cn.tv/AbCd12", netease.page),
        ("https://www.xiaohongshu.com/explore/0123456789abcdef01234567", xiaohongshu.note),
        ("https://xhslink.com/m/AbCdEf12345", xiaohongshu.short_link),
        ("https://www.iesdouyin.com/share/video/7000000000000000001/", douyin.video),
        ("https://v.douyin.com/AbCdEfGh123/", douyin.short_link),
        # Only the publishers known to be walled: Zenodo has the same /doi/ paths and reads by itself.
        ("https://zenodo.org/doi/10.5281/zenodo.3509134", None),
        ("https://notstackexchange.com/questions/1", None),
        ("https://example.com/blog/post", None),
    ],
)
def test_adapter_for_picks_by_host_then_suffix_then_path(url: str, adapter: object) -> None:
    assert adapter_for(httpx.URL(url)) is adapter


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://music.163.com/#/song?id=123456", "https://music.163.com/song?id=123456"),
        ("https://music.163.com/#/playlist?id=7&userid=1", "https://music.163.com/playlist?id=7&userid=1"),
        ("http://music.163.com/#/song?id=1&from=分享", "http://music.163.com/song?id=1&from=%E5%88%86%E4%BA%AB"),
        ("https://music.163.com/#/song?id=1#comment", "https://music.163.com/song?id=1#comment"),
        ("https://music.163.com/#/song?id=1 ", "https://music.163.com/song?id=1"),
        # Only the sites that link that way, and only from their root: elsewhere "#/..." is an ordinary fragment.
        ("https://example.com/#/song?id=1", "https://example.com/#/song?id=1"),
        ("https://music.163.com/song?id=1#/comments", "https://music.163.com/song?id=1#/comments"),
        ("https://music.163.com/#section", "https://music.163.com/#section"),
    ],
)
def test_unhashed_moves_a_hash_route_into_the_path(url: str, expected: str) -> None:
    assert unhashed(url) == expected


def test_fragment_text_falls_back_to_plain_text_when_markdown_conversion_fails() -> None:
    assert (
        fragment_text("<p>See <a href='https://e.com'>this</a> &amp; that.</p>") == "See [this](https://e.com) & that."
    )
    # markdownify calls int() on the start attribute.
    assert fragment_text('<p>Steps:</p><ol start="½"><li>one</li><li>two &amp; three</li></ol>') == (
        "Steps:\none\ntwo & three"
    )


def test_fragment_text_does_not_convert_huge_fragments() -> None:
    # Conversion is quadratic in the length of a list; a hostile page must not hold the process for minutes.
    text = fragment_text("<ol>" + "<li>item</li>" * 10_000 + "</ol>")
    assert text.splitlines() == ["item"] * 10_000  # plain lines, not a numbered Markdown list


def test_cn_datetime_reads_zoneless_stamps_as_utc_and_survives_junk() -> None:
    assert cn_datetime("2026-01-01T00:00:00") == cn_datetime("2026-01-01T00:00:00Z") == "2026-01-01 08:00（北京时间）"
    assert cn_datetime("9999-12-31T23:59:59Z") == cn_datetime(True) == cn_datetime(None) == "未知时间"
