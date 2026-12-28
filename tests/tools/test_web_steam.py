"""The Steam adapter of ``read_url``: the store APIs instead of the age-gated, region-dependent store page."""

import json

import httpx

from tests.support.routes import Routes
from tests.support.web import ask, read
from yggdrasil.tools.web import Extracted
from yggdrasil.tools.web.adapters import steam
from yggdrasil.tools.web.model import API_USER_AGENT

APPDETAILS = "https://store.steampowered.com/api/appdetails"
GET_ITEMS = "https://api.steampowered.com/IStoreBrowseService/GetItems/v1/"
HEADER = "https://shared.akamai.steamstatic.com/store_item_assets/steam/apps/4242/header.jpg?t=1"
GAME = {
    "type": "game",
    "name": "Skyward Courier",
    "steam_appid": 4242,
    "required_age": "16",
    "is_free": False,
    "controller_support": "full",
    "dlc": [4243, 4244],
    "about_the_game": (
        '<h2 class="bb_tag"><strong>Deliver the mail</strong></h2><p class="bb_paragraph">'
        '<span class="bb_img_ctn"><video class="bb_img" autoplay muted loop poster="https://example.com/clip.avif">'
        '<source src="https://example.com/clip.webm" type="video/webm"></video></span></p>'
        "<p>Fly parcels across <i>floating islands</i>.<br>Rain or shine.</p>"
    ),
    "short_description": "A cosy airship &quot;delivery&quot; game.",
    "supported_languages": (
        "英语<strong>*</strong>, 日语, 简体中文<strong>*</strong><br><strong>*</strong>具有完全音频支持的语言"
    ),
    "header_image": HEADER,
    "website": "https://courier.example.com",
    "pc_requirements": {
        "minimum": (
            '<strong>最低配置:</strong><br><ul class="bb_ul"><li><strong>操作系统:</strong> Windows 10<br></li>'
            "<li><strong>内存:</strong> 8 GB RAM<br></li></ul>"
        )
    },
    "developers": ["Example Works"],
    "publishers": ["Example Works", "Sample Publishing"],
    "price_overview": {
        "currency": "CNY",
        "initial": 8000,
        "final": 4000,
        "discount_percent": 50,
        "initial_formatted": "¥ 80.00",
        "final_formatted": "¥ 40.00",
    },
    "platforms": {"windows": True, "mac": False, "linux": True},
    "metacritic": {"score": 81, "url": "https://www.metacritic.com/game/skyward-courier"},
    "categories": [{"id": 2, "description": "单人"}, {"id": 22, "description": "Steam 成就"}],
    "genres": [{"id": "25", "description": "冒险"}, {"id": "23", "description": "独立"}],
    "recommendations": {"total": 12345},
    "release_date": {"coming_soon": False, "date": "2025 年 3 月 4 日"},
    "content_descriptors": {"ids": [2], "notes": "Cartoon violence."},
    "ratings": {"pegi": {"rating": "12", "descriptors": "Violence"}},
}
ITEM = {
    "item_type": 0,
    "id": 4242,
    "success": 1,
    "visible": True,
    "name": "Skyward Courier",
    "reviews": {
        "summary_filtered": {
            "review_count": 18931,
            "percent_positive": 94,
            "review_score": 8,
            "review_score_label": "特别好评",
        },
        "summary_language_specific": {
            "review_count": 3001,
            "percent_positive": 91,
            "review_score": 8,
            "review_score_label": "特别好评",
        },
    },
    "best_purchase_option": {"active_discounts": [{"discount_end_date": 1796950800}]},
}


def _details(appid: int, data: dict | None) -> httpx.Response:
    entry = {"success": True, "data": data} if data is not None else {"success": False}
    return httpx.Response(200, json={str(appid): entry})


def _routes(cn: dict | None = GAME, us: dict | None = None, item: httpx.Response | None = None) -> Routes:
    def details(request: httpx.Request) -> httpx.Response:
        return _details(4242, cn if request.url.params["cc"] == "cn" else us)

    return Routes(
        {APPDETAILS: details, GET_ITEMS: item or httpx.Response(200, json={"response": {"store_items": [ITEM]}})}
    )


async def test_steam_app_reads_facts_price_reviews_and_description() -> None:
    routes = _routes()
    result = await read(steam.app, "https://store.steampowered.com/app/4242/Skyward_Courier/?l=en", routes)
    assert (result.final_url, result.title, result.via, result.images) == (
        "https://store.steampowered.com/app/4242/",
        "Skyward Courier - Steam",
        "steam",
        [HEADER],
    )
    lines = result.text.splitlines()
    assert lines[:3] == [
        "Skyward Courier",
        "游戏 · 开发商 Example Works · 发行商 Example Works、Sample Publishing · 发行于 2025 年 3 月 4 日 · "
        "价格 ¥ 40.00（国区，-50%，原价 ¥ 80.00） · 折扣截止 2026-12-11 09:00（北京时间） · "
        "用户评测 特别好评（共 1.9万 篇，94% 好评）",
        "简体中文评测：特别好评（共 3001 篇，91% 好评）",
    ]
    assert "平台：Windows、Linux、完整支持手柄" in lines
    assert "类型：冒险、独立" in lines
    assert "支持语言（3 种，含简体中文，带 * 的有完整语音）：英语*、日语、简体中文*" in lines
    assert "媒体评分：Metacritic 81" in lines
    assert "年龄分级：Steam 要求年满 16 岁 · PEGI 12" in lines
    assert "内容说明：频繁暴力或血腥；Cartoon violence." in lines
    assert "DLC：2 个" in lines
    assert '简介：A cosy airship "delivery" game.' in lines
    assert "最低配置（PC）：\n- 操作系统: Windows 10\n- 内存: 8 GB RAM" in result.text
    assert result.text.endswith("## **Deliver the mail**\n\nFly parcels across *floating islands*.\nRain or shine.")
    assert "clip" not in result.text
    items, details = sorted(routes.seen, key=lambda r: r.url.host)
    assert (details.url.params["appids"], details.url.params["cc"], details.url.params["l"]) == (
        "4242",
        "cn",
        "schinese",
    )
    query = json.loads(items.url.params["input_json"])
    assert query["ids"] == [{"appid": 4242}]
    assert query["context"]["country_code"] == "CN"
    assert all(r.headers["User-Agent"] == API_USER_AGENT for r in routes.seen)


async def test_steam_app_urls_match_and_other_store_pages_fall_back() -> None:
    routes = _routes()
    async with routes.client() as client:
        for link in (
            "https://store.steampowered.com/app/4242",
            "https://store.steampowered.com/app/4242/",
            "https://store.steampowered.com/app/4242/Skyward_Courier",
            "https://store.steampowered.com/agecheck/app/4242/",
            "https://store.steampowered.com/agecheck/app/4242?snr=1_direct",
        ):
            result = await steam.app(client, httpx.URL(link))
            assert isinstance(result, Extracted), link
            assert result.final_url == "https://store.steampowered.com/app/4242/"
        seen = len(routes.seen)
        for other in (
            "https://store.steampowered.com/",
            "https://store.steampowered.com/bundle/4242/Courier_Bundle/",
            "https://store.steampowered.com/sub/4242/",
            "https://store.steampowered.com/search/?term=courier",
            "https://store.steampowered.com/app/",
            "https://store.steampowered.com/app/courier/",
            "https://store.steampowered.com/app/4242/Skyward_Courier/reviews/",
            "https://store.steampowered.com/app/" + "9" * 19 + "/",
            "https://store.steampowered.com/news/app/4242",
        ):
            assert await steam.app(client, httpx.URL(other)) is None, other
    assert len(routes.seen) == seen


async def test_steam_app_not_sold_in_china_is_priced_in_the_us_store() -> None:
    us = {**GAME, "price_overview": {"discount_percent": 0, "final_formatted": "$19.99", "initial_formatted": "$19.99"}}
    routes = _routes(cn=None, us=us)
    result = await read(steam.app, "https://store.steampowered.com/app/4242/", routes)
    assert "价格 $19.99（美区，国区不出售）" in result.text
    assert [r.url.params["cc"] for r in routes.seen if r.url.host == "store.steampowered.com"] == ["cn", "us"]
    countries = [
        json.loads(r.url.params["input_json"])["context"]["country_code"]
        for r in routes.seen
        if r.url.host == "api.steampowered.com"
    ]
    assert sorted(countries) == ["CN", "US"]


async def test_steam_missing_app_or_unavailable_api_falls_back() -> None:
    routes = _routes(cn=None, us=None)
    assert await ask(steam.app, "https://store.steampowered.com/app/4242/", routes) is None
    down = Routes({APPDETAILS: httpx.Response(429), GET_ITEMS: httpx.Response(200, json={})})
    assert await ask(steam.app, "https://store.steampowered.com/app/4242/", down) is None
    # A rate-limited store answers 200 with ``null``: no second region either.
    nulled = Routes({APPDETAILS: httpx.Response(200, json=None), GET_ITEMS: httpx.Response(500)})
    assert await ask(steam.app, "https://store.steampowered.com/app/4242/", nulled) is None
    assert sum(r.url.host == "store.steampowered.com" for r in nulled.seen) == 1


async def test_steam_failed_review_request_keeps_the_page_with_the_review_count() -> None:
    routes = _routes(item=httpx.Response(500))
    result = await read(steam.app, "https://store.steampowered.com/app/4242/", routes)
    facts = result.text.splitlines()[1]
    assert facts.endswith("价格 ¥ 40.00（国区，-50%，原价 ¥ 80.00） · 用户评测 共 1.2万 篇")
    assert "简体中文评测" not in result.text


def test_steam_price_lines_for_free_unreleased_and_full_price_apps() -> None:
    def facts(data: dict, item: dict | None = None, region: str = "") -> str:
        return steam.format_steam({**GAME, **data}, item, region).splitlines()[1]

    assert " · 免费 · " in facts({"is_free": True, "price_overview": None})
    assert " · 免费（美区，国区不出售） · " in facts({"is_free": True}, region="美区")
    unreleased = facts(
        {
            "price_overview": None,
            "release_date": {"coming_soon": True, "date": "2027 年第一季度"},
            "recommendations": None,
        },
        {**ITEM, "reviews": {"summary_filtered": {"review_count": 0, "review_score": 0}}},
    )
    assert unreleased.endswith(" · 尚未发行（预计 2027 年第一季度） · 尚未开售 · 暂无用户评测")
    full = {"discount_percent": 0, "final_formatted": "¥ 80.00", "initial_formatted": "¥ 80.00"}
    assert " · 价格 ¥ 80.00（国区） · " in facts({"price_overview": full}, ITEM)
    few = {
        "summary_filtered": {
            "review_count": 7,
            "percent_positive": 100,
            "review_score": 0,
            "review_score_label": "7 篇用户评测",
        }
    }
    assert facts({}, {"reviews": few}).endswith(" · 用户评测 共 7 篇，100% 好评")


def test_steam_dlc_names_its_base_game_and_odd_data_does_not_break() -> None:
    dlc = {**GAME, "type": "dlc", "fullgame": {"appid": "4242", "name": "Skyward Courier"}, "dlc": None}
    text = steam.format_steam(dlc, None, "")
    assert text.splitlines()[1].startswith("DLC · ")
    assert "本体游戏：Skyward Courier（https://store.steampowered.com/app/4242/）" in text
    assert "DLC：" not in text
    odd = {
        "name": None,
        "type": 7,
        "developers": "Example Works",
        "price_overview": {"discount_percent": "50", "final_formatted": 4000},
        "release_date": [],
        "categories": [None, {"description": 3}, {"description": "#category_x"}],
        "supported_languages": ["英语"],
        "metacritic": {"score": 10**20},
        "required_age": "9" * 50,
        "ratings": {"pegi": None},
        "content_descriptors": {"ids": "1", "notes": 5},
        "fullgame": {"appid": "../1"},
        "pc_requirements": [],
        "about_the_game": None,
        "demos": [{"appid": "1"}],
    }
    item = {"reviews": {"summary_filtered": {"review_count": -1}}, "best_purchase_option": {"active_discounts": [{}]}}
    assert steam.format_steam(odd, item, "").splitlines() == ["Steam 应用", "应用 · 暂无售价 · 暂无用户评测"]
