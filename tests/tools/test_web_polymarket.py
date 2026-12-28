"""The Polymarket adapter of ``read_url``: an event's markets and odds from the Gamma API."""

import json
from datetime import UTC, datetime

import httpx

from tests.support.routes import Routes
from tests.support.web import ask, read
from yggdrasil.tools.web.adapters import polymarket

EVENTS_API = "https://gamma-api.polymarket.com/events"
MARKETS_API = "https://gamma-api.polymarket.com/markets"
RULES = 'This market will resolve to "Yes" if Acme releases Widget 2 by the listed date (ET).'


def _market(slug: str, label: str, yes: str, **extra: object) -> dict:
    """A yes/no market as the API sends it: arrays and most numbers encoded as strings."""
    return {
        "slug": slug,
        "question": f"Widget 2 released by {label}?",
        "groupItemTitle": label,
        "description": RULES,
        "outcomes": '["Yes", "No"]',
        "outcomePrices": json.dumps([yes, str(round(1 - float(yes), 4))]),
        "volume": "1500.25",
        "active": True,
        "closed": False,
        "endDate": "2026-12-31T23:59:00Z",
        **extra,
    }


EVENT = {
    "slug": "widget-2-released-by",
    "title": "Widget 2 released by...?",
    "description": RULES,
    "volume": 12345.6,
    "liquidity": "2000",
    "endDate": "2027-01-01T04:59:00Z",
    "active": True,
    "closed": False,
    "negRisk": False,
    "markets": [
        _market("widget-2-september", "September 30", "0", closed=True, outcomePrices='["0", "1"]'),
        _market("widget-2-december", "December 31", "0.21", oneDayPriceChange=0.025, volumeNum=6573.07),
        _market("widget-2-november", "November 30", "0.0125", oneDayPriceChange="-0.004"),
        _market("widget-2-march", "March 31", "0.6", description="Resolves on the March 31 announcement only."),
        # An unlaunched placeholder: the page hides it.
        {"slug": "widget-2-person-p", "groupItemTitle": "Person P", "outcomes": '["Yes", "No"]', "active": False},
    ],
}
NOW = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)


async def test_polymarket_event_lists_markets_by_probability() -> None:
    routes = Routes({EVENTS_API: httpx.Response(200, json=[EVENT])})
    result = await read(polymarket.event, "https://polymarket.com/zh/event/widget-2-released-by", routes)
    for other in (
        "https://polymarket.com/",
        "https://polymarket.com/sports/live",
        "https://polymarket.com/zh/markets",
        "https://polymarket.com/profile/someone",
        "https://polymarket.com/event/a/b/c",
    ):
        assert await ask(polymarket.event, other, routes) is None
    assert [r.url.params["slug"] for r in routes.seen] == ["widget-2-released-by"]
    assert result.final_url == "https://polymarket.com/event/widget-2-released-by"
    assert (result.title, result.via) == ("Widget 2 released by...? | Polymarket", "polymarket")
    text = result.text
    assert text.startswith(
        "Widget 2 released by...?\n总交易量 $12,346 · 流动性 $2,000 · 截止 2027-01-01 12:59（北京时间） · 交易中\n"
        "价格即市场交易隐含的概率，读取于"
    )
    assert (
        "各市场（共 4 个，3 个仍在交易；按 Yes 概率从高到低，已结束的排在最后）：\n"
        "- March 31：60% · 交易量 $1,500\n"
        "- December 31：21% · 24 小时 +2.5 个百分点 · 交易量 $6,573\n"
        "- November 30：1.2% · 24 小时 -0.4 个百分点 · 交易量 $1,500\n"
        "- September 30：已结束，结果 No · 交易量 $1,500\n"
    ) in text
    assert "Person P" not in text
    assert text.endswith(f"规则说明：\n{RULES}")


async def test_polymarket_market_in_the_url_comes_first_with_its_rules() -> None:
    text = polymarket.format_polymarket(EVENT, "widget-2-march", NOW)
    named, listed = text.split("各市场", 1)
    assert "你链接的市场：Widget 2 released by March 31?\nYes 60% / No 40% · 交易量 $1,500 · 截止" in named
    assert "该市场的判定规则：\nResolves on the March 31 announcement only." in named
    assert "- March 31：60%" in listed


async def test_polymarket_market_link_finds_its_event() -> None:
    market = {**_market("widget-2-march", "March 31", "0.6"), "events": [{"slug": "widget-2-released-by"}]}
    routes = Routes({MARKETS_API: httpx.Response(200, json=[market]), EVENTS_API: httpx.Response(200, json=[EVENT])})
    result = await read(polymarket.event, "https://www.polymarket.com/market/widget-2-march", routes)
    assert result.final_url == "https://polymarket.com/event/widget-2-released-by"
    assert [str(r.url.copy_with(query=None)) for r in routes.seen] == [MARKETS_API, EVENTS_API]
    assert "你链接的市场：Widget 2 released by March 31?" in result.text


async def test_polymarket_single_market_gives_each_outcome() -> None:
    match = {
        "slug": "acme-vs-globex",
        "title": "Acme vs. Globex",
        "description": "Resolves to the team that wins the game.",
        "volume": "900",
        "markets": [
            {
                "slug": "acme-vs-globex",
                "question": "Acme vs. Globex",
                "description": "Resolves to the team that wins the game.",
                "outcomes": '["Acme", "Globex"]',
                "outcomePrices": '["0.655", "0.345"]',
                "oneDayPriceChange": 0.05,
                "volumeNum": 900,
                "active": True,
                "closed": False,
            }
        ],
    }
    text = polymarket.format_polymarket(match, None, NOW)
    assert "市场：Acme vs. Globex\nAcme 65.5% / Globex 34.5% · 24 小时 Acme +5.0 个百分点 · 交易量 $900" in text
    assert "各市场" not in text
    assert text.count("Resolves to the team that wins the game.") == 1


async def test_polymarket_caps_long_market_lists() -> None:
    many = {
        **EVENT,
        "negRisk": True,
        "markets": [_market(f"candidate-{i}", f"Candidate {i}", f"{i / 100:.2f}") for i in range(60)],
    }
    text = polymarket.format_polymarket(many, None, NOW)
    assert "各选项互斥，Yes 概率之和约为 100%。" in text
    assert "各市场（共 60 个，60 个仍在交易；按 Yes 概率从高到低，已结束的排在最后；只列出前 50 个）：" in text
    assert "- Candidate 59：59%" in text
    assert "- Candidate 5：" not in text
    assert "……另有 10 个市场未列出" in text


async def test_polymarket_falls_back_when_the_api_has_nothing() -> None:
    routes = Routes({EVENTS_API: httpx.Response(200, json=[]), MARKETS_API: httpx.Response(200, json=[])})
    assert await ask(polymarket.event, "https://polymarket.com/event/no-such-event", routes) is None
    assert await ask(polymarket.event, "https://polymarket.com/market/no-such-market", routes) is None
    broken = Routes({EVENTS_API: httpx.Response(503, text="upstream down")})
    assert await ask(polymarket.event, "https://polymarket.com/event/widget-2-released-by", broken) is None


async def test_polymarket_survives_odd_fields() -> None:
    odd = {
        "title": "Odd",
        "volume": None,
        "endDate": "not a date",
        "markets": [
            {"groupItemTitle": "A", "outcomes": "not json", "outcomePrices": 5, "volume": "NaN"},
            {"groupItemTitle": "B", "outcomes": ["Yes", "No"], "outcomePrices": ["0.4", None]},
            "garbage",
        ],
    }
    text = polymarket.format_polymarket(odd, None, NOW)
    assert "- A：无报价" in text
    assert "- B：Yes 40%" in text
