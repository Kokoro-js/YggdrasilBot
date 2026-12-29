"""Polymarket: an event's markets and their odds from the Gamma API."""

import math
import re
from datetime import UTC, datetime

import httpx

from yggdrasil.tools.shapes import as_list, cn_datetime, cn_time
from yggdrasil.tools.web.adapters.common import API_HEADERS, optional_json, parse_json
from yggdrasil.tools.web.model import AdapterResult, Extracted

_GAMMA = "https://gamma-api.polymarket.com"
# An optional locale prefix (``/zh``, ``/pt-BR``), then an event (optionally naming one of its markets) or a market.
_PATH_RE = re.compile(r"^/(?:[a-z]{2}(?:-[a-z]{2})?/)?(?:event/([^/]+)(?:/([^/]+))?|market/([^/]+))/?$", re.IGNORECASE)
_MAX_MARKETS = 50


async def event(client: httpx.AsyncClient, url: httpx.URL) -> AdapterResult:
    """An event and its markets: the page only renders in a browser, with the odds scattered through it."""
    match = _PATH_RE.match(url.path)
    if match is None:
        return None
    event_slug, market_slug, market_only = match.groups()
    if market_only is not None:
        markets = await optional_json(
            client.get(f"{_GAMMA}/markets", params={"slug": market_only}, headers=API_HEADERS), "polymarket markets api"
        )
        market = markets[0] if isinstance(markets, list) and markets and isinstance(markets[0], dict) else None
        events = market.get("events") if market is not None else None
        parent = events[0] if isinstance(events, list) and events and isinstance(events[0], dict) else None
        if parent is None or not isinstance(parent.get("slug"), str) or not parent["slug"]:
            return None
        event_slug, market_slug = parent["slug"], market_only
    found = await optional_json(
        client.get(f"{_GAMMA}/events", params={"slug": event_slug}, headers=API_HEADERS), "polymarket events api"
    )
    if not isinstance(found, list) or not found or not isinstance(found[0], dict):
        return None
    data = found[0]
    slug = data.get("slug") if isinstance(data.get("slug"), str) and data.get("slug") else event_slug
    title = str(data.get("title") or slug)
    text = format_polymarket(data, market_slug, datetime.now(UTC))
    return Extracted(f"https://polymarket.com/event/{slug}", f"{title} | Polymarket", text, "polymarket")


def format_polymarket(data: dict, market_slug: str | None, now: datetime) -> str:
    """The event's facts, the market the URL names (if any) with its own rules, every market's odds, then the
    event's rules. ``now`` is the time of reading, stated next to the prices."""
    # Inactive markets that never closed are unlaunched placeholders ("Person P"), which the page hides too.
    markets = [
        m
        for m in _json_list(data.get("markets"))
        if isinstance(m, dict) and (m.get("active") is not False or m.get("closed") is True)
    ]
    lines = [str(data.get("title") or data.get("slug") or "Polymarket 事件")]
    facts = []
    if (volume := _num(data.get("volume"))) is not None:
        facts.append(f"总交易量 {_usd(volume)}")
    if (liquidity := _num(data.get("liquidity"))) is not None:
        facts.append(f"流动性 {_usd(liquidity)}")
    if end := data.get("endDate"):
        facts.append(f"截止 {cn_datetime(end)}")
    facts.append("已结束" if data.get("closed") is True else "交易中")
    lines.append(" · ".join(facts))
    note = f"价格即市场交易隐含的概率，读取于 {cn_time(now)}。"
    if data.get("negRisk") is True and len(markets) > 1:
        note += "各选项互斥，Yes 概率之和约为 100%。"
    lines.append(note)
    description = str(data.get("description") or "").strip()

    named = next((m for m in markets if market_slug and m.get("slug") == market_slug), None)
    if named is None and len(markets) == 1:
        named = markets[0]
    if named is not None:
        heading = "你链接的市场" if len(markets) > 1 else "市场"
        lines += ["", f"{heading}：{named.get('question') or _label(named)}", _market_detail(named)]
        rules = str(named.get("description") or "").strip()
        if rules and rules != description:
            lines += ["", "该市场的判定规则：", rules]
    if len(markets) > 1:
        lines += ["", *_market_list(markets)]
    if description:
        lines += ["", "规则说明：", description]
    return "\n".join(lines)


def _market_list(markets: list[dict]) -> list[str]:
    """One line per market: Yes/No markets ranked by probability, others in the API's order; closed ones last."""
    yes_no = all(_is_yes_no(m) for m in markets)
    ranked = sorted(markets, key=lambda m: -(next(iter(_prices(m)), None) or 0.0)) if yes_no else markets
    ranked = sorted(ranked, key=lambda m: m.get("closed") is True)
    open_count = sum(m.get("closed") is not True for m in markets)
    order = "按 Yes 概率从高到低，" if yes_no else ""
    head = f"各市场（共 {len(markets)} 个，{open_count} 个仍在交易；{order}已结束的排在最后"
    if len(markets) > _MAX_MARKETS:
        head += f"；只列出前 {_MAX_MARKETS} 个"
    lines = [head + "）："]
    for market in ranked[:_MAX_MARKETS]:
        lines.append(f"- {_label(market)}：{_market_detail(market, compact=yes_no, listed=True)}")
    if len(markets) > _MAX_MARKETS:
        lines.append(f"……另有 {len(markets) - _MAX_MARKETS} 个市场未列出")
    return lines


def _market_detail(market: dict, compact: bool = False, listed: bool = False) -> str:
    """Odds (just the Yes probability when ``compact``), one-day change, volume and status of one market; its end
    time too unless ``listed`` (the event's end time applies)."""
    outcomes = [str(o) for o in _json_list(market.get("outcomes"))]
    prices = _prices(market)
    closed = market.get("closed") is True
    parts = []
    winner = next((o for o, p in zip(outcomes, prices, strict=False) if p is not None and p >= 0.99), None)
    if closed and winner is not None:
        parts.append(f"已结束，结果 {winner}")
    else:
        if compact:
            odds = _pct(prices[0]) if prices and prices[0] is not None else "无报价"
        else:
            pairs = [f"{o} {_pct(p)}" for o, p in zip(outcomes, prices, strict=False) if p is not None]
            odds = " / ".join(pairs) or "无报价"
        parts.append(f"已结束 · {odds}" if closed else odds)
        change = _num(market.get("oneDayPriceChange"))
        if not closed and change and abs(change) >= 0.0005:
            # The change is that of the first outcome's price.
            subject = "" if compact or not outcomes else f"{outcomes[0]} "
            parts.append(f"24 小时 {subject}{change * 100:+.1f} 个百分点")
    if (volume := _num(market.get("volumeNum"))) is None:
        volume = _num(market.get("volume"))
    if volume is not None:
        parts.append(f"交易量 {_usd(volume)}")
    if not listed and not closed and (end := market.get("endDate")):
        parts.append(f"截止 {cn_datetime(end)}")
    return " · ".join(parts)


def _label(market: dict) -> str:
    return str(market.get("groupItemTitle") or market.get("question") or market.get("slug") or "?").strip()


def _is_yes_no(market: dict) -> bool:
    return [str(o).lower() for o in _json_list(market.get("outcomes"))] == ["yes", "no"]


def _prices(market: dict) -> list[float | None]:
    return [_num(p) for p in _json_list(market.get("outcomePrices"))]


def _json_list(value: object) -> list:
    """A list the API sends either as is or encoded as a JSON string (``outcomes``, ``outcomePrices``)."""
    return as_list(parse_json(value) if isinstance(value, str) else value)


def _num(value: object) -> float | None:
    """A number the API sends as a number or a string."""
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return None
    try:
        number = float(value)
    except (ValueError, OverflowError):  # not a number, or an integer too large for a float
        return None
    return number if math.isfinite(number) else None


def _pct(price: float) -> str:
    value = price * 100
    if value <= 0:
        return "0%"
    if value >= 100:
        return "100%"
    if value < 0.1:
        return "<0.1%"
    if value > 99.9:
        return ">99.9%"
    return f"{value:.1f}".removesuffix(".0") + "%"


def _usd(value: float) -> str:
    return f"${value:,.0f}"
