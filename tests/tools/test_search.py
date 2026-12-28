import json
from typing import Any

import httpx
import pytest

from tests.support.agent import run_ctx
from tests.support.routes import Routes
from yggdrasil.agent.tools import web as web_tool
from yggdrasil.runtime import SearchProviderInfo
from yggdrasil.tools import search
from yggdrasil.tools.errors import ToolError
from yggdrasil.tools.search import SearchHit, web_search, web_search_engines, web_search_with_provider

SEARXNG_PAYLOAD = {
    "query": "原神",
    "results": [
        {
            "url": "https://ys.mihoyo.com/",
            "title": " 原神 官网 ",
            "content": "开放世界\n冒险游戏",
            "engine": "bing",
            "engines": ["bing", "baidu"],
        },
        # Same page modulo scheme / www / trailing slash: deduplicated.
        {"url": "http://www.ys.mihoyo.com", "title": "dup", "content": "", "engines": ["sogou"]},
        {"url": "javascript:alert(1)", "title": "bad", "content": ""},
        {
            "url": "https://zh.wikipedia.org/wiki/原神",
            "title": "原神 - 维基百科",
            "content": "x" * 500,
            "engines": ["360search"],
        },
        {"url": "https://example.com/a?id=1", "title": "A1", "content": "", "engine": "quark"},
        {"url": "https://example.com/a?id=2", "title": "A2", "content": "", "engine": "quark"},
    ],
}

EXA_PAYLOAD = {
    "results": [
        {
            "title": "Python 3.15 有什么新变化",
            "url": "https://docs.python.org/zh-cn/3.15/whatsnew/3.15.html",
            "publishedDate": "2026-10-09T00:00:00.000Z",
            "highlights": ["本文介绍了 Python 3.15\n的新增特性。", "lazy import ..."],
        },
        {"title": "", "url": "https://github.com/python/cpython", "highlights": ["y" * 1000]},
        {"title": "no url"},
    ],
    "costDollars": {"total": 0.007},
}


def _provider(
    kind: str, pid: int = 1, *, enabled: bool = True, limit: int | None = None, **params: Any
) -> SearchProviderInfo:
    base = "http://searxng:8080" if kind == "searxng" else search.DEFAULT_BASE_URLS[kind]
    key = None if kind == "searxng" else "k"
    return SearchProviderInfo(pid, f"{kind}{pid}", kind, base, key, enabled, pid, limit, params)


def _hosts(routes: Routes) -> list[str]:
    return [r.url.host for r in routes.seen]


async def _always(_: SearchProviderInfo) -> bool:
    return True


async def test_searxng_parses_and_dedupes() -> None:
    routes = Routes({"searxng": httpx.Response(200, json=SEARXNG_PAYLOAD)})
    async with routes.client() as client:
        hits = await web_search("原神", [_provider("searxng")], time_range="week", client=client, reserve=_always)

    params = routes.seen[0].url.params
    assert routes.seen[0].url.path == "/search"
    assert (params["format"], params["language"], params["time_range"]) == ("json", "zh-CN", "week")
    assert [h.url for h in hits] == [
        "https://ys.mihoyo.com/",
        "https://zh.wikipedia.org/wiki/原神",
        "https://example.com/a?id=1",
        "https://example.com/a?id=2",
    ]
    assert hits[0] == SearchHit(
        title="原神 官网", url="https://ys.mihoyo.com/", snippet="开放世界 冒险游戏", engine="bing"
    )
    assert hits[1].engine == "360search"
    assert len(hits[1].snippet) == 300
    assert hits[1].snippet.endswith("…")


async def test_exa_request_and_parse() -> None:
    routes = Routes({"api.exa.ai": httpx.Response(200, json=EXA_PAYLOAD)})
    async with routes.client() as client:
        hits = await web_search(
            "Python 3.15", [_provider("exa")], n=4, time_range="day", client=client, reserve=_always
        )

    request = routes.seen[0]
    body = json.loads(request.content)
    assert (request.method, request.url.path, request.headers["x-api-key"]) == ("POST", "/search", "k")
    assert (body["type"], body["numResults"], body["contents"]) == ("auto", 4, {"highlights": True})
    assert body["startPublishedDate"].endswith("Z")
    assert [h.url for h in hits] == [
        "https://docs.python.org/zh-cn/3.15/whatsnew/3.15.html",
        "https://github.com/python/cpython",
    ]
    assert hits[0].snippet == "[2026-10-09] 本文介绍了 Python 3.15 的新增特性。 … lazy import ..."
    assert hits[1].title == "https://github.com/python/cpython"  # falls back to the URL
    assert len(hits[1].snippet) == 600


async def test_deepseek_request_and_parse() -> None:
    payload = {
        "results": [
            {
                "title": "DeepSeek V4 发布",
                "url": "https://example.com/v4",
                "snippet": "short",
                "summary": "DeepSeek 发布了 V4\n模型。",
                "date": "2026-06-01T00:00:00+00:00",
            },
            {"title": "dup", "url": "http://www.example.com/v4/", "summary": "same page"},
            {"title": "", "url": "https://example.org/x", "snippet": "only a snippet", "date": None},
        ]
    }
    routes = Routes({"api.deepseek.com": httpx.Response(200, json=payload)})
    providers = [_provider("deepseek")]
    async with routes.client() as client:
        hits = await web_search("q" * 200, providers, n=5, time_range="week", client=client, reserve=_always)

    request = routes.seen[0]
    body = json.loads(request.content)
    assert (request.url.path, request.headers["authorization"], body["count"]) == ("/v1/tools/search", "Bearer k", 5)
    # The date filter is query syntax, and the whole query stays within the API's 128 characters.
    query, _, date = body["query"].partition(" after:")
    assert (query, len(body["query"])) == ("q" * (128 - len(" after:") - len(date)), 128)
    assert date.startswith("20")
    assert [(h.title, h.snippet) for h in hits] == [
        ("DeepSeek V4 发布", "[2026-06-01] DeepSeek 发布了 V4 模型。"),
        ("https://example.org/x", "only a snippet"),
    ]


async def test_pool_falls_through_failure_and_empty_in_priority_order() -> None:
    routes = Routes(
        {
            "api.exa.ai": httpx.Response(429, text="rate limited"),
            "empty": httpx.Response(200, json={"results": []}),
            "searxng": httpx.Response(200, json=SEARXNG_PAYLOAD),
        }
    )
    empty = SearchProviderInfo(2, "empty", "searxng", "http://empty", None, True, 2, None, {})
    async with routes.client() as client:
        hits = await web_search(
            "q", [_provider("exa", 1), empty, _provider("searxng", 3)], n=1, client=client, reserve=_always
        )
    assert _hosts(routes) == ["api.exa.ai", "empty", "searxng"]
    assert hits[0].url == "https://ys.mihoyo.com/"


async def test_pool_skips_disabled_exhausted_and_x_search_providers() -> None:
    routes = Routes({"searxng": httpx.Response(200, json=SEARXNG_PAYLOAD)})

    async def reserve(p: SearchProviderInfo) -> bool:
        return p.monthly_limit is None

    unusable = [_provider("exa", 1, limit=1300), _provider("exa", 2, enabled=False)]
    providers = [*unusable, _provider("x", 3), _provider("grok", 4), _provider("searxng", 5)]
    async with routes.client() as client:
        await web_search("q", providers, client=client, reserve=reserve)
    assert _hosts(routes) == ["searxng"]


async def test_no_results_anywhere_is_empty_but_all_failing_is_an_error() -> None:
    async with Routes({"searxng": httpx.Response(200, json={"results": None})}).client() as client:
        assert await web_search("q", [_provider("searxng")], client=client, reserve=_always) == []

    failing = Routes({"searxng": httpx.Response(200, text="<html>"), "api.exa.ai": httpx.Response(200, text="<html>")})
    async with failing.client() as client:
        with pytest.raises(ToolError):
            await web_search("q", [_provider("searxng"), _provider("exa", 2)], client=client, reserve=_always)


@pytest.mark.parametrize(("query", "providers"), [("  ", [_provider("searxng")]), ("q", [])])
async def test_invalid_arguments_are_rejected_before_request(query: str, providers: list[SearchProviderInfo]) -> None:
    routes = Routes()
    async with routes.client() as client:
        with pytest.raises(ToolError):
            await web_search(query, providers, client=client, reserve=_always)
    assert routes.seen == []


async def test_gemini_search_grounding_request_parse_and_redirect_resolution() -> None:
    summary = "Python 3.15 已发布。主要特性包括延迟导入。"
    seg2_start = len("Python 3.15 已发布。".encode())
    seg2_end = len(summary.encode())
    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "internal thought", "thought": True},
                        {"text": summary},
                    ]
                },
                "groundingMetadata": {
                    "groundingChunks": [
                        {
                            "web": {
                                "uri": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/abc",
                                "title": "docs.python.org",
                            }
                        },
                        {
                            "web": {
                                "uri": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/dup",
                                "title": "duplicate",
                            }
                        },
                        {
                            "web": {
                                "uri": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/fail",
                                "title": "peps.python.org",
                            }
                        },
                    ],
                    "groundingSupports": [
                        {"segment": {"text": "Python 3.15 已发布。"}, "groundingChunkIndices": [0]},
                        {"segment": {"startIndex": seg2_start, "endIndex": seg2_end}, "groundingChunkIndices": [0, 2]},
                    ],
                },
            }
        ]
    }
    routes = Routes(
        {
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent": httpx.Response(
                200, json=payload
            ),
            "https://vertexaisearch.cloud.google.com/grounding-api-redirect/abc": httpx.Response(
                302, headers={"location": "https://docs.python.org/3.15/whatsnew/"}
            ),
            "https://vertexaisearch.cloud.google.com/grounding-api-redirect/dup": httpx.Response(
                302, headers={"location": "https://www.docs.python.org/3.15/whatsnew"}
            ),
            "https://vertexaisearch.cloud.google.com/grounding-api-redirect/fail": httpx.Response(500),
        }
    )
    provider = SearchProviderInfo(
        1,
        "gem",
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "gk",
        True,
        1,
        None,
        {"model": "gemini-2.5-flash", "thinking_budget": 0},
    )
    async with routes.client() as client:
        hits = await web_search("Python 3.15", [provider], n=5, time_range="week", client=client, reserve=_always)

    req = routes.seen[0]
    body = json.loads(req.content)
    assert req.url.path == "/v1beta/models/gemini-2.5-flash:generateContent"
    assert req.headers["x-goog-api-key"] == "gk"
    assert body["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
    time_filter = body["tools"][0]["googleSearch"]["timeRangeFilter"]
    assert time_filter["startTime"].endswith("Z")
    assert time_filter["endTime"].endswith("Z")

    assert len(hits) == 2  # dup collapsed after redirect resolution
    assert hits[0] == SearchHit(
        title="docs.python.org",
        url="https://docs.python.org/3.15/whatsnew/",
        snippet="Python 3.15 已发布。 … 主要特性包括延迟导入。",
        engine="google",
    )
    assert hits[1] == SearchHit(
        title="peps.python.org",
        url="https://vertexaisearch.cloud.google.com/grounding-api-redirect/fail",
        snippet="主要特性包括延迟导入。",
        engine="google",
    )


async def test_gemini_search_grounding_falls_back_to_summary_without_supports() -> None:
    payload = {
        "candidates": [
            {
                "content": {"parts": [{"text": "一句话总结。"}]},
                "groundingMetadata": {
                    "groundingChunks": [{"web": {"uri": "https://example.com/a", "title": "Example"}}],
                },
            }
        ]
    }
    routes = Routes({"generativelanguage.googleapis.com": httpx.Response(200, json=payload)})
    async with routes.client() as client:
        hits = await web_search("test", [_provider("gemini")], n=3, client=client, reserve=_always)
    assert hits == [SearchHit(title="Example", url="https://example.com/a", snippet="一句话总结。", engine="google")]


async def test_web_search_prefers_requested_engine_and_falls_back() -> None:
    deepseek_payload = {"results": [{"title": "国内公告", "url": "https://example.cn/1", "summary": "中文摘要"}]}
    exa = _provider("exa", 1)
    ds = _provider("deepseek", 2)

    routes = Routes(
        {
            "api.exa.ai": httpx.Response(200, json=EXA_PAYLOAD),
            "api.deepseek.com": httpx.Response(200, json=deepseek_payload),
        }
    )
    async with routes.client() as client:
        hits, used = await web_search_with_provider(
            "国内公告", [exa, ds], engine="deepseek", client=client, reserve=_always
        )
    assert used == ds
    assert _hosts(routes) == ["api.deepseek.com"]
    assert hits[0].engine == "deepseek"

    # When the requested engine fails, seamlessly fall back to the remaining enabled provider.
    fallback_routes = Routes(
        {
            "api.deepseek.com": httpx.Response(503, text="busy"),
            "api.exa.ai": httpx.Response(200, json=EXA_PAYLOAD),
        }
    )
    async with fallback_routes.client() as client:
        hits, used = await web_search_with_provider(
            "国内公告", [exa, ds], engine="deepseek", client=client, reserve=_always
        )
    assert used == exa
    assert _hosts(fallback_routes) == ["api.deepseek.com", "api.exa.ai"]
    assert hits[0].engine == "exa"


def test_web_search_engines_labels_and_custom_hints() -> None:
    exa1 = SearchProviderInfo(1, "Exa-Fast", "exa", "https://api.exa.ai", "k", True, 10, None, {"hint": "快速语义"})
    exa2 = SearchProviderInfo(2, "Exa-Deep", "exa", "https://api.exa.ai", "k", True, 20, None, {})
    ds = SearchProviderInfo(3, "DeepSeek", "deepseek", "https://api.deepseek.com", "k", True, 30, None, {})
    grok = SearchProviderInfo(4, "xAI", "grok", "https://api.x.ai", "k", True, 40, None, {})

    single_each = web_search_engines([exa1, ds, grok])
    assert [(lbl, p.id) for lbl, p, _ in single_each] == [("exa", 1), ("deepseek", 3)]
    assert single_each[0][2] == "快速语义"
    assert "国内生态" in single_each[1][2]

    dup_kind = web_search_engines([exa1, exa2, ds])
    assert [lbl for lbl, _, _ in dup_kind] == ["Exa-Fast", "Exa-Deep", "deepseek"]


async def test_prepare_web_search_hides_or_exposes_engine_dynamically(snapshot) -> None:
    from pydantic_ai import Tool

    base_def = Tool(web_tool.web_search, takes_ctx=True).tool_def
    ctx = run_ctx(group_id=1, user_id=2)

    # Single enabled web provider -> engine parameter hidden.
    snapshot(
        search_providers=[
            _provider("exa", 1),
            SearchProviderInfo(2, "xAI", "grok", "https://api.x.ai", "k", True, 2, None, {}),
        ]
    )
    single_def = await web_tool.prepare_web_search(ctx, base_def)
    assert "engine" not in single_def.parameters_json_schema["properties"]

    # Multiple enabled web providers -> dynamic enum + per-engine guidance.
    snapshot(search_providers=[_provider("exa", 1), _provider("deepseek", 2, hint="优先查国内站")])
    multi_def = await web_tool.prepare_web_search(ctx, base_def)
    engine_schema = multi_def.parameters_json_schema["properties"]["engine"]
    assert engine_schema["anyOf"][0]["enum"] == ["exa", "deepseek"]
    assert "- exa（默认）：" in (multi_def.description or "")
    assert "- deepseek：优先查国内站" in (multi_def.description or "")


async def test_chat_web_search_tags_actual_engine_and_fallback(snapshot, monkeypatch: pytest.MonkeyPatch) -> None:
    exa = _provider("exa", 1)
    ds = _provider("deepseek", 2)
    snapshot(search_providers=[exa, ds])
    ctx = run_ctx(group_id=1, user_id=2)
    hit = SearchHit("标题", "https://example.com/a", "摘要", "exa")

    async def fake_search(query: str, providers: Any, *, n: int = 6, engine: str | None = None, **_kw: Any) -> Any:
        return [hit], exa

    monkeypatch.setattr("yggdrasil.tools.search.web_search_with_provider", fake_search)

    direct = str(await web_tool.web_search(ctx, "q", engine="exa"))
    assert direct.startswith("[搜索源: exa]\n\n1. 标题")

    fell_back = str(await web_tool.web_search(ctx, "q", engine="deepseek"))
    assert fell_back.startswith("[搜索源: exa（已从 deepseek 回退）]\n\n1. 标题")


async def test_the_model_can_ask_for_recent_pages_only(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[Any] = []

    async def found(_query: str, _providers: Any, *, time_range: Any, **_: Any) -> tuple[list[SearchHit], None]:
        asked.append(time_range)
        return [], None

    monkeypatch.setattr(search, "web_search_with_provider", found)
    assert "去掉 time_range" in str(await web_tool.web_search(run_ctx(), "新闻", "week"))
    assert await web_tool.web_search(run_ctx(), "新闻") == "没有搜索结果"
    assert asked == ["week", None]
