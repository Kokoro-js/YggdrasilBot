import json
from dataclasses import replace

import httpx
import pytest

from tests.support.routes import Routes
from yggdrasil.core.runtime import SearchProviderInfo, Snapshot
from yggdrasil.tools.quota import monthly_usage
from yggdrasil.tools.remote_fetch import deepseek_fetch

PROVIDER = SearchProviderInfo(1, "p1", "deepseek", "https://api1.example.com", "k", True, 1, 2, {})


def test_the_provider_of_a_kind_is_enabled_and_has_a_key() -> None:
    off, keyless = replace(PROVIDER, id=2, enabled=False), replace(PROVIDER, id=3, api_key=None)
    assert Snapshot(search_providers=(off, keyless)).search_provider("deepseek") is None
    assert Snapshot(search_providers=(off, keyless, PROVIDER)).search_provider("deepseek") is PROVIDER


async def test_fetch_unescapes_markdown_and_keeps_the_requested_url(monkeypatch: pytest.MonkeyPatch) -> None:
    content = "\\# 标题\n\n时间 2026\\-10\\-08 18\\:26，价格 5\\.0\\! 路径 C\\:\\\\tmp，代码 a\\_b"
    routes = Routes({"api1.example.com": httpx.Response(200, json={"title": "标题", "content": content})})
    routes.install(monkeypatch)
    page = await deepseek_fetch(PROVIDER, "https://example.com/a")

    [request] = routes.seen
    assert (request.url.path, request.headers["authorization"]) == ("/v1/tools/fetch", "Bearer k")
    assert json.loads(request.content) == {"url": "https://example.com/a"}
    assert page is not None
    assert (page.final_url, page.title, page.via) == ("https://example.com/a", "标题", "remote:deepseek")
    assert page.text == "# 标题\n\n时间 2026-10-08 18:26，价格 5.0! 路径 C:\\tmp，代码 a_b"


async def test_fetch_without_usable_content_or_quota_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = iter(
        [
            httpx.Response(404, json={"error": {"message": "failed to fetch URL"}}),
            httpx.Response(200, json={"content": " "}),
        ]
    )
    routes = Routes({"api1.example.com": lambda _r: next(answers)})
    routes.install(monkeypatch)
    for _ in range(3):
        assert await deepseek_fetch(PROVIDER, "https://example.com/a") is None
    assert (len(routes.seen), await monthly_usage(PROVIDER.id)) == (2, 2)
