"""The npm adapter of ``read_url``: the registry, search and CDN instead of the Cloudflare-guarded package page."""

import httpx
import pytest

from tests.support.routes import Routes
from tests.support.web import ask, read
from yggdrasil.tools.errors import ToolError
from yggdrasil.tools.web.adapters import npm

REGISTRY = "https://registry.npmjs.org"
SEARCH = f"{REGISTRY}/-/v1/search"
VERSION_DOC = {
    "name": "@acme/widget",
    "version": "1.2.0",
    "description": "Widgets for\n  everyone.",
    "license": "MIT",
    "repository": {"type": "git", "url": "git+https://github.com/acme/widget.git"},
    "homepage": "https://widget.example.org",
    "keywords": ["widget", "ui"],
    "dependencies": {"left-pad": "^1.3.0", "tiny-emitter": "~2.1.0"},
    "devDependencies": {"vitest": "^1.6.0"},
    "peerDependencies": {"react": ">=18 || ^17.0.2"},
    "engines": {"node": ">=18"},
    "maintainers": [{"name": "alice", "email": "alice@example.org"}],
    "dist": {"unpackedSize": 151516, "fileCount": 50},
}
SEARCH_HITS = {
    "objects": [
        {"package": {"name": "@acme/widget-extra", "version": "0.1.0"}, "downloads": {"weekly": 1, "monthly": 2}},
        {
            "package": {
                "name": "@acme/widget",
                "version": "2.0.0",
                "date": "2026-09-19T06:54:03.550Z",
                "maintainers": [{"username": "alice"}, {"username": "bob"}],
                "links": {"repository": "https://github.com/acme/widget"},
            },
            "downloads": {"monthly": 176000, "weekly": 46000},
            "dependents": "42",
        },
    ]
}
README = "# Widget\n\nDraws widgets."


def _routes(**overrides: httpx.Response) -> Routes:
    answers = {
        f"{REGISTRY}/@acme%2Fwidget/1.2.0": httpx.Response(200, json=VERSION_DOC),
        SEARCH: httpx.Response(200, json=SEARCH_HITS),
        "https://cdn.jsdelivr.net/npm/@acme/widget@1.2.0/README.md": httpx.Response(200, text=README),
    }
    answers.update(overrides)
    return Routes(answers)


async def test_npm_scoped_version_gives_facts_dependencies_and_readme() -> None:
    routes = _routes()
    result = await read(npm.package, "https://www.npmjs.com/package/@acme/widget/v/1.2.0?activeTab=code", routes)
    assert (result.final_url, result.title, result.via) == (
        "https://www.npmjs.com/package/@acme/widget/v/1.2.0",
        "@acme/widget · npm",
        "npm",
    )
    assert result.text.startswith(
        "@acme/widget@1.2.0\n"
        "Widgets for everyone.\n"
        "许可证 MIT · 周下载 4.6万 · 月下载 17.6万 · 最新版 2.0.0 发布于 2026-09-19 14:54（北京时间） · "
        "被 42 个包依赖\n"
        "维护者：alice、bob\n"
        "仓库：https://github.com/acme/widget\n"
        "主页：https://widget.example.org\n"
    )
    assert "依赖（2 个）：\n- left-pad ^1.3.0\n- tiny-emitter ~2.1.0" in result.text
    assert "对等依赖（1 个）：\n- react >=18 || ^17.0.2" in result.text
    assert "vitest" not in result.text  # dev dependencies are the authors' business
    assert "运行环境：node >=18" in result.text
    assert "解包大小 148.0 KB · 50 个文件" in result.text
    assert result.text.endswith("README：\n\n# Widget\n\nDraws widgets.")
    assert "注意" not in result.text
    search = next(r for r in routes.seen if r.url.path == "/-/v1/search")
    assert search.url.params["text"] == "@acme/widget"
    assert len(routes.seen) == 3  # never the full packument


async def test_npm_latest_is_asked_for_when_the_url_has_no_version() -> None:
    doc = {**VERSION_DOC, "name": "widget", "version": "2.0.0"}
    routes = Routes({f"{REGISTRY}/widget/latest": httpx.Response(200, json=doc)})
    result = await read(npm.package, "https://www.npmjs.com/package/widget", routes)
    assert result.final_url == "https://www.npmjs.com/package/widget"
    assert result.text.startswith("widget@2.0.0\n")
    assert result.text.endswith("（没有 README）")  # the search and every README name failed: the facts stay
    assert "https://cdn.jsdelivr.net/npm/widget@latest/README.md" in {str(r.url) for r in routes.seen}


async def test_npm_other_pages_are_left_to_the_generic_reader() -> None:
    routes = Routes()
    for other in (
        "https://www.npmjs.com/",
        "https://www.npmjs.com/search?q=widget",
        "https://www.npmjs.com/~alice",
        "https://www.npmjs.com/package/@acme",
        "https://www.npmjs.com/package/widget/access",
        "https://www.npmjs.com/package/widget/v",
        "https://www.npmjs.com/org/acme",
        "https://www.npmjs.com/package/%2e",
        "https://www.npmjs.com/package/@acme/%2e%2e",
        "https://www.npmjs.com/package/@%2e/widget",
        "https://www.npmjs.com/package/widget/v/%2e%2e",
        "https://www.npmjs.com/package/" + "w" * 215,
    ):
        assert await ask(npm.package, other, routes) is None, other
    assert routes.seen == []


async def test_npm_deprecated_version_is_flagged_and_downloads_come_from_the_downloads_api() -> None:
    doc = {**VERSION_DOC, "deprecated": "Use @acme/gadget instead.", "readme": "# Old widget"}
    routes = _routes(
        **{
            f"{REGISTRY}/@acme%2Fwidget/1.2.0": httpx.Response(200, json=doc),
            SEARCH: httpx.Response(200, json={"objects": []}),  # the search hides deprecated packages
            "https://api.npmjs.org/downloads/point/last-week/@acme/widget": httpx.Response(
                200, json={"downloads": 1234, "package": "@acme/widget"}
            ),
            "https://cdn.jsdelivr.net/npm/@acme/widget@1.2.0/README.md": httpx.Response(404),
        }
    )
    result = await read(npm.package, "https://www.npmjs.com/package/@acme/widget/v/1.2.0", routes)
    lines = result.text.splitlines()
    assert lines[2] == "注意：此版本已被作者弃用（deprecated）：Use @acme/gadget instead."
    assert lines[3] == "许可证 MIT · 周下载 1234"
    assert result.text.endswith("README：\n\n# Old widget")  # the version document's, as the CDN has none


async def test_npm_readme_spelled_differently_is_found() -> None:
    routes = _routes(
        **{
            "https://cdn.jsdelivr.net/npm/@acme/widget@1.2.0/README.md": httpx.Response(404),
            "https://cdn.jsdelivr.net/npm/@acme/widget@1.2.0/Readme.md": httpx.Response(200, text="# Express-style"),
        }
    )
    result = await read(npm.package, "https://www.npmjs.com/package/@acme/widget/v/1.2.0", routes)
    assert result.text.endswith("README：\n\n# Express-style")


async def test_npm_missing_package_or_version_is_an_error_and_an_outage_falls_back() -> None:
    routes = Routes(
        {
            f"{REGISTRY}/no-such-widget/latest": httpx.Response(404, json="Not Found"),
            f"{REGISTRY}/widget/9.9.9": httpx.Response(404, json="version not found: 9.9.9"),
            f"{REGISTRY}/widget/latest": httpx.Response(503, text="upstream down"),
        }
    )
    with pytest.raises(ToolError, match="npm 上没有 no-such-widget 这个包"):
        await ask(npm.package, "https://www.npmjs.com/package/no-such-widget", routes)
    with pytest.raises(ToolError, match=r"widget 没有 9\.9\.9 这个版本"):
        await ask(npm.package, "https://www.npmjs.com/package/widget/v/9.9.9", routes)
    assert await ask(npm.package, "https://www.npmjs.com/package/widget", routes) is None


def test_npm_dependency_list_is_capped() -> None:
    deps = {f"dep-{i:02d}": f"^{i}.0.0" for i in range(45)}
    text = npm.format_npm({"name": "big", "version": "1.0.0", "dependencies": deps}, {}, "")
    assert "依赖（45 个，只列出前 40 个）：" in text
    assert "- dep-39 ^39.0.0" in text
    assert "dep-40" not in text
