"""The crates.io adapter of ``read_url``: the API instead of the JavaScript app."""

import httpx
import pytest

from tests.support.routes import Routes
from tests.support.web import ask, read
from yggdrasil.tools.errors import ToolError
from yggdrasil.tools.web.adapters import crates
from yggdrasil.tools.web.model import API_USER_AGENT

API = "https://crates.io/api/v1/crates"
CRATE = {
    "id": "frob",
    "name": "frob",
    "updated_at": "2026-07-18T23:05:13.266456Z",
    "keywords": ["frobnicate", "no_std"],
    "categories": ["no-std", "encoding"],
    "downloads": 1801818853,
    "recent_downloads": 472588,
    "default_version": "1.2.0",
    "num_versions": 31,
    "description": "Frobnicates\n    widgets.",
    "homepage": "https://frob.example.org",
    "documentation": "https://docs.rs/frob",
    "repository": "https://github.com/example/frob",
}
VERSION = {
    "crate": "frob",
    "num": "1.2.0",
    "created_at": "2026-07-18T23:05:13.266456Z",
    "features": {"default": ["std"], "std": [], "derive": ["dep:frob_derive"]},
    "yanked": False,
    "yank_message": None,
    "license": "MIT OR Apache-2.0",
    "crate_size": 83669,
    "published_by": {"login": "ferris"},
    "rust_version": "1.56",
    "edition": "2021",
}
CATEGORIES = [
    {"id": "no-std", "category": "No standard library", "slug": "no-std"},
    {"id": "encoding", "category": "Encoding", "slug": "encoding"},
]
DEPENDENCIES = {
    "dependencies": [
        {"crate_id": "frob_core", "req": "=1.2.0", "optional": False, "target": None, "kind": "normal"},
        {"crate_id": "frob_derive", "req": "^1", "optional": True, "target": None, "kind": "normal"},
        {"crate_id": "libc", "req": "^0.2", "optional": False, "target": "cfg(unix)", "kind": "normal"},
        {"crate_id": "proptest", "req": "^1", "optional": False, "target": None, "kind": "dev"},
        {"crate_id": "trybuild", "req": "^1", "optional": False, "target": None, "kind": "dev"},
        {"crate_id": "cc", "req": "^1", "optional": False, "target": None, "kind": "build"},
    ]
}
README_HTML = (
    '<h1><a href="#frob" id="user-content-frob"></a>Frob</h1>'
    "<p><strong>Frob</strong> frobnicates widgets.</p><pre><code>frob::it();</code></pre>"
)
STATIC_README = "https://static.crates.io/readmes/frob/frob-1.2.0.html"


def _routes(**overrides: httpx.Response) -> Routes:
    answers = {
        f"{API}/frob": httpx.Response(
            200, json={"crate": {**CRATE, "versions": None}, "versions": [VERSION], "categories": CATEGORIES}
        ),
        f"{API}/frob/1.2.0/dependencies": httpx.Response(200, json=DEPENDENCIES),
        f"{API}/frob/1.2.0/readme": httpx.Response(302, headers={"Location": STATIC_README}),
        STATIC_README: httpx.Response(200, html=README_HTML),
    }
    answers.update(overrides)
    return Routes(answers)


async def test_crate_page_gives_default_version_facts_dependencies_and_readme() -> None:
    routes = _routes()
    result = await read(crates.crate, "https://crates.io/crates/frob", routes)
    assert (result.final_url, result.title, result.via) == (
        "https://crates.io/crates/frob",
        "frob 1.2.0 · crates.io",
        "crates",
    )
    assert result.text.startswith(
        "frob 1.2.0\n"
        "Frobnicates widgets.\n"
        "许可证 MIT OR Apache-2.0 · 总下载 18.0亿 · 近 90 天下载 47.3万 · 发布于 2026-07-19 07:05（北京时间） · "
        "最低 Rust 1.56 · Edition 2021 · 包大小 81.7 KB\n"
        "共 31 个版本 · 最近更新 2026-07-19 07:05（北京时间） · 此版本发布者 ferris\n"
        "仓库：https://github.com/example/frob\n"
        "文档：https://docs.rs/frob\n"
        "主页：https://frob.example.org\n"
        "关键词：frobnicate、no_std\n"
        "分类：No standard library、Encoding\n"
        "特性（3 个）：default、std、derive\n"
        "依赖（3 个）：\n"
        "- frob_core =1.2.0\n"
        "- frob_derive ^1（可选）\n"
        "- libc ^0.2（仅 cfg(unix)）\n"
        "开发依赖 2 个 · 构建依赖 1 个\n"
    )
    assert result.text.endswith("README：\n\n# Frob\n\n**Frob** frobnicates widgets.\n\n```\nfrob::it();\n```")
    first = routes.seen[0]
    assert first.url.params["include"].split(",") == ["default_version", "keywords", "categories", "downloads"]
    assert all(r.headers["User-Agent"] == API_USER_AGENT for r in routes.seen)


async def test_crate_version_page_reads_that_version_and_flags_a_yank() -> None:
    yanked = {**VERSION, "num": "1.1.0", "yanked": True, "yank_message": "Unsound, upgrade to 1.2"}
    routes = _routes(
        **{
            f"{API}/frob/1.1.0": httpx.Response(200, json={"version": yanked}),
            f"{API}/frob/1.1.0/dependencies": httpx.Response(200, json={"dependencies": []}),
        }
    )
    result = await read(crates.crate, "https://crates.io/crates/frob/1.1.0/dependencies", routes)
    assert (result.final_url, result.title) == ("https://crates.io/crates/frob/1.1.0", "frob 1.1.0 · crates.io")
    lines = result.text.splitlines()
    assert lines[:3] == [
        "frob 1.1.0",
        "Frobnicates widgets.",
        "注意：此版本已被撤回（yanked）：Unsound, upgrade to 1.2",
    ]
    assert "当前默认版本 1.2.0" in result.text
    assert "依赖：无" in result.text
    assert result.text.endswith("（没有 README）")
    crate_request = next(r for r in routes.seen if r.url.path == "/api/v1/crates/frob")
    assert "default_version" not in crate_request.url.params["include"]


async def test_crate_tabs_are_not_versions_but_versions_are() -> None:
    prerelease = {**VERSION, "num": "1.3.0-rc.1+build.5"}
    routes = _routes(**{f"{API}/frob/1.3.0-rc.1+build.5": httpx.Response(200, json={"version": prerelease})})
    for tab in ("versions", "dependencies", "reverse_dependencies"):
        result = await read(crates.crate, f"https://crates.io/crates/frob/{tab}", routes)
        assert result.final_url == "https://crates.io/crates/frob"
        assert result.text.startswith("frob 1.2.0\n")
    result = await read(crates.crate, "https://crates.io/crates/frob/1.3.0-rc.1+build.5", routes)
    assert result.text.startswith("frob 1.3.0-rc.1+build.5\n")


async def test_crate_failed_dependencies_keep_the_facts() -> None:
    routes = _routes(**{f"{API}/frob/1.2.0/dependencies": httpx.Response(500)})
    result = await read(crates.crate, "https://crates.io/crates/frob", routes)
    assert "许可证 MIT OR Apache-2.0" in result.text
    assert "依赖" not in result.text


async def test_crate_missing_crate_or_version_is_an_error_and_other_pages_fall_back() -> None:
    routes = _routes(
        **{
            f"{API}/no-such-crate": httpx.Response(404, json={"errors": [{"detail": "crate does not exist"}]}),
            f"{API}/frob/9.9.9": httpx.Response(404, json={"errors": [{"detail": "no version 9.9.9"}]}),
            f"{API}/down": httpx.Response(503),
        }
    )
    with pytest.raises(ToolError, match="没有 no-such-crate 这个 crate"):
        await ask(crates.crate, "https://crates.io/crates/no-such-crate", routes)
    with pytest.raises(ToolError, match=r"frob 没有 9\.9\.9 这个版本"):
        await ask(crates.crate, "https://crates.io/crates/frob/9.9.9", routes)
    assert await ask(crates.crate, "https://crates.io/crates/down", routes) is None
    seen = len(routes.seen)
    for other in (
        "https://crates.io/",
        "https://crates.io/crates",
        "https://crates.io/search?q=frob",
        "https://crates.io/users/ferris",
        "https://crates.io/categories/encoding",
    ):
        assert await ask(crates.crate, other, routes) is None, other
    assert len(routes.seen) == seen


def test_crate_dependencies_and_features_are_capped() -> None:
    deps = [{"crate_id": f"dep{i:02d}", "req": "^1", "kind": "normal"} for i in range(45)]
    version = {**VERSION, "features": {f"feat{i:02d}": [] for i in range(35)}}
    text = crates.format_crate({"crate": CRATE}, version, deps, "")
    assert "依赖（45 个，只列出前 40 个）：" in text
    assert "- dep39 ^1" in text
    assert "dep40" not in text
    assert "特性（35 个，只列出前 30 个）：" in text
    assert "feat30" not in text
