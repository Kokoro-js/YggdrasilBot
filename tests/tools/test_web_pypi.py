"""The PyPI adapter of ``read_url``: the JSON API keeps the facts and the release history the page scatters."""

import httpx
import pytest

from tests.support.routes import Routes
from tests.support.web import ask, read
from yggdrasil.tools.errors import ToolError
from yggdrasil.tools.web.adapters import pypi


def _files(stamp: str, *, yanked: bool = False) -> list[dict]:
    """A release's files: a wheel uploaded a minute after the sdist."""
    return [
        {"packagetype": "bdist_wheel", "upload_time_iso_8601": f"{stamp}T10:01:00.000000Z", "yanked": yanked},
        {"packagetype": "sdist", "upload_time_iso_8601": f"{stamp}T10:00:00.000000Z", "yanked": yanked},
    ]


INFO = {
    "name": "Tickle",
    "version": "10.0",
    "summary": "Schedules\ntickles.",
    "license": "MIT",
    "license_expression": None,
    "requires_python": ">=3.10",
    "author": None,
    "author_email": "Ada Example <ada@example.org>",
    "classifiers": ["Development Status :: 5 - Production/Stable", "License :: OSI Approved :: MIT License"],
    "project_urls": {"Source": "https://github.com/example/tickle", "Changelog": "https://tickle.example.org/news"},
    "requires_dist": ["tzlocal>=3.0", 'redis>=3.0; extra == "redis"'],
    "description": "Tickle\n======\n\nSchedules tickles.",
    "yanked": False,
    "yanked_reason": None,
}
# Release keys in the API's order (version strings sorted as text); 9.0 was a hotfix released after 10.0b1.
RELEASES = {
    **{f"1.{i}": _files(f"2020-01-{i + 1:02d}") for i in range(10)},
    "10.0": _files("2026-06-28"),
    "10.0b1": _files("2026-01-10"),
    "2.0": _files("2021-05-05", yanked=True),
    "9.0": _files("2026-03-01"),
    "9.1.dev0": [],
}
PROJECT = {"info": INFO, "releases": RELEASES, "urls": _files("2026-06-28")}


async def test_pypi_project_gives_facts_dependencies_and_history_by_upload_time() -> None:
    routes = Routes({"https://pypi.org/pypi/tickle/json": httpx.Response(200, json=PROJECT)})
    result = await read(pypi.project, "https://pypi.org/project/tickle/", routes)
    assert (result.final_url, result.title, result.via) == (
        "https://pypi.org/project/Tickle/",
        "Tickle 10.0 · PyPI",
        "pypi",
    )
    text = result.text
    assert text.startswith(
        "Tickle 10.0\n"
        "Schedules tickles.\n"
        "许可证 MIT · Python >=3.10 · 发布于 2026-06-28 18:00（北京时间） · 作者 Ada Example · "
        "开发状态 5 - Production/Stable\n"
    )
    assert "ada@example.org" not in text
    assert (
        "项目链接：\n- Source：https://github.com/example/tickle\n- Changelog：https://tickle.example.org/news" in text
    )
    assert '依赖（requires_dist，2 个）：\n- tzlocal>=3.0\n- redis>=3.0; extra == "redis"' in text
    history = text.split("版本历史", 1)[1].split("\n\n", 1)[0].splitlines()
    assert history[0] == "（共 15 个版本，最新 10 个）："
    assert history[1:5] == [
        "- 10.0  2026-06-28",
        "- 9.0  2026-03-01",
        "- 10.0b1  2026-01-10",
        "- 2.0  2021-05-05（已撤回）",
    ]
    assert len(history) == 11
    assert text.endswith("项目说明（README）：\n\nTickle\n======\n\nSchedules tickles.")


async def test_pypi_version_page_reads_that_version_and_flags_a_yank() -> None:
    info = {**INFO, "version": "9.0", "yanked": True, "yanked_reason": "Breaks on Windows"}
    routes = Routes(
        {
            "https://pypi.org/pypi/tickle/9.0/json": httpx.Response(
                200, json={"info": info, "urls": _files("2026-03-01")}
            )
        }
    )
    result = await read(pypi.project, "https://pypi.org/project/tickle/9.0/", routes)
    assert result.final_url == "https://pypi.org/project/Tickle/9.0/"
    lines = result.text.splitlines()
    assert lines[:3] == ["Tickle 9.0", "Schedules tickles.", "注意：此版本已被撤回（yanked）：Breaks on Windows"]
    assert "发布于 2026-03-01 18:00（北京时间）" in lines[3]
    assert "版本历史" not in result.text  # the version endpoint has none


async def test_pypi_license_falls_back_from_full_text_to_the_classifier() -> None:
    info = {**INFO, "license": "MIT License\n\nCopyright (c) 2026 Example\n\nPermission is hereby granted..."}
    text = pypi.format_pypi({"info": info, "urls": []})
    assert "许可证 MIT License · " in text
    expression = pypi.format_pypi({"info": {**info, "license_expression": "Apache-2.0 OR MIT"}, "urls": []})
    assert "许可证 Apache-2.0 OR MIT · " in expression


def test_pypi_requirements_are_capped() -> None:
    requires = [f"dep{i:02d}>=1" for i in range(45)]
    text = pypi.format_pypi({"info": {**INFO, "requires_dist": requires}, "urls": []})
    assert "依赖（requires_dist，45 个，只列出前 40 个）：" in text
    assert "- dep39>=1" in text
    assert "dep40" not in text


async def test_pypi_missing_project_is_an_error_and_other_pages_fall_back() -> None:
    routes = Routes(
        {
            "https://pypi.org/pypi/no-such-thing/json": httpx.Response(404, json={"message": "Not Found"}),
            "https://pypi.org/pypi/tickle/0.0.1/json": httpx.Response(404, json={"message": "Not Found"}),
            "https://pypi.org/pypi/tickle/json": httpx.Response(503, text="maintenance"),
        }
    )
    with pytest.raises(ToolError, match="PyPI 上没有 no-such-thing 这个项目"):
        await ask(pypi.project, "https://pypi.org/project/no-such-thing/", routes)
    with pytest.raises(ToolError, match=r"PyPI 上没有 tickle 的 0\.0\.1 版本"):
        await ask(pypi.project, "https://pypi.org/project/tickle/0.0.1/", routes)
    assert await ask(pypi.project, "https://pypi.org/project/tickle/", routes) is None
    seen = len(routes.seen)
    for other in (
        "https://pypi.org/",
        "https://pypi.org/search/?q=tickle",
        "https://pypi.org/user/ada/",
        "https://pypi.org/project/tickle/9.0/extra/",
        "https://pypi.org/project/%2e/requests/",
        "https://pypi.org/project/%2e%2e/",
        "https://pypi.org/project/tickle/%2e%2e/",
        "https://pypi.org/project/" + "t" * 101 + "/",
    ):
        assert await ask(pypi.project, other, routes) is None, other
    assert len(routes.seen) == seen
