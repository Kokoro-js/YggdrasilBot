"""crates.io: a crate version's facts, features and dependencies from the API, then its README."""

import asyncio
import re

import httpx

from yggdrasil.core.errors import ToolError
from yggdrasil.tools.shapes import as_count, as_dict, as_list, cn_count, cn_datetime, fmt_size
from yggdrasil.tools.web.adapters.common import (
    API_HEADERS,
    fragment_text,
    json_body,
    main_response,
    optional_get,
    optional_json,
)
from yggdrasil.tools.web.model import AdapterResult, Extracted

# Refuses requests without a User-Agent that identifies the client.
_API = "https://crates.io/api/v1/crates"
_NAME_RE = re.compile(r"[A-Za-z0-9_-]{1,100}")
# A version segment, as opposed to the page tabs (``versions``, ``dependencies``, ``reverse_dependencies``); only
# matched against segments of up to _MAX_VERSION_CHARS.
_VERSION_RE = re.compile(r"\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.+-]*)?")
_MAX_VERSION_CHARS = 100
# A README larger than this is not worth converting.
_MAX_README_BYTES = 1024 * 1024
# ``downloads`` adds the recent (90-day) download count; ``default_version`` adds that one version, not all of them.
_CRATE_INCLUDE = "keywords,categories,downloads"
_MAX_DEPS = 40
_MAX_FEATURES = 30


async def crate(client: httpx.AsyncClient, url: httpx.URL) -> AdapterResult:
    """A crate (at a version): crates.io is a JavaScript app that only reads through the browser."""
    segments = [s for s in url.path.split("/") if s]
    if segments[:1] != ["crates"] or len(segments) < 2 or not _NAME_RE.fullmatch(segments[1]):
        return None
    name = segments[1]
    version = segments[2] if len(segments) > 2 and _is_version(segments[2]) else None
    if version is None:
        params = {"include": f"default_version,{_CRATE_INCLUDE}"}
        resp = await main_response(client.get(f"{_API}/{name}", params=params, headers=API_HEADERS), "crates.io")
        data = _crate_data(resp, name)
        if data is None:
            return None
        num = raw if isinstance(raw := data["crate"].get("default_version"), str) and _is_version(raw) else ""
        listed = as_list(data.get("versions"))
        version_doc = next((v for v in listed if isinstance(v, dict) and v.get("num") == num), {})
        deps, readme = (
            await asyncio.gather(_dependencies(client, name, num), _readme(client, name, num)) if num else (None, "")
        )
    else:
        num = version
        resp, version_resp, deps, readme = await asyncio.gather(
            main_response(
                client.get(f"{_API}/{name}", params={"include": _CRATE_INCLUDE}, headers=API_HEADERS), "crates.io"
            ),
            main_response(client.get(f"{_API}/{name}/{version}", headers=API_HEADERS), "crates.io version"),
            _dependencies(client, name, version),
            _readme(client, name, version),
        )
        if (data := _crate_data(resp, name)) is None:
            return None
        if version_resp is not None and version_resp.status_code == 404:
            raise ToolError(f"crates.io 上的 {name} 没有 {version} 这个版本")
        found = as_dict(json_body(version_resp)).get("version")
        version_doc = found if isinstance(found, dict) else {"num": version}  # facts of the crate alone
    page = f"https://crates.io/crates/{name}" + (f"/{version}" if version else "")
    title = f"{name} {num} · crates.io" if num else f"{name} · crates.io"
    return Extracted(page, title, format_crate(data, version_doc, deps, readme), "crates")


def _is_version(segment: str) -> bool:
    return len(segment) <= _MAX_VERSION_CHARS and _VERSION_RE.fullmatch(segment) is not None


def _crate_data(resp: httpx.Response | None, name: str) -> dict | None:
    """The crate API answer; ``None`` when it is unavailable, :class:`ToolError` when the crate does not exist."""
    if resp is not None and resp.status_code == 404:
        raise ToolError(f"crates.io 上没有 {name} 这个 crate")
    data = json_body(resp)
    return data if isinstance(data, dict) and isinstance(data.get("crate"), dict) else None


async def _dependencies(client: httpx.AsyncClient, name: str, version: str) -> list[dict] | None:
    data = await optional_json(
        client.get(f"{_API}/{name}/{version}/dependencies", headers=API_HEADERS), "crates.io dependencies"
    )
    deps = as_dict(data).get("dependencies")
    return [d for d in deps if isinstance(d, dict)] if isinstance(deps, list) else None


async def _readme(client: httpx.AsyncClient, name: str, version: str) -> str:
    # Redirects to the README rendered as an HTML fragment on static.crates.io.
    resp = await optional_get(client.get(f"{_API}/{name}/{version}/readme", headers=API_HEADERS), "crates.io readme")
    if resp is None or "html" not in resp.headers.get("content-type", "html") or len(resp.content) > _MAX_README_BYTES:
        return ""
    return await asyncio.to_thread(fragment_text, resp.text)


def format_crate(data: dict, version: dict, deps: list[dict] | None, readme: str) -> str:
    """The crate API answer ``data``, the version object ``version`` (``{}`` when unknown), its dependency list
    (``None`` when that request failed) and the README in Markdown."""
    info: dict = data["crate"]
    num = version.get("num") or info.get("default_version") or ""
    lines = [f"{info.get('name')} {num}".strip()]
    if description := " ".join(str(version.get("description") or info.get("description") or "").split()):
        lines.append(description)
    if version.get("yanked"):
        reason = str(version.get("yank_message") or "").strip()
        lines.append("注意：此版本已被撤回（yanked）" + (f"：{reason}" if reason else ""))
    facts = []
    if license_ := version.get("license"):
        facts.append(f"许可证 {license_}")
    if (total := as_count(info.get("downloads"))) is not None:
        facts.append(f"总下载 {cn_count(total)}")
    if (recent := as_count(info.get("recent_downloads"))) is not None:
        facts.append(f"近 90 天下载 {cn_count(recent)}")
    if version.get("created_at"):
        facts.append(f"发布于 {cn_datetime(version['created_at'])}")
    if rust := version.get("rust_version"):
        facts.append(f"最低 Rust {rust}")
    if edition := version.get("edition"):
        facts.append(f"Edition {edition}")
    if (size := as_count(version.get("crate_size"))) is not None:
        facts.append(f"包大小 {fmt_size(size)}")
    if facts:
        lines.append(" · ".join(facts))
    versions = []
    if isinstance(count := info.get("num_versions"), int):
        versions.append(f"共 {count} 个版本")
    if (default := info.get("default_version")) and default != num:
        versions.append(f"当前默认版本 {default}")
    if info.get("updated_at"):
        versions.append(f"最近更新 {cn_datetime(info['updated_at'])}")
    publisher = as_dict(version.get("published_by"))
    if publisher.get("login"):
        versions.append(f"此版本发布者 {publisher['login']}")
    if versions:
        lines.append(" · ".join(versions))
    for label, key in (("仓库", "repository"), ("文档", "documentation"), ("主页", "homepage")):
        if link := version.get(key) or info.get(key):
            lines.append(f"{label}：{link}")
    if keywords := [str(k) for k in as_list(info.get("keywords")) if k]:
        lines.append("关键词：" + "、".join(keywords))
    named = {str(c.get("id")): str(c.get("category")) for c in as_list(data.get("categories")) if isinstance(c, dict)}
    if categories := [named.get(str(c), str(c)) for c in as_list(info.get("categories")) if c]:
        lines.append("分类：" + "、".join(categories))
    if features := list(as_dict(version.get("features"))):
        more = f"，只列出前 {_MAX_FEATURES} 个" if len(features) > _MAX_FEATURES else ""
        lines.append(f"特性（{len(features)} 个{more}）：" + "、".join(features[:_MAX_FEATURES]))
    if deps is not None:
        lines += _dependency_lines(deps)
    lines += ["", "README：", "", readme] if readme else ["", "（没有 README）"]
    return "\n".join(lines)


def _dependency_lines(deps: list[dict]) -> list[str]:
    normal = [d for d in deps if d.get("kind") in (None, "normal")]
    lines = []
    if normal:
        more = f"，只列出前 {_MAX_DEPS} 个" if len(normal) > _MAX_DEPS else ""
        lines.append(f"依赖（{len(normal)} 个{more}）：")
        for dep in normal[:_MAX_DEPS]:
            notes = ["可选"] if dep.get("optional") else []
            if dep.get("target"):
                notes.append(f"仅 {dep['target']}")
            note = f"（{'，'.join(notes)}）" if notes else ""
            lines.append(f"- {dep.get('crate_id')} {dep.get('req') or '*'}{note}")
    else:
        lines.append("依赖：无")
    others = [
        f"{label} {n} 个"
        for label, kind in (("开发依赖", "dev"), ("构建依赖", "build"))
        if (n := sum(1 for d in deps if d.get("kind") == kind))
    ]
    if others:
        lines.append(" · ".join(others))
    return lines
