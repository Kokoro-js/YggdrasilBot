"""npm: a package version's facts from the registry and the search API, then its README from the jsDelivr CDN."""

import asyncio
import re
from urllib.parse import quote

import httpx

from yggdrasil.core.errors import ToolError
from yggdrasil.tools.shapes import as_count, as_dict, as_list, as_text, cn_count, cn_datetime, fmt_size
from yggdrasil.tools.web.adapters.common import json_body, main_response, optional_get, optional_json
from yggdrasil.tools.web.model import AdapterResult, Extracted

_REGISTRY = "https://registry.npmjs.org"
_SEGMENT_RE = re.compile(r"[A-Za-z0-9._~-]+")
_VERSION_RE = re.compile(r"[A-Za-z0-9._+-]+")
_MAX_NAME_CHARS = 214  # npm's own limit
_MAX_VERSION_CHARS = 256
# jsDelivr paths are case-sensitive and packages spell their README file differently.
_README_NAMES = ("README.md", "readme.md", "Readme.md")
_MAX_DEPS = 40
_MAX_KEYWORDS = 20
_MAX_MAINTAINERS = 10


def _parse(url: httpx.URL) -> tuple[str, str | None] | None:
    """``(name, version)`` of a package page, the version ``None`` for the latest."""
    segments = [s for s in url.path.split("/") if s]
    if segments[:1] != ["package"] or len(segments) < 2:
        return None
    if segments[1].startswith("@"):
        if len(segments) < 3 or not _segment(segments[1][1:], _SEGMENT_RE):
            return None
        name, rest = f"{segments[1]}/{segments[2]}", segments[3:]
        last = segments[2]
    else:
        name, rest, last = segments[1], segments[2:], segments[1]
    if not _segment(last, _SEGMENT_RE) or len(name) > _MAX_NAME_CHARS:
        return None
    if not rest:
        return name, None
    if len(rest) == 2 and rest[0] == "v" and len(rest[1]) <= _MAX_VERSION_CHARS and _segment(rest[1], _VERSION_RE):
        return name, rest[1]
    return None


def _segment(segment: str, pattern: re.Pattern[str]) -> bool:
    """``segment`` matches ``pattern`` and is not made of dots only (``.`` and ``..`` would leave the path)."""
    return pattern.fullmatch(segment) is not None and bool(segment.strip("."))


async def package(client: httpx.AsyncClient, url: httpx.URL) -> AdapterResult:
    """A package (at a version): the registry's version document, the search API's download counts and dates,
    and the README. The page itself sits behind a Cloudflare check that often fails."""
    if (parsed := _parse(url)) is None:
        return None
    name, version = parsed
    registry_name = quote(name, safe="@")  # a scoped name is one path segment: @scope%2Fname
    resp, search, readme = await asyncio.gather(
        main_response(client.get(f"{_REGISTRY}/{registry_name}/{quote(version or 'latest', safe='')}"), "npm registry"),
        optional_json(client.get(f"{_REGISTRY}/-/v1/search", params={"text": name, "size": 5}), "npm search"),
        _readme(client, name, version or "latest"),
    )
    if resp is not None and resp.status_code == 404:
        if version is not None and "version not found" in resp.text:
            raise ToolError(f"npm 上的 {name} 没有 {version} 这个版本")
        raise ToolError(f"npm 上没有 {name} 这个包")
    doc = json_body(resp)
    if not isinstance(doc, dict) or not doc.get("name"):
        return None
    if not readme and isinstance(doc.get("readme"), str):
        readme = doc["readme"].strip()
    if not (hit := _search_hit(search, name)):
        # The search leaves out deprecated packages: their weekly downloads come from the downloads API alone.
        point = await optional_json(
            client.get(f"https://api.npmjs.org/downloads/point/last-week/{name}"), "npm downloads"
        )
        if (weekly := as_count(as_dict(point).get("downloads"))) is not None:
            hit = {"downloads": {"weekly": weekly}}
    page = f"https://www.npmjs.com/package/{name}" + (f"/v/{version}" if version else "")
    return Extracted(page, f"{name} · npm", format_npm(doc, hit, readme), "npm")


async def _readme(client: httpx.AsyncClient, name: str, version: str) -> str:
    base = f"https://cdn.jsdelivr.net/npm/{name}@{quote(version, safe='')}"
    resp = await optional_get(client.get(f"{base}/{_README_NAMES[0]}"), "npm readme")
    if resp is None:
        tries = [optional_get(client.get(f"{base}/{file}"), "npm readme") for file in _README_NAMES[1:]]
        resp = next((r for r in await asyncio.gather(*tries) if r is not None), None)
    return resp.text.strip() if resp is not None else ""


def _search_hit(search: object, name: str) -> dict:
    for hit in as_list(as_dict(search).get("objects")):
        if isinstance(hit, dict) and isinstance(hit.get("package"), dict) and hit["package"].get("name") == name:
            return hit
    return {}


def format_npm(doc: dict, hit: dict, readme: str) -> str:
    """The version document ``doc``, the package's search hit ``hit`` (``{}`` when the search failed) and the
    README."""
    latest = as_dict(hit.get("package"))
    name, version = doc.get("name"), doc.get("version")
    lines = [f"{name}@{version}"]
    if description := " ".join(str(doc.get("description") or latest.get("description") or "").split()):
        lines.append(description)
    if deprecated := doc.get("deprecated"):
        reason = deprecated.strip() if isinstance(deprecated, str) else ""
        lines.append("注意：此版本已被作者弃用（deprecated）" + (f"：{reason}" if reason else ""))
    facts = []
    if license_ := _license(doc.get("license") or latest.get("license")):
        facts.append(f"许可证 {license_}")
    downloads = as_dict(hit.get("downloads"))
    for label, key in (("周下载", "weekly"), ("月下载", "monthly")):
        if (count := as_count(downloads.get(key))) is not None:
            facts.append(f"{label} {cn_count(count)}")
    if isinstance(date := latest.get("date"), str) and date:
        when = cn_datetime(date)
        same = latest.get("version") == version
        facts.append(f"发布于 {when}" if same else f"最新版 {latest.get('version')} 发布于 {when}")
    dependents = hit.get("dependents")  # a number, or a string of digits
    if isinstance(dependents, str) and dependents.isascii() and dependents.isdigit() and len(dependents) < 16:
        dependents = int(dependents)
    if (dependents := as_count(dependents)) is not None:
        facts.append(f"被 {cn_count(dependents)} 个包依赖")
    if facts:
        lines.append(" · ".join(facts))
    candidates = (latest.get("maintainers"), doc.get("maintainers"))
    people = next((raw for raw in candidates if isinstance(raw, list) and raw), [])
    maintainers = [
        str(m.get("username") or m.get("name"))
        for m in people
        if isinstance(m, dict) and (m.get("username") or m.get("name"))
    ]
    if maintainers:
        more = f"等 {len(maintainers)} 人" if len(maintainers) > _MAX_MAINTAINERS else ""
        lines.append("维护者：" + "、".join(maintainers[:_MAX_MAINTAINERS]) + more)
    links = as_dict(latest.get("links"))
    repository = _repository(doc.get("repository")) or str(links.get("repository") or "")
    if repository:
        lines.append(f"仓库：{_clean_repository(repository)}")
    if homepage := str(doc.get("homepage") or links.get("homepage") or ""):
        lines.append(f"主页：{homepage}")
    if keywords := [str(k) for k in as_list(doc.get("keywords")) if k]:
        lines.append("关键词：" + "、".join(keywords[:_MAX_KEYWORDS]))
    for label, key in (("依赖", "dependencies"), ("对等依赖", "peerDependencies")):
        lines += _dependency_lines(label, doc.get(key))
    if engines := as_dict(doc.get("engines")):
        lines.append("运行环境：" + "，".join(f"{k} {v}" for k, v in engines.items()))
    dist = as_dict(doc.get("dist"))
    package_facts = []
    if (size := as_count(dist.get("unpackedSize"))) is not None:
        package_facts.append(f"解包大小 {fmt_size(size)}")
    if (files := as_count(dist.get("fileCount"))) is not None:
        package_facts.append(f"{files} 个文件")
    if package_facts:
        lines.append(" · ".join(package_facts))
    lines += ["", "README：", "", readme] if readme else ["", "（没有 README）"]
    return "\n".join(lines)


def _dependency_lines(label: str, deps: object) -> list[str]:
    if not isinstance(deps, dict) or not deps:
        return []
    shown = list(deps.items())[:_MAX_DEPS]
    head = f"{label}（{len(deps)} 个" + (f"，只列出前 {_MAX_DEPS} 个）：" if len(deps) > _MAX_DEPS else "）：")
    return [head, *(f"- {dep} {spec}" for dep, spec in shown)]


def _license(value: object) -> str:
    if isinstance(value, dict):  # old packages: {"type": "MIT", "url": ...}
        value = value.get("type")
    return as_text(value)


def _repository(value: object) -> str:
    if isinstance(value, dict):
        value = value.get("url")
    return as_text(value)


def _clean_repository(url: str) -> str:
    """``git+https://github.com/a/b.git`` as the browsable ``https://github.com/a/b``."""
    url = url.removeprefix("git+")
    if url.startswith("git://"):
        url = "https://" + url.removeprefix("git://")
    return url.removesuffix(".git")
