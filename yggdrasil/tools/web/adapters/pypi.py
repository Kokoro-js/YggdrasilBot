"""PyPI: a project's facts, dependencies and release history from the JSON API, then its description."""

import re
from datetime import UTC, datetime
from urllib.parse import quote

import httpx

from yggdrasil.core.errors import ToolError
from yggdrasil.tools.shapes import CN_TZ, as_dict, as_list, cn_datetime
from yggdrasil.tools.web.adapters.common import json_body, main_response
from yggdrasil.tools.web.model import MB, AdapterResult, Extracted

_PYPI = "https://pypi.org"
# Bounded lengths, and never dots only: ``.`` and ``..`` would make the API path point elsewhere.
_NAME_RE = re.compile(r"(?!\.*$)[A-Za-z0-9._-]{1,100}")
_VERSION_RE = re.compile(r"(?!\.*$)[A-Za-z0-9._+!-]{1,100}")
_MAX_REQUIRES = 40
_MAX_RELEASES = 10
_MAX_URLS = 15
# A ``license`` field longer than this is the whole license text, not its name.
_MAX_LICENSE_CHARS = 60
_MAX_BYTES = 64 * MB  # every file of every release is listed: ddtrace has 40 MB


async def project(client: httpx.AsyncClient, url: httpx.URL) -> AdapterResult:
    """A project (at a version): the page shows the facts in a sidebar that extraction scatters, and the release
    history only on another tab."""
    segments = [s for s in url.path.split("/") if s]
    if segments[:1] != ["project"] or len(segments) not in (2, 3) or not _NAME_RE.fullmatch(segments[1]):
        return None
    name, version = segments[1], segments[2] if len(segments) == 3 else None
    if version is not None and not _VERSION_RE.fullmatch(version):
        return None
    api = f"{_PYPI}/pypi/{name}/{quote(version, safe='')}/json" if version else f"{_PYPI}/pypi/{name}/json"
    resp = await main_response(client.get(api), "pypi api")
    if resp is not None and resp.status_code == 404:
        raise ToolError(f"PyPI 上没有 {name} 的 {version} 版本" if version else f"PyPI 上没有 {name} 这个项目")
    data = as_dict(json_body(resp, limit=_MAX_BYTES))
    info = as_dict(data.get("info"))
    if not info.get("name"):
        return None
    page = f"{_PYPI}/project/{info['name']}/" + (f"{version}/" if version else "")
    return Extracted(page, f"{_name_version(info)} · PyPI", format_pypi(data), "pypi")


def _name_version(info: dict) -> str:
    return f"{info.get('name')} {info.get('version') or ''}".strip()


def format_pypi(data: dict) -> str:
    """The JSON API answer ``data`` (of the project, or of one version: then without the release history)."""
    info: dict = data["info"]
    lines = [_name_version(info)]
    if summary := " ".join(str(info.get("summary") or "").split()):
        lines.append(summary)
    if info.get("yanked"):
        reason = str(info.get("yanked_reason") or "").strip()
        lines.append("注意：此版本已被撤回（yanked）" + (f"：{reason}" if reason else ""))
    classifiers = [str(c) for c in as_list(info.get("classifiers"))]
    facts = []
    if license_ := _license(info, classifiers):
        facts.append(f"许可证 {license_}")
    if requires_python := str(info.get("requires_python") or "").strip():
        facts.append(f"Python {requires_python}")
    if uploaded := _first_upload(data.get("urls")):
        facts.append(f"发布于 {cn_datetime(uploaded)}")
    if author := _person(info, "author") or _person(info, "maintainer"):
        facts.append(f"作者 {author}")
    if status := next((c.rsplit(" :: ", 1)[-1] for c in classifiers if c.startswith("Development Status ::")), ""):
        facts.append(f"开发状态 {status}")
    if facts:
        lines.append(" · ".join(facts))
    urls = as_dict(info.get("project_urls"))
    if not urls and info.get("home_page"):
        urls = {"Homepage": info["home_page"]}
    if urls:
        shown = list(urls.items())[:_MAX_URLS]
        lines += ["", "项目链接：", *(f"- {label}：{link}" for label, link in shown)]
    if requires := [str(r) for r in as_list(info.get("requires_dist")) if r]:
        more = f"，只列出前 {_MAX_REQUIRES} 个" if len(requires) > _MAX_REQUIRES else ""
        lines += ["", f"依赖（requires_dist，{len(requires)} 个{more}）："]
        lines += [f"- {r}" for r in requires[:_MAX_REQUIRES]]
    if isinstance(releases := data.get("releases"), dict):
        lines += ["", *_history(releases)]
    description = str(info.get("description") or "").strip()
    if description and description != "UNKNOWN":
        lines += ["", "项目说明（README）：", "", description]
    else:
        lines += ["", "（没有项目说明）"]
    return "\n".join(lines)


def _history(releases: dict) -> list[str]:
    """The newest releases by upload time (version strings do not sort), yanked ones marked."""
    dated: list[tuple[datetime, str, str, bool]] = []
    for version, files in releases.items():
        if (uploaded := _first_upload(files)) is None:
            continue  # a release without files: nothing was ever installable
        try:
            moment = datetime.fromisoformat(uploaded)
            moment = moment if moment.tzinfo else moment.replace(tzinfo=UTC)
            day = f"{moment.astimezone(CN_TZ):%Y-%m-%d}"
        except (ValueError, OverflowError):  # not a date, or one at the edge of the calendar
            continue
        yanked = bool(files) and all(isinstance(f, dict) and f.get("yanked") for f in files)
        dated.append((moment, day, str(version), yanked))
    dated.sort(key=lambda row: row[0], reverse=True)
    head = f"版本历史（共 {len(releases)} 个版本" + (
        f"，最新 {_MAX_RELEASES} 个）：" if len(dated) > _MAX_RELEASES else "）："
    )
    rows = [
        f"- {version}  {day}" + ("（已撤回）" if yanked else "") for _, day, version, yanked in dated[:_MAX_RELEASES]
    ]
    return [head, *rows]


def _first_upload(files: object) -> str | None:
    """The upload time of a release's first file (ISO 8601), ``None`` without files."""
    stamps = (as_dict(f).get("upload_time_iso_8601") for f in as_list(files))
    return min((str(s) for s in stamps if s), default=None)


def _license(info: dict, classifiers: list[str]) -> str:
    if expression := str(info.get("license_expression") or "").strip():
        return expression
    license_ = str(info.get("license") or "").strip()
    if license_ and "\n" not in license_ and len(license_) <= _MAX_LICENSE_CHARS:
        return license_
    return next((c.rsplit(" :: ", 1)[-1] for c in classifiers if c.startswith("License ::")), "")


def _person(info: dict, role: str) -> str:
    """The ``author`` or ``maintainer`` name, else the names in its e-mail field, without addresses."""
    if name := str(info.get(role) or "").strip():
        return name
    names = []
    for entry in str(info.get(f"{role}_email") or "").split(","):
        display = entry.partition("<")[0].strip().strip('"')
        if display and "@" not in display:
            names.append(display)
    return "、".join(names)
