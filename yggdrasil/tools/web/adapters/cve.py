"""CVE.org: a CVE record from the CVE Services API."""

import re

import httpx

from yggdrasil.core.errors import ToolError
from yggdrasil.tools.shapes import as_dict, as_list, cn_datetime
from yggdrasil.tools.web.adapters.common import API_HEADERS, json_body, main_response
from yggdrasil.tools.web.model import AdapterResult, Extracted

_CVE_API = "https://cveawg.mitre.org/api"
_CVE_ID_RE = re.compile(r"^CVE-\d{4}-\d{4,19}\Z", re.IGNORECASE)
_MAX_AFFECTED_LINES = 30
_MAX_REFERENCES = 30
_STATES = {"PUBLISHED": "已发布", "RESERVED": "已预留", "REJECTED": "已拒绝"}
_CVSS_KEYS = (("cvssV4_0", "4.0"), ("cvssV3_1", "3.1"), ("cvssV3_0", "3.0"), ("cvssV2_0", "2.0"))
_VERSION_STATUSES = {"affected": "受影响", "unaffected": "不受影响", "unknown": "未知"}
# CISA's SSVC decision points and their values.
_SSVC_NAMES = {"Exploitation": "利用情况", "Automatable": "可自动化利用", "Technical Impact": "技术影响"}
_SSVC_VALUES = {
    "none": "无已知利用",
    "poc": "有公开的概念验证",
    "active": "已被在野利用",
    "yes": "是",
    "no": "否",
    "partial": "部分",
    "total": "完全",
}


async def record(client: httpx.AsyncClient, url: httpx.URL) -> AdapterResult:
    """A CVE record: the page is a JavaScript app that renders the same JSON."""
    cve_id = url.params.get("id", "").strip()
    if url.path.rstrip("/").lower() != "/cverecord" or not _CVE_ID_RE.match(cve_id):
        return None
    cve_id = cve_id.upper()
    resp = await main_response(client.get(f"{_CVE_API}/cve/{cve_id}", headers=API_HEADERS), "cve api")
    if resp is not None and resp.status_code == 404:
        # Reserved ids have no record; the id endpoint, which the site asks next, knows them.
        resp = await main_response(client.get(f"{_CVE_API}/cve-id/{cve_id}", headers=API_HEADERS), "cve id api")
        if resp is not None and resp.status_code == 404:
            raise ToolError(f"{cve_id} 不存在：CVE 没有分配过这个编号")
        info = json_body(resp)
        text = format_cve_id(cve_id, info) if isinstance(info, dict) and info.get("state") else None
    else:
        data = json_body(resp)
        text = format_cve(data) if isinstance(data, dict) and isinstance(data.get("cveMetadata"), dict) else None
    if text is None:
        return None
    return Extracted(f"https://www.cve.org/CVERecord?id={cve_id}", f"{cve_id} | CVE", text, "cve")


def format_cve_id(cve_id: str, info: dict) -> str:
    """An id without a record (in practice reserved): just its state."""
    state = str(info.get("state"))
    lines = [cve_id, f"状态：{_STATES.get(state, state)}（{state}）"]
    if (owner := info.get("owning_cna")) and owner != "[REDACTED]":
        lines.append(f"分配者：{owner}")
    if state == "RESERVED":
        lines.append("这个编号已被 CNA 预留，但漏洞记录还没有公开：没有描述、评分或受影响产品等任何细节。")
    return "\n".join(lines)


def format_cve(data: dict) -> str:
    """Scores, weakness types, description, affected products, CISA's notes, fixes, then references."""
    meta = data["cveMetadata"]
    containers = as_dict(data.get("containers"))
    cna = as_dict(containers.get("cna"))
    adps = [a for a in as_list(containers.get("adp")) if isinstance(a, dict)]
    cve_id = str(meta.get("cveId") or "CVE")
    state = str(meta.get("state") or "")
    lines = [f"{cve_id}：{cna['title']}" if cna.get("title") else cve_id]
    facts = [f"状态 {_STATES.get(state, state)}（{state}）"] if state else []
    if assigner := meta.get("assignerShortName"):
        facts.append(f"分配者 {assigner}")
    for label, key in (("发布于", "datePublished"), ("更新于", "dateUpdated"), ("拒绝于", "dateRejected")):
        if stamp := meta.get(key):
            facts.append(f"{label} {cn_datetime(stamp)}")
    lines.append(" · ".join(facts))
    if state == "REJECTED":
        reasons = _english(cna.get("rejectedReasons"))
        lines += ["", "这个编号已被拒绝，不代表任何漏洞。", *(f"拒绝原因：{r}" for r in reasons)]
        if replaced := [str(r) for r in as_list(cna.get("replacedBy")) if r]:
            lines.append("由以下编号取代：" + "、".join(replaced))
        return "\n".join(lines)

    cna_name = _provider(cna) or str(assigner or "CNA")
    scores = _scores(cna, f"{cna_name}（CNA）")
    for adp in adps:
        scores += _scores(adp, _provider(adp) or "ADP")
    if scores:
        lines += ["", "严重性评分：", *scores]
    if cwes := _cwes(cna):
        lines.append("弱点类型（CWE）：" + "；".join(cwes))
    for adp in adps:
        lines += _cisa_notes(adp)
    if descriptions := _english(cna.get("descriptions")):
        lines += ["", "描述：", *descriptions]
    if affected := _affected(cna.get("affected")):
        lines += ["", *affected]
    for label, key in (("解决方案", "solutions"), ("临时缓解措施", "workarounds")):
        if texts := _english(cna.get(key)):
            lines += ["", f"{label}：", *texts]
    if references := _references([cna, *adps]):
        lines += ["", *references]
    return "\n".join(lines)


def _scores(container: dict, source: str) -> list[str]:
    """CVSS scores and other severity ratings of one container, each saying who gave it."""
    lines = []
    for metric in as_list(container.get("metrics")):
        if not isinstance(metric, dict):
            continue
        for key, version in _CVSS_KEYS:
            cvss = metric.get(key)
            if not isinstance(cvss, dict) or cvss.get("baseScore") is None:
                continue
            line = f"- CVSS {cvss.get('version') or version}：{cvss['baseScore']}"
            if severity := str(cvss.get("baseSeverity") or "").capitalize():
                line += f" {severity}"
            if vector := cvss.get("vectorString"):
                line += f"（{vector}）"
            lines.append(f"{line} · 来源 {source}")
        kind, content = _other(metric)
        if isinstance(content.get("value"), str) and kind:
            lines.append(f"- {kind}：{content['value']} · 来源 {source}")
    return lines


def _cwes(cna: dict) -> list[str]:
    found: list[str] = []
    for problem in as_list(cna.get("problemTypes")):
        for entry in as_list(as_dict(problem).get("descriptions")):
            if not isinstance(entry, dict):
                continue
            cwe = str(entry.get("cweId") or "").strip()
            name = str(entry.get("description") or "").strip()
            if cwe and name.startswith(cwe):
                name = name[len(cwe) :].lstrip(" :：-")
            text = f"{cwe} {name}".strip() if cwe else name
            if text and text.lower() not in ("n/a", "cwe-noinfo") and text not in found:
                found.append(text)
    return found


def _cisa_notes(adp: dict) -> list[str]:
    """CISA's SSVC decision and its Known Exploited Vulnerabilities entry, from its ADP container."""
    lines = []
    for metric in as_list(adp.get("metrics")):
        kind, content = _other(metric)
        if kind == "ssvc":
            points = []
            for option in as_list(content.get("options")):
                for name, value in as_dict(option).items():
                    shown = _SSVC_VALUES.get(str(value).lower(), str(value))
                    points.append(f"{_SSVC_NAMES.get(name, name)} {shown}")
            if points:
                lines.append(f"CISA SSVC 评估（{_provider(adp) or 'CISA'}）：" + " · ".join(points))
        elif kind == "kev":
            line = "CISA KEV：已列入“已知被利用漏洞”目录"
            if added := content.get("dateAdded"):
                line += f"（{added} 加入）"
            if reference := content.get("reference"):
                line += f"，{reference}"
            lines.append(line)
    return lines


def _other(metric: object) -> tuple[str, dict]:
    """The type and content of a metric that is not a CVSS score (``{"other": {"type": …, "content": {…}}}``)."""
    other = as_dict(as_dict(metric).get("other"))
    content = other.get("content")
    return (str(other.get("type") or ""), content) if isinstance(content, dict) else ("", {})


def _affected(entries: object) -> list[str]:
    """Each product with its version ranges and their status, capped at about :data:`_MAX_AFFECTED_LINES` lines."""
    products = [e for e in as_list(entries) if isinstance(e, dict)]
    lines: list[str] = []
    total = shown = listed = 0
    for product in products:
        versions = [v for v in as_list(product.get("versions")) if isinstance(v, dict)]
        total += len(versions)
        if len(lines) >= _MAX_AFFECTED_LINES:
            continue
        listed += 1
        name = _product_name(product)
        default = _VERSION_STATUSES.get(str(product.get("defaultStatus")))
        if not versions:
            lines.append(f"- {name}：{default or '未给出版本'}")
            continue
        lines.append(f"- {name}（未列出的版本：{default}）：" if default else f"- {name}：")
        for version in versions:
            if len(lines) >= _MAX_AFFECTED_LINES:
                break
            lines.append(f"  - {_version_range(version)}")
            shown += 1
    if not lines:
        return []
    head = f"受影响产品（共 {len(products)} 个产品条目" + (f"、{total} 个版本范围" if total else "")
    if listed < len(products) or shown < total:
        head += f"；只列出 {listed} 个产品条目的 {shown} 个版本范围"
    return [head + "）：", *lines]


def _product_name(product: dict) -> str:
    vendor = str(product.get("vendor") or "").strip()
    package = str(product.get("packageName") or "").strip()
    name = str(product.get("product") or "").strip() or package or "未知产品"
    if vendor and vendor.lower() not in ("n/a", "unknown") and not name.lower().startswith(vendor.lower()):
        name = f"{vendor} {name}"
    return f"{name}（包 {package}）" if package and not name.endswith(package) else name


def _version_range(version: dict) -> str:
    is_git = version.get("versionType") == "git"

    def v(key: str) -> str:
        value = str(version.get(key) or "").strip()
        return value[:12] if is_git else value

    start, below, upto = v("version"), v("lessThan"), v("lessThanOrEqual")
    open_start = start in ("", "0", "*")
    if below:
        span = f"{below} 之前" if open_start else f"{start} 至 {below} 之前"
    elif upto == "*":
        span = "所有版本" if open_start else f"{start} 及以后"
    elif upto:
        span = f"{upto} 及以前" if open_start else f"{start} 至 {upto}"
    else:
        span = start or "所有版本"
    status = str(version.get("status") or "")
    line = f"{span}：{_VERSION_STATUSES.get(status, status or '未知')}"
    if is_git:
        line += "（git 提交）"
    changes = [
        f"自 {c['at']} 起{_VERSION_STATUSES.get(str(c.get('status')), str(c.get('status')))}"
        for c in as_list(version.get("changes"))
        if isinstance(c, dict) and c.get("at")
    ]
    return f"{line}（{'；'.join(changes)}）" if changes else line


def _references(containers: list[dict]) -> list[str]:
    seen: dict[str, list[str]] = {}
    for container in containers:
        for ref in as_list(container.get("references")):
            if not isinstance(ref, dict) or not isinstance(ref.get("url"), str) or not ref["url"]:
                continue
            tags = seen.setdefault(ref["url"], [])
            for tag in as_list(ref.get("tags")):
                if isinstance(tag, str) and not tag.startswith("x_") and tag not in tags:
                    tags.append(tag)
    if not seen:
        return []
    head = f"参考链接（共 {len(seen)} 个"
    head += f"，只列出前 {_MAX_REFERENCES} 个）：" if len(seen) > _MAX_REFERENCES else "）："
    lines = [head]
    for link, tags in list(seen.items())[:_MAX_REFERENCES]:
        lines.append(f"- {link}（{', '.join(tags)}）" if tags else f"- {link}")
    return lines


def _english(entries: object) -> list[str]:
    """The English texts of a list of ``{lang, value}`` (all of them if none is English), blank runs squeezed."""
    texts = [e for e in as_list(entries) if isinstance(e, dict) and isinstance(e.get("value"), str)]
    english = [e for e in texts if str(e.get("lang") or "").lower().startswith("en")] or texts
    cleaned = ("\n".join(line.rstrip() for line in e["value"].splitlines()) for e in english)
    return [text for raw in cleaned if (text := re.sub(r"\n{3,}", "\n\n", raw).strip())]


def _provider(container: dict) -> str:
    return str(as_dict(container.get("providerMetadata")).get("shortName") or "")
