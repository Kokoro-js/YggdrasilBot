"""The CVE.org adapter of ``read_url``: a CVE record from the CVE Services API instead of the JavaScript app."""

import httpx
import pytest

from tests.support.routes import Routes
from tests.support.web import ask, read
from yggdrasil.tools.errors import ToolError
from yggdrasil.tools.web.adapters import cve

RECORD_API = "https://cveawg.mitre.org/api/cve/CVE-2026-0001"
ID_API = "https://cveawg.mitre.org/api/cve-id/CVE-2026-0001"
CVSS_CNA = "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"
CVSS_ADP = "CVSS:3.1/AV:N/AC:H/PR:N/UI:N/S:U/C:H/I:H/A:H"

RECORD = {
    "dataType": "CVE_RECORD",
    "cveMetadata": {
        "cveId": "CVE-2026-0001",
        "state": "PUBLISHED",
        "assignerShortName": "acme",
        "datePublished": "2026-01-15T00:00:00.000Z",
        "dateUpdated": "2026-01-20T10:00:00.000Z",
    },
    "containers": {
        "cna": {
            "title": "Frobnicator: use-after-free in packet parser",
            "providerMetadata": {"shortName": "acme"},
            "metrics": [
                {
                    "format": "CVSS",
                    "cvssV3_1": {
                        "version": "3.1",
                        "baseScore": 9.8,
                        "baseSeverity": "CRITICAL",
                        "vectorString": CVSS_CNA,
                    },
                },
                {"other": {"type": "Acme severity rating", "content": {"value": "Critical"}}},
            ],
            "problemTypes": [
                {"descriptions": [{"lang": "en", "cweId": "CWE-416", "description": "CWE-416 Use After Free"}]}
            ],
            "descriptions": [
                {"lang": "de", "value": "Ein Use-after-free im Frobnicator."},
                {"lang": "en", "value": "A use-after-free in the frobnicator\r\nallows remote code execution."},
            ],
            "affected": [
                {
                    "vendor": "Acme",
                    "product": "Frobnicator",
                    "defaultStatus": "unaffected",
                    "versions": [
                        {"version": "1.0", "lessThan": "1.4.2", "status": "affected", "versionType": "semver"},
                        {"version": "2.0", "lessThanOrEqual": "2.1.*", "status": "affected"},
                        {"version": "3.0", "lessThanOrEqual": "*", "status": "unaffected"},
                    ],
                }
            ],
            "workarounds": [{"lang": "en", "value": "Disable the frob-net module."}],
            "solutions": [{"lang": "en", "value": "Upgrade to 1.4.2 or later."}],
            "references": [
                {"url": "https://acme.example/advisory/1", "tags": ["vendor-advisory", "x_refsource_ACME"]},
                {"url": "https://acme.example/commit/abc"},
            ],
        },
        "adp": [
            {
                "title": "CISA ADP Vulnrichment",
                "providerMetadata": {"shortName": "CISA-ADP"},
                "metrics": [
                    {
                        "cvssV3_1": {
                            "version": "3.1",
                            "baseScore": 8.1,
                            "baseSeverity": "HIGH",
                            "vectorString": CVSS_ADP,
                        }
                    },
                    {
                        "other": {
                            "type": "ssvc",
                            "content": {
                                "options": [
                                    {"Exploitation": "active"},
                                    {"Automatable": "yes"},
                                    {"Technical Impact": "total"},
                                ],
                            },
                        }
                    },
                    {
                        "other": {
                            "type": "kev",
                            "content": {"dateAdded": "2026-01-22", "reference": "https://www.cisa.gov/kev"},
                        }
                    },
                ],
                "references": [{"url": "https://acme.example/advisory/1", "tags": ["government-resource"]}],
            },
            {"title": "CVE Program Container", "providerMetadata": {"shortName": "CVE"}, "references": "odd"},
        ],
    },
}


async def test_cve_record_shows_scores_from_cna_and_adp() -> None:
    routes = Routes({RECORD_API: httpx.Response(200, json=RECORD)})
    result = await read(cve.record, "https://www.cve.org/CVERecord?id=cve-2026-0001", routes)
    for other in (
        "https://www.cve.org/CVERecord?id=not-a-cve",
        "https://www.cve.org/CVERecord/SearchResults?query=frobnicator",
        "https://www.cve.org/About/Overview",
        "https://cve.org/",
    ):
        assert await ask(cve.record, other, routes) is None
    assert [str(r.url) for r in routes.seen] == [RECORD_API]
    assert result.final_url == "https://www.cve.org/CVERecord?id=CVE-2026-0001"
    assert (result.title, result.via) == ("CVE-2026-0001 | CVE", "cve")
    text = result.text
    assert text.startswith(
        "CVE-2026-0001：Frobnicator: use-after-free in packet parser\n"
        "状态 已发布（PUBLISHED） · 分配者 acme · 发布于 2026-01-15 08:00（北京时间）"
    )
    assert f"- CVSS 3.1：9.8 Critical（{CVSS_CNA}） · 来源 acme（CNA）" in text
    assert "- Acme severity rating：Critical · 来源 acme（CNA）" in text
    assert f"- CVSS 3.1：8.1 High（{CVSS_ADP}） · 来源 CISA-ADP" in text
    assert "弱点类型（CWE）：CWE-416 Use After Free" in text
    assert "CISA SSVC 评估（CISA-ADP）：利用情况 已被在野利用 · 可自动化利用 是 · 技术影响 完全" in text
    assert "CISA KEV：已列入“已知被利用漏洞”目录（2026-01-22 加入），https://www.cisa.gov/kev" in text
    assert "描述：\nA use-after-free in the frobnicator\nallows remote code execution." in text
    assert "Ein Use-after-free" not in text
    assert (
        "- Acme Frobnicator（未列出的版本：不受影响）：\n"
        "  - 1.0 至 1.4.2 之前：受影响\n"
        "  - 2.0 至 2.1.*：受影响\n"
        "  - 3.0 及以后：不受影响"
    ) in text
    assert "解决方案：\nUpgrade to 1.4.2 or later." in text
    assert "临时缓解措施：\nDisable the frob-net module." in text
    assert (
        "参考链接（共 2 个）：\n"
        "- https://acme.example/advisory/1（vendor-advisory, government-resource）\n"
        "- https://acme.example/commit/abc"
    ) in text


async def test_cve_caps_affected_versions_and_references() -> None:
    cna = {
        **RECORD["containers"]["cna"],
        "affected": [
            {
                "vendor": "Acme",
                "product": f"Product {p}",
                "versions": [{"version": f"{p}.{v}", "status": "affected"} for v in range(10)],
            }
            for p in range(5)
        ],
        "references": [{"url": f"https://acme.example/ref/{i}"} for i in range(45)],
    }
    text = cve.format_cve({"cveMetadata": RECORD["cveMetadata"], "containers": {"cna": cna}})
    assert "受影响产品（共 5 个产品条目、50 个版本范围；只列出 3 个产品条目的 27 个版本范围）：" in text
    assert "Product 3" not in text
    assert "参考链接（共 45 个，只列出前 30 个）：" in text
    assert "https://acme.example/ref/29\n" in text + "\n"
    assert "https://acme.example/ref/30" not in text


async def test_cve_rejected_record_gives_the_reason() -> None:
    rejected = {
        "cveMetadata": {
            "cveId": "CVE-2026-0001",
            "state": "REJECTED",
            "assignerShortName": "acme",
            "dateRejected": "2026-02-01T00:00:00.000Z",
        },
        "containers": {
            "cna": {
                "rejectedReasons": [{"lang": "en", "value": "This candidate is a duplicate of CVE-2026-0002."}],
                "replacedBy": ["CVE-2026-0002"],
            }
        },
    }
    routes = Routes({RECORD_API: httpx.Response(200, json=rejected)})
    result = await read(cve.record, "https://cve.org/CVERecord?id=CVE-2026-0001", routes)
    assert "状态 已拒绝（REJECTED）" in result.text
    assert "拒绝原因：This candidate is a duplicate of CVE-2026-0002." in result.text
    assert "由以下编号取代：CVE-2026-0002" in result.text


async def test_cve_reserved_id_and_missing_id() -> None:
    missing = httpx.Response(404, json={"error": "CVE_RECORD_DNE"})
    reserved = Routes(
        {
            RECORD_API: missing,
            ID_API: httpx.Response(
                200, json={"cve_id": "CVE-2026-0001", "state": "RESERVED", "owning_cna": "[REDACTED]"}
            ),
        }
    )
    result = await read(cve.record, "https://www.cve.org/CVERecord?id=CVE-2026-0001", reserved)
    assert result.text.startswith("CVE-2026-0001\n状态：已预留（RESERVED）\n")
    assert "REDACTED" not in result.text

    unknown = Routes({RECORD_API: missing, ID_API: httpx.Response(404, json={"error": "CVE_ID_NOT_FOUND"})})
    with pytest.raises(ToolError, match="CVE-2026-0001 不存在"):
        await ask(cve.record, "https://www.cve.org/CVERecord?id=CVE-2026-0001", unknown)


async def test_cve_falls_back_when_the_api_is_down() -> None:
    routes = Routes({RECORD_API: httpx.Response(503, text="Service Unavailable")})
    assert await ask(cve.record, "https://www.cve.org/CVERecord?id=CVE-2026-0001", routes) is None
