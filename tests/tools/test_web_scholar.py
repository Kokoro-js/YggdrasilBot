"""The scholarly paper adapter of ``read_url``: publisher pages behind bot checks read from literature databases."""

import httpx
import pytest

from tests.support.routes import Routes
from tests.support.web import ask, read
from yggdrasil.tools.web.adapters import scholar

DOI = "10.5555/widget.7"


def apis(doi: str) -> tuple[str, str, str, str]:
    """The Crossref, OpenAlex, Semantic Scholar and DOI registry URLs that a read of ``doi`` asks."""
    return (
        f"https://api.crossref.org/works/{doi}",
        f"https://api.openalex.org/works/doi:{doi}",
        f"https://api.semanticscholar.org/graph/v1/paper/DOI:{doi}",
        f"https://doi.org/api/handles/{doi}",
    )


CROSSREF_API, OPENALEX_API, S2_API, HANDLE_API = apis(DOI)
HANDLE = {
    "responseCode": 1,
    "handle": DOI,
    "values": [
        {"index": 100, "type": "HS_ADMIN", "data": {"format": "admin", "value": {"handle": "0.na/10.5555"}}},
        {"index": 1, "type": "URL", "data": {"format": "string", "value": f"https://dl.acm.org/doi/{DOI}"}},
    ],
}
CROSSREF = {
    "status": "ok",
    "message-type": "work",
    "message": {
        "DOI": DOI,
        "title": ["Faster Widgets Through <i>Caching</i>"],
        "container-title": ["Journal of Widget Studies"],
        "publisher": "Example Press",
        "type": "journal-article",
        "published": {"date-parts": [[2026, 2]]},
        "volume": "7",
        "issue": "1",
        "page": "1-12",
        "is-referenced-by-count": 9,
        "author": [
            {"given": "Alice", "family": "Example", "sequence": "first"},
            {"name": "Widget Consortium", "sequence": "additional"},
        ],
        "abstract": (
            "<jats:title>Abstract</jats:title><jats:p>Caching makes <jats:italic>widgets</jats:italic> faster.</jats:p>"
            "<jats:p>We show how &amp; why.</jats:p>"
        ),
    },
}
PUBLISHER_LOCATION = {
    "is_oa": True,
    "landing_page_url": f"https://doi.org/{DOI}",
    "pdf_url": f"https://dl.acm.org/doi/pdf/{DOI}",
    "version": "publishedVersion",
    "source": {"display_name": "Journal of Widget Studies", "host_organization_name": "Example Press"},
}
OPENALEX = {
    "id": "https://openalex.org/W1",
    "doi": f"https://doi.org/{DOI}",
    "title": "Faster Widgets Through Caching",
    "publication_date": "2026-03-02",
    "type": "article",
    "cited_by_count": 12,
    "authorships": [
        {"author": {"display_name": "Alice Example"}, "raw_author_name": "Alice Example"},
        {"author": {"display_name": None}, "raw_author_name": "Bob Example"},
    ],
    "primary_location": PUBLISHER_LOCATION,
    "best_oa_location": PUBLISHER_LOCATION,
    "locations": [
        PUBLISHER_LOCATION,
        {
            "is_oa": True,
            "landing_page_url": "https://repository.example.edu/items/42",
            "pdf_url": "https://repository.example.edu/items/42/paper.pdf",
            "version": "acceptedVersion",
            "source": {"display_name": "Example University Repository"},
        },
        {"is_oa": False, "landing_page_url": "https://pubmed.example.org/1", "pdf_url": None, "source": None},
    ],
    "open_access": {"is_oa": True, "oa_url": f"https://dl.acm.org/doi/pdf/{DOI}"},
    "biblio": {"volume": "7", "issue": "1", "first_page": "1", "last_page": "12"},
    "abstract_inverted_index": {"faster.": [3], "Caching": [0], "makes": [1], "widgets": [2, 5], "Small": [4]},
}
S2 = {
    "paperId": "0f1e",
    "externalIds": {"DOI": DOI, "ArXiv": "2603.01234", "CorpusId": 1},
    "title": "Faster widgets through caching",
    "venue": "J. Widget Stud.",
    "year": 2026,
    "publicationDate": "2026-02-20",
    "citationCount": 30,
    "openAccessPdf": {"url": "https://repository.example.edu/items/42/paper.pdf/", "status": "GREEN"},
    "tldr": {"model": "tldr@v2.0.0", "text": "Caching makes widgets faster."},
    "publicationTypes": ["JournalArticle"],
    "journal": {"name": "Journal of Widget Studies", "volume": "7"},
    "authors": [{"authorId": "1", "name": "A. Example"}, {"authorId": "2", "name": "B. Example"}],
    "abstract": "Caching makes widgets faster, says Semantic Scholar.",
}


@pytest.mark.parametrize(
    ("url", "doi"),
    [
        ("https://dl.acm.org/doi/10.1145/3859372", "10.1145/3859372"),
        ("https://dl.acm.org/doi/epdf/10.1145/3830440.3832304", "10.1145/3830440.3832304"),
        ("https://dl.acm.org/doi/abs/10.1145/857076.857077", "10.1145/857076.857077"),
        ("https://dl.acm.org/doi/fullHtml/10.1145/3313831.3376727", "10.1145/3313831.3376727"),
        ("https://onlinelibrary.wiley.com/doi/pdfdirect/10.1111/jsr.13814/", "10.1111/jsr.13814"),
        (
            "https://onlinelibrary.wiley.com/doi/10.1111/j.1365-2869.2009.00782.x/full",
            "10.1111/j.1365-2869.2009.00782.x",
        ),
        ("https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2019GL085375", "10.1029/2019GL085375"),
        ("https://www.science.org/doi/full/10.1016/S0140-6736(20)30183-5", "10.1016/S0140-6736(20)30183-5"),
        (
            "https://onlinelibrary.wiley.com/doi/abs/10.1002%2F%28SICI%291097-4679%3A1%3B2-B/abstract",
            "10.1002/(SICI)1097-4679:1;2-B",
        ),
        ("https://dl.acm.org/doi/", None),
        ("https://dl.acm.org/doi/10.1145/", None),
        ("https://dl.acm.org/doi/10.12/abc", None),
        ("https://dl.acm.org/doi/proceedings/10.1145/3828523", None),
        ("https://dl.acm.org/journal/tocs", None),
        ("https://www.tandfonline.com/toc/utas20/70/2", None),
        ("https://dl.acm.org/doi/10.1145/" + "a" * 300, None),  # httpx refuses URLs that long
        ("https://dl.acm.org/doi/10.1234/%2e%2e/%2e%2e/foo", None),  # would climb out of the API paths
    ],
)
async def test_paper_reads_the_doi_from_walled_publisher_urls(url: str, doi: str | None) -> None:
    host = httpx.URL(url).host
    assert host in scholar.HOSTS or host.endswith(scholar.HOST_SUFFIX)
    routes = Routes()  # every database answers 404
    assert await ask(scholar.paper, url, routes) is None
    asked = [r.url.path for r in routes.seen if r.url.host == "api.crossref.org"]
    assert asked == ([f"/works/{doi}"] if doi else [])
    assert len(routes.seen) == (4 if doi else 0)


async def test_paper_without_crossref_merges_openalex_and_semantic_scholar() -> None:
    routes = Routes(
        {
            CROSSREF_API: httpx.Response(429),
            OPENALEX_API: httpx.Response(200, json=OPENALEX),
            S2_API: httpx.Response(200, json=S2),
            HANDLE_API: httpx.Response(200, json=HANDLE),
        }
    )
    result = await read(scholar.paper, f"https://dl.acm.org/doi/epdf/{DOI}?casa_token=abc", routes)
    assert {str(r.url.copy_with(query=None)) for r in routes.seen} == {CROSSREF_API, OPENALEX_API, S2_API, HANDLE_API}
    assert (result.final_url, result.via) == (f"https://dl.acm.org/doi/epdf/{DOI}", "scholar")
    assert result.title == "Faster Widgets Through Caching"  # OpenAlex before Semantic Scholar
    text = result.text
    assert text.startswith(
        "作者：Alice Example、Bob Example\n"
        "出处：Journal of Widget Studies，第 7 卷，第 1 期，页码 1-12\n"
        "论文 · 发表于 2026-03-02 · 出版商 Example Press · 开放获取\n"
        f"DOI：https://doi.org/{DOI} · 被引用 30 次（Semantic Scholar 统计）\n"
    )
    assert "摘要：\nCaching makes widgets faster. Small widgets\n" in text  # rebuilt from the inverted index
    assert "一句话总结（Semantic Scholar 用 AI 自动生成，不是作者写的）：Caching makes widgets faster." in text
    links = text.split("可以读全文的地方（3 个）：\n", 1)[1].split("\n\n", 1)[0].splitlines()
    assert links == [
        "- https://arxiv.org/abs/2603.01234（arXiv 预印本）",
        "- https://repository.example.edu/items/42/paper.pdf（Example University Repository · 录用稿 · PDF）",
        "- https://repository.example.edu/items/42（Example University Repository · 录用稿）",
    ]  # not the publisher's own PDF or the DOI: they lead back to the bot check
    assert text.endswith(
        "以上信息来自论文数据库 OpenAlex、Semantic Scholar；要读全文，可以用 read_url 打开上面列出的链接之一。）"
    )


async def test_paper_prefers_crossref_and_ignores_answers_for_another_doi() -> None:
    other = {**OPENALEX, "doi": "https://doi.org/10.5555/other.8", "title": "An Unrelated Paper"}
    # DOIs are case-insensitive: the databases' lower-case DOI is the page's upper-case one.
    crossref_api, openalex_api, s2_api, handle_api = apis(DOI.upper())
    routes = Routes(
        {
            crossref_api: httpx.Response(200, json=CROSSREF),
            openalex_api: httpx.Response(200, json=other),
            s2_api: httpx.Response(404, json={"error": "Paper not found"}),
            handle_api: httpx.Response(200, json=HANDLE),
        }
    )
    result = await read(scholar.paper, f"https://onlinelibrary.wiley.com/doi/full/{DOI.upper()}", routes)
    assert result.title == "Faster Widgets Through Caching"  # markup stripped
    assert "Unrelated" not in result.text
    assert result.text.startswith(
        "作者：Alice Example、Widget Consortium\n"
        "出处：Journal of Widget Studies，第 7 卷，第 1 期，页码 1-12\n"
        "期刊论文 · 发表于 2026-02 · 出版商 Example Press\n"
        f"DOI：https://doi.org/{DOI.upper()} · 被引用 9 次（Crossref 统计）\n"
        "\n"
        "摘要：\n"
        "Caching makes widgets faster.\n\nWe show how & why.\n"
    )
    assert result.text.endswith("以上信息来自论文数据库 Crossref；没有找到能读取的全文副本，只能知道摘要。）")


async def test_paper_falls_back_when_no_database_has_the_doi() -> None:
    # OpenAlex and Semantic Scholar file a paper under a placeholder DOI that the DOI registry does not know.
    placeholder = {
        CROSSREF_API: httpx.Response(404, text="Resource not found."),
        OPENALEX_API: httpx.Response(200, json=OPENALEX),
        S2_API: httpx.Response(200, json=S2),
        HANDLE_API: httpx.Response(404, json={"responseCode": 100, "handle": DOI}),
    }

    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    down = {
        CROSSREF_API: httpx.Response(429),
        OPENALEX_API: timeout,
        S2_API: httpx.Response(404, json={"error": "Paper not found"}),
        HANDLE_API: httpx.Response(200, json=HANDLE),
    }
    for answers in (placeholder, down):
        assert await ask(scholar.paper, f"https://dl.acm.org/doi/{DOI}", Routes(answers)) is None


def test_paper_with_hundreds_of_authors_stays_short() -> None:
    authors = [{"given": f"Author{i}", "family": "Example"} for i in range(1, 301)]
    crossref = {"message": {**CROSSREF["message"], "author": authors}}
    text = scholar.format_paper(DOI, crossref, None, None)
    first_line = text.splitlines()[0]
    assert first_line.startswith("作者：Author1 Example、Author2 Example、")
    assert first_line.endswith("Author20 Example 等 300 人")


def test_paper_shows_both_abstracts_when_the_sources_differ() -> None:
    # Science deposited an editors' summary with Crossref (pretty-printed XML); OpenAlex has the paper's abstract.
    summary = (
        "<jats:title>Widgets, faster</jats:title><jats:p>\n  Editors explain why the\n"
        "  <jats:italic>cache</jats:italic>\n  , not the CPU, matters.\n</jats:p>"
    )
    crossref = {"message": {**CROSSREF["message"], "abstract": summary}}
    words = "We measure cache hit rates in detail.".split()
    openalex = {**OPENALEX, "abstract_inverted_index": {word: [i] for i, word in enumerate(words)}}
    text = scholar.format_paper(DOI, crossref, openalex, None)
    assert "摘要：\nWidgets, faster\n\nEditors explain why the cache, not the CPU, matters.\n" in text
    assert "OpenAlex 收录的另一份摘要（与上面的不同）：\nWe measure cache hit rates in detail.\n" in text


def test_paper_skips_a_link_with_a_lone_surrogate() -> None:
    location = {"is_oa": True, "landing_page_url": "https://repository.example.edu/\ud800"}
    openalex = {**OPENALEX, "best_oa_location": None, "locations": [location]}
    assert "repository.example.edu" not in scholar.format_paper(DOI, None, openalex, None)


async def test_doi_link_goes_to_arxiv_or_the_publisher_or_falls_back() -> None:
    routes = Routes(
        {
            "https://doi.org/api/handles/10.1145/3859372": httpx.Response(
                200,
                json={
                    "responseCode": 1,
                    "handle": "10.1145/3859372",
                    "values": [{"type": "URL", "data": {"value": "https://dl.acm.org/doi/10.1145/3859372"}}],
                },
            ),
            "https://doi.org/api/handles/10.1145/0000000.0000000": httpx.Response(
                404, json={"responseCode": 100, "handle": "10.1145/0000000.0000000"}
            ),
        }
    )
    async with routes.client() as client:
        assert (
            await scholar.doi_link(client, httpx.URL("https://doi.org/10.48550/ARXIV.2610.14776"))
            == "https://arxiv.org/abs/2610.14776"
        )
        assert routes.seen == []  # arXiv DOIs need no lookup
        publisher = await scholar.doi_link(client, httpx.URL("https://dx.doi.org/10.1145%2F3859372"))
        assert publisher == "https://dl.acm.org/doi/10.1145/3859372"
        assert await scholar.doi_link(client, httpx.URL("https://doi.org/10.1145/0000000.0000000")) is None
        for other in (
            "https://doi.org/",
            "https://doi.org/api/handles/10.1145/3859372",
            "https://doi.org/10.1234/%2e%2e/%2e%2e/foo",
        ):
            assert await scholar.doi_link(client, httpx.URL(other)) is None
    assert len(routes.seen) == 2
