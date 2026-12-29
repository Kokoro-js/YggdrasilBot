"""Scholarly papers behind publisher bot checks: metadata, abstract and open copies from literature databases."""

import asyncio
import html
import re
from dataclasses import dataclass, field

import httpx

from yggdrasil.core.errors import ToolError
from yggdrasil.core.log import LOGGER
from yggdrasil.tools.shapes import as_dict, as_list
from yggdrasil.tools.web.adapters.common import API_HEADERS, optional_json
from yggdrasil.tools.web.model import AdapterResult, Extracted

# Checked from the production network on 2026-11-28: each answers the plain tier with Cloudflare's 403 challenge on a
# /doi/ URL. www.annualreviews.org has the same URL shape but reads, so it is left out.
HOSTS = frozenset(
    (
        "dl.acm.org",
        "onlinelibrary.wiley.com",
        "www.science.org",
        "science.org",
        "www.tandfonline.com",
        "tandfonline.com",
        "journals.sagepub.com",
        "www.pnas.org",
        "pnas.org",
        "pubs.acs.org",
        "royalsocietypublishing.org",
        "www.nejm.org",
        "nejm.org",
        "epubs.siam.org",
        "journals.asm.org",
        "www.ahajournals.org",
        "www.journals.uchicago.edu",
        "pubsonline.informs.org",
        "ascelibrary.org",
        "www.worldscientific.com",
        "www.liebertpub.com",
        "journals.physiology.org",
        "ajp.psychiatryonline.org",
    )
)
HOST_SUFFIX = ".onlinelibrary.wiley.com"  # society journals, such as agupubs.onlinelibrary.wiley.com

# A DOI; its suffix is taken as short as the rest of a pattern allows, so that a trailing kind or slash stays out.
_DOI = r"10\.\d{4,9}/[A-Za-z0-9._\-();:][A-Za-z0-9/._\-();:]*?"
_MAX_DOI = 255
# Article pages of Atypon publishers: /doi/[kind/]<doi>[/kind].
_DOI_PATH_RE = re.compile(
    r"^/doi/(?:(?:abs|full|pdf|epdf|pdfdirect|fullHtml|book|suppl|reader)/)?"
    rf"({_DOI})(?:/(?:full|abstract|pdf|epdf))?/?\Z",
    re.IGNORECASE,
)
_DOI_LINK_RE = re.compile(rf"^/({_DOI})/?\Z", re.IGNORECASE)
_ARXIV_DOI_RE = re.compile(r"10\.48550/arxiv\.(.+)", re.IGNORECASE)
_DOI_HOSTS = frozenset(("doi.org", "dx.doi.org", "www.doi.org"))
_HANDLE_API = "https://doi.org/api/handles"
_S2_FIELDS = (
    "title,abstract,authors,venue,year,publicationDate,externalIds,openAccessPdf,tldr,citationCount,"
    "publicationTypes,journal"
)
_MAX_AUTHORS = 20
_MAX_LINKS = 8
_MAX_ABSTRACT = 6000
_TAG_RE = re.compile(r"<[^<>]*>")
_SPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"\w+")
_RAN_ON = frozenset(",.;:!?)]")
_BLOCK_END_RE = re.compile(r"</(?:jats:)?(?:p|title|sec)>", re.IGNORECASE)
# Work types of Crossref, OpenAlex and Semantic Scholar (lower case); others are shown as they are.
_KINDS = {
    "journal-article": "期刊论文",
    "journalarticle": "期刊论文",
    "proceedings-article": "会议论文",
    "conference-paper": "会议论文",
    "conference": "会议论文",
    "article": "论文",
    "review": "综述",
    "preprint": "预印本",
    "posted-content": "预印本",
    "book-chapter": "书籍章节",
    "booksection": "书籍章节",
    "book": "书籍",
    "dissertation": "学位论文",
    "dataset": "数据集",
    "report": "报告",
    "editorial": "社论",
}
_VERSIONS = {"publishedVersion": "正式发表版", "acceptedVersion": "录用稿", "submittedVersion": "预印本"}


@dataclass(slots=True)
class _Record:
    """What one database says about the paper; empty fields are unknown."""

    source: str
    title: str = ""
    authors: list[str] = field(default_factory=list)
    venue: str = ""
    volume: str = ""
    issue: str = ""
    pages: str = ""
    date: str = ""
    kind: str = ""
    publisher: str = ""
    citations: int | None = None
    abstract: str = ""
    tldr: str = ""
    arxiv: str = ""
    links: list[tuple[str, str]] = field(default_factory=list)
    """Open copies: (URL, what it is)."""
    open_access: bool = False
    retracted: bool = False


async def paper(client: httpx.AsyncClient, url: httpx.URL) -> AdapterResult:
    """A paper on a publisher site behind a bot check (ACM, Wiley, Science and the other Atypon sites): metadata,
    abstract and open copies from Crossref, OpenAlex and Semantic Scholar."""
    if (doi := _doi_in(_DOI_PATH_RE, url.path)) is None:
        return None
    s2_api = f"https://api.semanticscholar.org/graph/v1/paper/DOI:{doi}?fields={_S2_FIELDS}"
    crossref, openalex, s2, registered = await asyncio.gather(
        optional_json(client.get(f"https://api.crossref.org/works/{doi}", headers=API_HEADERS), "crossref api"),
        optional_json(client.get(f"https://api.openalex.org/works/doi:{doi}", headers=API_HEADERS), "openalex api"),
        optional_json(client.get(s2_api, headers=API_HEADERS), "semantic scholar api"),
        _registered(client, doi),
    )
    if not registered:
        return None  # OpenAlex and Semantic Scholar file papers under placeholder DOIs that do not exist
    title = next((r.title for r in _records(doi, crossref, openalex, s2) if r.title), "")
    if not title:
        return None  # no database has the paper
    text = format_paper(doi, crossref, openalex, s2)
    return Extracted(str(url.copy_with(query=None)), title, text, "scholar")


async def doi_link(client: httpx.AsyncClient, url: httpx.URL) -> AdapterResult:
    """A doi.org link: the URL the DOI registry has for it, so that the read restarts at the publisher's own page
    (:func:`paper` for the walled publishers); arXiv DOIs go straight to arXiv."""
    if (doi := _doi_in(_DOI_LINK_RE, url.path)) is None:
        return None
    if arxiv := _ARXIV_DOI_RE.fullmatch(doi):
        return f"https://arxiv.org/abs/{arxiv.group(1)}"
    record = await optional_json(client.get(f"{_HANDLE_API}/{doi}", headers=API_HEADERS), "doi handle api")
    for value in as_list(as_dict(record).get("values")):
        if isinstance(value, dict) and value.get("type") == "URL":
            target = _text(as_dict(value.get("data")).get("value"))
            if target.startswith(("https://", "http://")):
                return target
    return None


def _doi_in(pattern: re.Pattern[str], path: str) -> str | None:
    """The DOI that ``pattern`` finds in ``path``; ``None`` for an overlong one (httpx refuses the API URLs) or one with
    a ``.`` or ``..`` segment (it would climb out of the API paths it is put in)."""
    match = pattern.match(path)
    if match is None or len(doi := match.group(1)) > _MAX_DOI:
        return None
    return None if any(part in (".", "..") for part in doi.split("/")) else doi


def _walled(host: str) -> bool:
    return host in HOSTS or host.endswith(HOST_SUFFIX)


async def _registered(client: httpx.AsyncClient, doi: str) -> bool:
    """``False`` only when the DOI registry says for certain that ``doi`` does not exist."""
    try:
        resp = await client.get(f"{_HANDLE_API}/{doi}", headers=API_HEADERS)
    except (httpx.HTTPError, ToolError) as exc:
        LOGGER.warning("doi handle api failed: {!r}", exc)
        return True
    return resp.status_code != 404


def format_paper(doi: str, crossref: object, openalex: object, s2: object) -> str:
    """Authors, venue and date, the abstract, then where the full text can be read, from the answers of Crossref
    (``/works/<doi>``), OpenAlex and Semantic Scholar (each ``None`` when it failed). Answers for another DOI are
    ignored; links to the walled publishers and to the DOI itself are left out. Empty when no database has the
    paper."""
    records = _records(doi, crossref, openalex, s2)
    if not records:
        return ""
    lines = []
    if authors := next((r.authors for r in records if r.authors), []):
        more = f" 等 {len(authors)} 人" if len(authors) > _MAX_AUTHORS else ""
        lines.append("作者：" + "、".join(authors[:_MAX_AUTHORS]) + more)
    if venue := next((r for r in records if r.venue), None):
        where = [venue.venue]
        where += [f"第 {venue.volume} 卷"] if venue.volume else []
        where += [f"第 {venue.issue} 期"] if venue.issue else []
        where += [f"页码 {venue.pages}"] if venue.pages else []
        lines.append("出处：" + "，".join(where))
    facts = [kind] if (kind := next((r.kind for r in records if r.kind), "")) else []
    if date := next((r.date for r in records if r.date), ""):
        facts.append(f"发表于 {date}")
    if publisher := next((r.publisher for r in records if r.publisher), ""):
        facts.append(f"出版商 {publisher}")
    if any(r.open_access for r in records):
        facts.append("开放获取")
    if facts:
        lines.append(" · ".join(facts))
    ids = [f"DOI：https://doi.org/{doi}"]
    if counts := [(r.citations, r.source) for r in records if r.citations is not None]:
        count, source = max(counts)
        ids.append(f"被引用 {count} 次（{source} 统计）")
    lines.append(" · ".join(ids))
    if any(r.retracted for r in records):
        lines.append("注意：这篇论文已被撤稿")
    abstracts = [r for r in records if r.abstract]
    if abstracts:
        lines += ["", "摘要：", _capped(abstracts[0].abstract)]
        # Science deposited its editors' summaries with Crossref; OpenAlex has the paper's own abstract.
        if other := next((r for r in abstracts[1:] if not _same_words(r.abstract, abstracts[0].abstract)), None):
            lines += ["", f"{other.source} 收录的另一份摘要（与上面的不同）：", _capped(other.abstract)]
    if tldr := next((r.tldr for r in records if r.tldr), ""):
        lines += ["", f"一句话总结（Semantic Scholar 用 AI 自动生成，不是作者写的）：{tldr}"]
    links = _readable_links(doi, records)
    if links:
        shown = f"共 {len(links)} 个，只列出前 {_MAX_LINKS} 个" if len(links) > _MAX_LINKS else f"{len(links)} 个"
        lines += ["", f"可以读全文的地方（{shown}）："]
        lines += [f"- {link}（{what}）" if what else f"- {link}" for link, what in links[:_MAX_LINKS]]
        tail = "要读全文，可以用 read_url 打开上面列出的链接之一"
    elif abstracts:
        tail = "没有找到能读取的全文副本，只能知道摘要"
    else:
        tail = "没有找到摘要和能读取的全文副本，只能知道以上信息"
    used = "、".join(r.source for r in records)
    lines += ["", f"（出版商网页有人机验证，无法直接读取；以上信息来自论文数据库 {used}；{tail}。）"]
    return "\n".join(lines)


def _records(doi: str, crossref: object, openalex: object, s2: object) -> list[_Record]:
    """What each database that has ``doi`` says about it, Crossref (the publisher's own deposit) first."""
    work = as_dict(as_dict(crossref).get("message"))
    records = []
    if _same_doi(work.get("DOI"), doi):
        records.append(_crossref_record(work))
    if isinstance(openalex, dict) and _same_doi(openalex.get("doi"), doi):
        records.append(_openalex_record(openalex))
    if isinstance(s2, dict) and _same_doi(as_dict(s2.get("externalIds")).get("DOI"), doi):
        records.append(_s2_record(s2))
    return records


def _same_doi(value: object, doi: str) -> bool:
    return isinstance(value, str) and value.lower().removeprefix("https://doi.org/") == doi.lower()


def _crossref_record(work: dict) -> _Record:
    authors = []
    for author in as_list(work.get("author")):
        if isinstance(author, dict):
            given, family = _text(author.get("given")), _text(author.get("family"))
            if name := _text(author.get("name")) or " ".join(part for part in (given, family) if part):
                authors.append(name)
    kind = _text(work.get("type"))
    count = work.get("is-referenced-by-count")
    return _Record(
        "Crossref",
        title=_plain(_first_text(work.get("title"))),
        authors=authors,
        venue=_plain(_first_text(work.get("container-title"))),
        volume=_text(work.get("volume")),
        issue=_text(work.get("issue")),
        pages=_text(work.get("page")),
        date=_crossref_date(work),
        kind=_KINDS.get(kind.lower(), kind),
        publisher=_text(work.get("publisher")),
        citations=count if isinstance(count, int) else None,
        abstract=_jats_text(_text(work.get("abstract"))),
    )


def _crossref_date(work: dict) -> str:
    """``2003-06-01`` / ``2003-06`` / ``2003`` from Crossref's date parts."""
    for key in ("published", "issued"):
        parts = as_dict(work.get(key)).get("date-parts")
        first = parts[0] if isinstance(parts, list) and parts and isinstance(parts[0], list) else []
        numbers: list[int] = []
        for part in first[:3]:
            if not isinstance(part, int):
                break
            numbers.append(part)
        if numbers:
            return "-".join([f"{numbers[0]:04d}", *(f"{n:02d}" for n in numbers[1:])])
    return ""


def _openalex_record(work: dict) -> _Record:
    primary = as_dict(work.get("primary_location"))
    source = as_dict(primary.get("source"))
    biblio = as_dict(work.get("biblio"))
    authors = []
    for authorship in as_list(work.get("authorships")):
        if isinstance(authorship, dict):
            name = _text(as_dict(authorship.get("author")).get("display_name"))
            if name := name or _text(authorship.get("raw_author_name")):
                authors.append(name)
    kind = _text(work.get("type"))
    count = work.get("cited_by_count")
    pages = (_text(biblio.get("first_page")), _text(biblio.get("last_page")))
    return _Record(
        "OpenAlex",
        title=_plain(_text(work.get("title")) or _text(work.get("display_name"))),
        authors=authors,
        venue=_text(source.get("display_name")) or _text(primary.get("raw_source_name")),
        volume=_text(biblio.get("volume")),
        issue=_text(biblio.get("issue")),
        pages="-".join(dict.fromkeys(page for page in pages if page)),
        date=_text(work.get("publication_date"))[:10],
        kind=_KINDS.get(kind.lower(), kind),
        publisher=_text(source.get("host_organization_name")),
        citations=count if isinstance(count, int) else None,
        abstract=_inverted_text(work.get("abstract_inverted_index")),
        links=_openalex_links(work),
        open_access=as_dict(work.get("open_access")).get("is_oa") is True,
        retracted=work.get("is_retracted") is True,
    )


def _openalex_links(work: dict) -> list[tuple[str, str]]:
    """The best open location first, then the other open ones, then OpenAlex's pick of an open URL."""
    located = [
        work.get("best_oa_location"),
        *(loc for loc in as_list(work.get("locations")) if as_dict(loc).get("is_oa")),
    ]
    links = []
    for location in located:
        if not isinstance(location, dict):
            continue
        name = _text(as_dict(location.get("source")).get("display_name"))
        what = " · ".join(part for part in (name, _VERSIONS.get(_text(location.get("version")), "")) if part)
        if pdf := _text(location.get("pdf_url")):
            links.append((pdf, f"{what} · PDF" if what else "PDF"))
        if landing := _text(location.get("landing_page_url")):
            links.append((landing, what))
    if oa_url := _text(as_dict(work.get("open_access")).get("oa_url")):
        links.append((oa_url, ""))
    return links


def _inverted_text(index: object) -> str:
    """An OpenAlex abstract (``{word: [positions]}``) as text."""
    if not isinstance(index, dict):
        return ""
    placed = [
        (position, word)
        for word, positions in index.items()
        if isinstance(word, str) and isinstance(positions, list)
        for position in positions
        if isinstance(position, int)
    ]
    placed.sort()
    return " ".join(word for _, word in placed).strip()


def _s2_record(data: dict) -> _Record:
    journal = as_dict(data.get("journal"))
    authors = [name for a in as_list(data.get("authors")) if (name := _text(as_dict(a).get("name")))]
    kinds = [_KINDS.get(kind.lower(), kind) for kind in as_list(data.get("publicationTypes")) if isinstance(kind, str)]
    year = data.get("year")
    count = data.get("citationCount")
    pdf = _text(as_dict(data.get("openAccessPdf")).get("url"))
    return _Record(
        "Semantic Scholar",
        title=_text(data.get("title")),
        authors=authors,
        venue=_text(data.get("venue")) or _text(journal.get("name")),
        volume=_text(journal.get("volume")),
        pages=_text(journal.get("pages")),
        date=_text(data.get("publicationDate"))[:10] or (str(year) if isinstance(year, int) else ""),
        kind="、".join(dict.fromkeys(kinds)),
        citations=count if isinstance(count, int) else None,
        abstract=_text(data.get("abstract")),
        tldr=_text(as_dict(data.get("tldr")).get("text")),
        arxiv=_text(as_dict(data.get("externalIds")).get("ArXiv")),
        links=[(pdf, "Semantic Scholar 找到的开放 PDF")] if pdf else [],
        open_access=bool(pdf),
    )


def _readable_links(doi: str, records: list[_Record]) -> list[tuple[str, str]]:
    """Open copies, arXiv first, without duplicates, the walled publishers' pages or the DOI itself (they lead back
    here or to a bot check)."""
    candidates = [(f"https://arxiv.org/abs/{r.arxiv}", "arXiv 预印本") for r in records if r.arxiv]
    candidates += [link for r in records for link in r.links]
    seen: set[tuple[str, str, str]] = set()
    links = []
    for link, what in candidates:
        try:
            parsed = httpx.URL(link)
        except (httpx.InvalidURL, UnicodeError):  # malformed, or a lone surrogate
            continue
        host = parsed.host.lower()
        if parsed.scheme not in ("http", "https") or not host or _walled(host):
            continue
        if host in _DOI_HOSTS and parsed.path.strip("/").lower() == doi.lower():
            continue
        if (same := _DOI_PATH_RE.match(parsed.path)) is not None and same.group(1).lower() == doi.lower():
            continue
        key = (host.removeprefix("www."), parsed.path.rstrip("/"), parsed.query.decode())
        if key not in seen:
            seen.add(key)
            links.append((link, what))
    return links


def _jats_text(abstract: str) -> str:
    """The paragraphs of a JATS (or HTML) abstract, without its "Abstract" heading."""
    paragraphs = [text for chunk in _BLOCK_END_RE.split(abstract) if (text := _plain(chunk))]
    if paragraphs and paragraphs[0].lower() in ("abstract", "summary"):
        paragraphs = paragraphs[1:]
    return "\n\n".join(paragraphs)


def _capped(abstract: str) -> str:
    if len(abstract) <= _MAX_ABSTRACT:
        return abstract
    return abstract[:_MAX_ABSTRACT] + f"……（摘要过长，只显示前 {_MAX_ABSTRACT} 个字符）"


def _same_words(one: str, other: str) -> bool:
    """Whether two abstracts are one text in different dress (markup, headings, truncation, Unicode variants)."""
    words, others = set(_WORD_RE.findall(one.lower())), set(_WORD_RE.findall(other.lower()))
    return len(words & others) >= 0.6 * min(len(words), len(others))


def _plain(markup: str) -> str:
    """Text with its inline markup (HTML, JATS, MathML) removed and whitespace collapsed."""
    return _SPACE_RE.sub(_space, html.unescape(_TAG_RE.sub("", markup))).strip()


def _space(match: re.Match[str]) -> str:
    """One space for a run of whitespace; none for the line breaks Crossref's pretty-printed XML puts around inline
    markup, where the next character shows that the text ran on (``<i>p</i>\\n   -Values``, ``et al.</i>\\n   ,``)."""
    text, start, end = match.string, match.start(), match.end()
    if "\n" not in match.group():
        return " "
    after = text[end : end + 2]
    if after[:1] in _RAN_ON or (after[:1] == "-" and after[1:].isalpha()):
        return ""
    return "" if start > 0 and text[start - 1] in "([" else " "


def _first_text(value: object) -> str:
    """A string, or the first string of a list (Crossref keeps titles in lists)."""
    if isinstance(value, list):
        value = next((item for item in value if isinstance(item, str)), "")
    return _text(value)


def _text(value: object) -> str:
    if isinstance(value, bool):
        return ""
    if isinstance(value, int):
        return str(value)
    return value.strip() if isinstance(value, str) else ""
