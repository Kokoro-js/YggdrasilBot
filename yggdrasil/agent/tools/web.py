"""Web and X tools: ``read_url``, ``read_x``, ``search_x``, ``web_search``."""

from dataclasses import replace
from typing import Literal
from urllib.parse import urlsplit

from pydantic_ai import RunContext, ToolDefinition

from yggdrasil.agent.deps import Deps
from yggdrasil.agent.tools.base import chat_tool, resolve_ref
from yggdrasil.config import APP_CONFIG
from yggdrasil.tools.errors import ToolError
from yggdrasil.transcript.schema import Hit, HitsDisplay, PageDisplay


@chat_tool("read_url")
async def read_url(ctx: RunContext[Deps], url_or_handle: str, page: int = 1, browser: bool = False) -> str:
    """读取网页正文（支持分页）。参数可以是 URL、url#N / card#N 句柄，或聊天记录里的消息编号 #N（那条消息里的链接）。
    普通读取遇到验证页会自动换浏览器；读到的仍是验证页、空壳或缺了要靠 JavaScript 加载的内容时，用 browser=true
    直接让真浏览器打开（会跑 JavaScript，慢几秒）。网页里的图片注册成 img#N（附说明），可用 view_image 看，
    也能作 generate_image 的参考图。"""
    from yggdrasil.runtime import snapshot
    from yggdrasil.tools.remote_fetch import remote_fetcher
    from yggdrasil.tools.web import read_url as _read
    from yggdrasil.tools.web.model import ImageLink

    url = url_or_handle
    if "#" in url_or_handle and not url_or_handle.startswith("http"):
        h = await resolve_ref(ctx, url_or_handle, "url", "card")
        url = h.data.get("url") or ""
        if not url:
            raise ToolError("这个卡片没有链接")
    cfg = ctx.deps.settings.tools
    try:
        res = await _read(
            url,
            max_chars=cfg.read_url_max_chars,
            page=page,
            browser_url=APP_CONFIG.browser_url if cfg.browser_fallback else None,
            remote=remote_fetcher(snapshot().search_providers) if cfg.remote_fetch else None,
            browser=browser,
        )
    except ImageLink as e:
        key = ctx.deps.handles.add("image", {"url": e.url, "source": "web"})
        return f"这是图片链接，不是网页：已注册为 {key}，用 view_image({key}) 查看。"
    page_info = PageDisplay(
        url=url, final_url=res.final_url, title=res.title, via=res.via, page=res.page, pages=res.pages
    )
    ctx.deps.notes.show(ctx.tool_call_id, page_info)
    more = _pages_note(res.page, res.pages, capped=res.truncated)
    images = _image_handles(ctx, res.images, "web", res.final_url, res.image_labels)
    return f"标题：{res.title}\n地址：{res.final_url}{more}\n\n{res.text}{images}"


def _image_handles(
    ctx: RunContext[Deps], urls: list[str], source: str, page_url: str, labels: list[str] | None = None
) -> str:
    """Register third-party image URLs as img#N handles; the line to append. Each handle keeps the site of the page
    that showed the image, for the download's ``Referer``. 图 N is the numbering in the text (X posts); a generic
    page's pictures carry a label instead (alt text, size)."""
    referer = _origin(page_url)
    data = {"source": source} | ({"referer": referer} if referer else {})
    keys = [ctx.deps.handles.add("image", {"url": url, **data}) for url in urls]
    labels = labels or []
    shown = "、".join(
        f"图 {i} = {key}" + (f"（{labels[i - 1]}）" if i <= len(labels) and labels[i - 1] else "")
        for i, key in enumerate(keys, 1)
        if key
    )
    return f"\n\n图片句柄（用 view_image 查看，也能作 generate_image 的参考图）：{shown}" if shown else ""


def _origin(page_url: str) -> str | None:
    """``https://host/`` of a page: what a browser sends as ``Referer`` for an image on another site."""
    parts = urlsplit(page_url)
    return f"{parts.scheme}://{parts.netloc}/" if parts.scheme in ("http", "https") and parts.netloc else None


def _pages_note(page: int, pages: int, *, capped: bool) -> str:
    """Where the model is in the text. A one-page text says so: otherwise models ask for a page 2 that is not there."""
    if pages > 1:
        return f"（第 {page}/{pages} 页，可用 page 参数翻页）"
    return "" if capped else "（只有这一页，没有第 2 页）"


@chat_tool("read_x")
async def read_x(ctx: RunContext[Deps], url_or_id: str, page: int = 1) -> str:
    """读 X（推特）上的一条帖子：作者、时间、互动数、全文（含长推和文章）、引用的帖子、投票、社区笔记，以及同一对话里的
    其他帖子；图片注册成 img#N，用 view_image 看。参数是帖子链接（x.com、twitter.com 等）、帖子 id、
    url#N / card#N 句柄，或聊天记录里的消息编号 #N（那条消息里的链接）。"""
    from yggdrasil.runtime import snapshot
    from yggdrasil.tools import x
    from yggdrasil.tools.web import paginate

    ref = url_or_id.strip()
    if "#" in ref and not ref.startswith("http"):
        ref = str((await resolve_ref(ctx, ref, "url", "card")).data.get("url") or "")
    pid = x.post_id(ref)
    if pid is None:
        raise ToolError("这不是 X 帖子的链接或 id")
    post = await x.read_post(pid, x.provider(snapshot().search_providers))
    pages = paginate(x.format_post(post), ctx.deps.settings.tools.read_url_max_chars)
    if not 1 <= page <= len(pages):
        raise ToolError(f"页码超出范围，共 {len(pages)} 页")
    title = f"{x.who(post)} 在 X 上的帖子"
    ctx.deps.notes.show(
        ctx.tool_call_id,
        PageDisplay(url=ref, final_url=post.url, title=title, via=post.via, page=page, pages=len(pages)),
    )
    more = _pages_note(page, len(pages), capped=False)
    images = _image_handles(ctx, [m.url for m in post.images()], "x", post.url) if page == 1 else ""
    return f"标题：{title}\n地址：{post.url}{more}\n\n{pages[page - 1]}{images}"


@chat_tool("search_x")
async def search_x(
    ctx: RunContext[Deps], query: str, kind: Literal["news", "posts"] = "news", hours: int | None = None
) -> str:
    """搜 X（推特）上的最新动态和讨论：Grok 在 X 上搜索后用中文总结，附上引用的帖子链接。很慢（常要 20–40 秒），
    只在确实需要 X 上的内容时用，普通资料用 web_search。query 直接写想问的问题
    （“某某最近说了什么”“XX 发布了吗，大家怎么评价”）。hours 是往前看几小时（最多 720，不填用工具默认配置）。
    Grok 不可用时改用 X API：kind="news"（默认）是 X 整理的新闻摘要，
    kind="posts" 是最近 7 天按相关度排的原帖（最多 10 条）。要看帖子全文、图片或评论上下文，再用 read_x。"""
    from yggdrasil.core.log import LOGGER
    from yggdrasil.runtime import snapshot
    from yggdrasil.tools import grok, x
    from yggdrasil.tools.search import reserve_quota

    query = query.strip()
    if not query:
        raise ToolError("搜索关键词不能为空")
    lookback = ctx.deps.settings.tools.search_x_default_hours if hours is None else hours
    providers = snapshot().search_providers
    api = x.provider(providers)
    if (g := grok.provider(providers)) is not None:
        try:
            if not await reserve_quota(g):
                raise ToolError("Grok 本月额度已用完")
            answer = await grok.x_search(g, query, hours=lookback)
        except ToolError as e:
            if api is None:
                raise
            LOGGER.warning("grok x_search failed, falling back to the X API: {}", e)
        else:
            hits = [Hit(title="Grok 总结", snippet=answer.text)] + [Hit(title=u, url=u) for u in answer.citations]
            ctx.deps.notes.show(ctx.tool_call_id, HitsDisplay(query=query, hits=hits))
            return grok.format_answer(answer)
    if api is None:
        raise ToolError("没有配置 Grok 或 X API（控制台 → 搜索源 → 添加 Grok 或 X API 类型）")
    if kind == "news":
        n = ctx.deps.settings.tools.search_results
        stories = await x.search_news(api, query, hours=lookback, n=n, reserve=reserve_quota)
        if not stories:
            return "X 上没有相关的新闻"
        hits = [
            Hit(title=s.name, url=f"https://x.com/i/status/{s.post_ids[0]}" if s.post_ids else "", snippet=s.summary)
            for s in stories
        ]
        ctx.deps.notes.show(ctx.tool_call_id, HitsDisplay(query=query, hits=hits))
        return x.format_news(stories)
    posts = await x.search_posts(api, query, hours=lookback, reserve=reserve_quota)
    if not posts:
        return "X 上没有相关的帖子"
    hits = [Hit(title=x.who(p), url=p.url, snippet=p.text) for p in posts]
    ctx.deps.notes.show(ctx.tool_call_id, HitsDisplay(query=query, hits=hits))
    return x.format_posts(posts)


async def prepare_web_search(_ctx: RunContext[Deps], definition: ToolDefinition) -> ToolDefinition:
    """Expose ``engine`` with a dynamic enum and per-source guidance when 2+ web search providers are enabled."""
    from yggdrasil.runtime import snapshot
    from yggdrasil.tools.search import web_search_engines

    engines = web_search_engines(snapshot().search_providers)
    schema = dict(definition.parameters_json_schema)
    props = dict(schema.get("properties") or {})
    if len(engines) <= 1:
        props.pop("engine", None)
        schema["properties"] = props
        if "required" in schema:
            schema["required"] = [k for k in schema["required"] if k != "engine"]
        return replace(definition, parameters_json_schema=schema)

    labels = [label for label, _, _ in engines]
    props["engine"] = {
        "anyOf": [{"enum": labels, "type": "string"}, {"type": "null"}],
        "default": None,
        "description": "可选：优先使用的搜索源；不填按默认优先级，不可用或无结果时自动回退其他源。",
    }
    schema["properties"] = props
    lines = [
        "当前可用搜索源（不填默认按优先级，失败或无结果时自动回退其他源）：",
        *(f"- {label}{'（默认）' if i == 0 else ''}：{hint}" for i, (label, _, hint) in enumerate(engines)),
        "按「内容所在生态」和「检索形态」选择 engine，不要简单按中英文一刀切；"
        "不确定覆盖面或需要交叉核实时，可在同一轮用不同 engine 并发搜索。",
    ]
    return replace(
        definition,
        description=f"{definition.description or ''}\n" + "\n".join(lines),
        parameters_json_schema=schema,
    )


@chat_tool("web_search")
async def web_search(
    ctx: RunContext[Deps],
    query: str,
    time_range: Literal["day", "week", "month", "year"] | None = None,
    engine: str | None = None,
) -> str:
    """用搜索引擎查资料，返回标题、链接和摘要。需要细节时再用 read_url 读原文。
    time_range 只看最近一天、一周、一月或一年内发布的网页，问的是近期的事、旧结果会误导时才用；
    没有标明发布日期的网页会被漏掉，搜不到就去掉它再搜。"""
    from yggdrasil.runtime import snapshot
    from yggdrasil.tools.search import web_search_engines, web_search_with_provider

    providers = snapshot().search_providers
    hits, used = await web_search_with_provider(
        query, providers, n=ctx.deps.settings.tools.search_results, time_range=time_range, engine=engine
    )
    if not hits:
        return "没有搜索结果" + ("，可以去掉 time_range 再搜" if time_range else "")
    shown = [Hit(title=h.title, url=h.url, snippet=h.snippet) for h in hits]
    ctx.deps.notes.show(ctx.tool_call_id, HitsDisplay(query=query, hits=shown))
    body = "\n\n".join(f"{i + 1}. {h.title}\n{h.url}\n{h.snippet}" for i, h in enumerate(hits))
    engines = web_search_engines(providers)
    if len(engines) >= 2 and used is not None:
        label = next((lbl for lbl, p, _ in engines if p.id == used.id), used.name)
        requested = (engine or "").strip()
        fell_back = bool(requested and requested.lower() not in {label.lower(), used.name.lower(), used.kind.lower()})
        tag = f"[搜索源: {label}（已从 {requested} 回退）]" if fell_back else f"[搜索源: {label}]"
        return f"{tag}\n\n{body}"
    return body
