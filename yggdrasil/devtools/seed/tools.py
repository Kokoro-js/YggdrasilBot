"""Fake tools with the real tools' names and arguments; they record into ``notes`` the way the real ones do."""

import asyncio
import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from pydantic_ai import Agent, BinaryContent, ModelRetry, RunContext, ToolReturn
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from yggdrasil.core.db.models import Message
from yggdrasil.core.prompts import render
from yggdrasil.core.schema import Hit
from yggdrasil.devtools.seed.chat import FORWARDS, Chat, format_lines
from yggdrasil.devtools.seed.data import MEDIA, TECH, Media
from yggdrasil.domain.transcript.capture import TranscriptRecorder
from yggdrasil.domain.transcript.notes import TraceNotes
from yggdrasil.domain.transcript.schema import ForwardNode, HitsDisplay, PageDisplay, QQForwardDisplay
from yggdrasil.qq.normalize import normalize


@dataclass
class SeedDeps:
    notes: TraceNotes
    chat: Chat
    before: datetime
    target: Message | None = None


def _image_of(m: Message) -> tuple[dict[str, Any], Media]:
    seg = next(s for s in m.segments if s["type"] == "image")
    name = next(k for k, v in MEDIA.items() if seg["data"]["sha1"] == v.sha1)
    return seg["data"], MEDIA[name]


async def recent_chat(ctx: RunContext[SeedDeps], minutes: int = 30) -> str:
    rows = [m for m in ctx.deps.chat.rows if m.sent_at < ctx.deps.before][-15:]
    ctx.deps.notes.messages(ctx.tool_call_id, [m.id for m in rows])
    return format_lines(rows)


async def get_messages_around(ctx: RunContext[SeedDeps], message_id: int, before: int = 10, after: int = 10) -> str:
    rows = ctx.deps.chat.rows
    i = rows.index(ctx.deps.chat.by_id(message_id))
    window = rows[max(0, i - before) : i + after + 1]
    ctx.deps.notes.messages(ctx.tool_call_id, [m.id for m in window])
    return format_lines(window)


async def search_history(
    ctx: RunContext[SeedDeps], query: str = "", days: int | None = None, user_id: int | None = None
) -> str:
    if days is not None and days <= 0:
        raise ModelRetry("days 要大于 0；不限时间就不要传")
    hits = [m for m in ctx.deps.chat.rows if query in m.plain_text and (user_id is None or m.user_id == user_id)][-5:]
    ctx.deps.notes.messages(ctx.tool_call_id, [m.id for m in hits])
    return format_lines(hits) or "没有找到相关记录。"


async def view_image(ctx: RunContext[SeedDeps], handle: str, question: str = "") -> ToolReturn:
    data, media = _image_of(ctx.deps.chat.by_id(int(handle.lstrip("#"))))
    ctx.deps.notes.image(media.data, media.mime, segment=data)
    return ToolReturn(
        return_value=f"{handle} 的原图附在下一条消息里，直接看图。",
        content=[f"{handle}：", BinaryContent(media.data, media_type=media.mime)],
    )


async def expand_forward(ctx: RunContext[SeedDeps], handle: str) -> str:
    assert ctx.deps.target is not None
    shown: list[ForwardNode] = []
    lines: list[str] = []

    def walk(forward_id: str, depth: int) -> None:
        for node in FORWARDS[forward_id]:
            sent = datetime.fromtimestamp(node["time"]).astimezone()
            shown.append(
                ForwardNode(
                    depth=depth,
                    user_id=node["user_id"],
                    sender_name=node["name"],
                    sent_at=sent,
                    segments=node["segments"],
                )
            )
            text = normalize(node["segments"]).text
            lines.append(f"{'  ' * depth}[{sent.strftime('%m-%d %H:%M')}] {node['name']}({node['user_id']}): {text}")
            for seg in node["segments"]:
                if seg["type"] == "forward":
                    walk(seg["data"]["forward_id"], depth + 1)

    # A tldr on a remark about the forward quotes the remark; the forward is one step up its reply chain.
    target = ctx.deps.target.segments
    forward = next((s for s in target if s["type"] == "forward"), None) or next(
        s for s in ctx.deps.chat.keys["fwd"].segments if s["type"] == "forward"
    )
    walk(forward["data"]["forward_id"], 0)
    ctx.deps.notes.show(ctx.tool_call_id, QQForwardDisplay(nodes=shown))
    return "\n".join(lines)


async def web_search(ctx: RunContext[SeedDeps], query: str) -> str:
    hits = [
        Hit(
            title="Python 3.14 free-threading 指南",
            url="https://example.com/free-threading-howto",
            snippet="单线程开销约 5-10%，多线程 CPU 密集任务可以线性扩展……",
        ),
        Hit(title="PEP 779 – Criteria for supported status", url="https://example.com/pep-0779", snippet="……"),
        Hit(title="What's new in Python 3.14", url="https://example.com/whatsnew-3-14", snippet="free-threaded 构建……"),
    ]
    ctx.deps.notes.show(ctx.tool_call_id, HitsDisplay(query=query, hits=hits))
    return "\n\n".join(f"{i}. {h.title}\n{h.url}\n{h.snippet}" for i, h in enumerate(hits, 1))


async def read_url(ctx: RunContext[SeedDeps], url_or_handle: str, page: int = 1) -> str:
    url = url_or_handle
    if url.startswith("card#"):
        url = "https://example.com/python-3-14"
    if "missing" in url:
        ctx.deps.notes.failed(ctx.tool_call_id)
        return f"读取失败：{url} 返回 HTTP 404"
    title = "What's new in Python 3.14" if "3-14" in url else "Python 3.14 free-threading 指南"
    ctx.deps.notes.show(
        ctx.tool_call_id, PageDisplay(url=url, final_url=url, title=title, via="direct", page=page, pages=2)
    )
    return f"# {title}\n\n（第 {page}/2 页）free-threaded 构建在 3.14 进入受支持阶段；单线程性能损失降到 5-10%……"


async def render_markdown(ctx: RunContext[SeedDeps], markdown: str, caption: str = "") -> str:
    ctx.deps.notes.shown(ctx.tool_call_id, [(MEDIA["render"].data, caption)])
    # expand_forward registered the forward's picture as img#1 before this render in the seeded run.
    return f"已生成 img#2（{caption or '无标题'}）。要发就在回复某一节的 images 里写 img#2；不引用就不会发。"


async def recall_message(ctx: RunContext[SeedDeps]) -> str:
    return "已撤回。"


async def generate_image(
    ctx: RunContext[SeedDeps],
    prompt: str,
    references: list[str] | None = None,
    aspect_ratio: str = "auto",
    caption: str = "",
) -> str:
    drawing = MEDIA["drawing"]
    ctx.deps.notes.shown(ctx.tool_call_id, [(drawing.data, caption)])
    # The real tool has the vision route moderate the picture: a model call on the side, kept with this tool call.
    recorder = TranscriptRecorder()
    ctx.deps.notes.sub(ctx.tool_call_id, "image_moderation", recorder)

    def safe(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart("SAFE")])

    checker = Agent(
        FunctionModel(safe, model_name="example/vision"),
        instructions=render("image_moderation"),
        capabilities=[recorder],
    )
    await checker.run(["审核这张图片。", BinaryContent(drawing.data, media_type=drawing.mime)])
    # The picture the request quotes is img#1 in the seeded run.
    return "已生成 img#2（无标题）。要发就在回复某一节的 images 里写 img#2；不引用就不会发。这次花费 $0.040。"


async def lookup_glossary(ctx: RunContext[SeedDeps], term: str) -> str:
    return f"没有收录「{term}」。相近的词条：新赛季（每季度第一天晚上八点开服）"


async def read_file(ctx: RunContext[SeedDeps], handle: str) -> str:
    await asyncio.sleep(60)  # cancelled by the seed while it "reads"
    return ""


async def list_reviews(ctx: RunContext[SeedDeps], status: str = "pending") -> str:
    return json.dumps([{"group_id": TECH, "request": "帮我查一下某个同事的手机号"}], ensure_ascii=False)


async def get_settings(ctx: RunContext[SeedDeps], group_id: int | None = None, section: str | None = None) -> str:
    return json.dumps({"stored": {}, "effective": {"ratelimit": {"user_per_minute": 4}}}, ensure_ascii=False)


async def update_settings(ctx: RunContext[SeedDeps], patch: dict[str, Any], group_id: int | None = None) -> str:
    return "已修改，配置已重新加载。"


CHAT_TOOLS = [
    recent_chat,
    get_messages_around,
    search_history,
    view_image,
    expand_forward,
    web_search,
    read_url,
    render_markdown,
    recall_message,
    generate_image,
    lookup_glossary,
    read_file,
]
OPS_TOOLS = [list_reviews, get_settings, update_settings]
