"""Group history and memory tools: ``search_history``, ``get_messages_around``, ``recent_chat``, ``search_images``,
``lookup_glossary``, ``get_profile``."""

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Literal

from pydantic_ai import RunContext

from yggdrasil.agent import background
from yggdrasil.agent.context import chat_line, chat_tail, reply_targets
from yggdrasil.agent.deps import Deps
from yggdrasil.agent.tools.base import chat_tool, people_for, resolve_ref
from yggdrasil.media import IMAGE_MAX_DOWNLOAD, media_bytes
from yggdrasil.tools.errors import ToolError

if TYPE_CHECKING:
    from yggdrasil.memory.search import MessageView

# Cosine similarity below which a picture has nothing to do with the query (prod, 2026-12-22): a description scores
# 0.49-0.61 against its own picture and 0.25 against any other (90 % under 0.35), so a word nothing matches still finds
# pictures at 0.3-0.4; a cropped, recompressed copy scores 0.81-0.90 against its original, another picture up to 0.78.
_TEXT_FLOOR = 0.3
_IMAGE_FLOOR = 0.65
GLOSSARY_LIST_MAX = 200  # term names an empty lookup_glossary lists


async def _chat_lines(ctx: RunContext[Deps], msgs: "Sequence[MessageView]") -> list[str]:
    """``chat_line`` of each message, with one name lookup and one reply-target lookup for all of them."""
    people = await people_for(ctx, [m.user_id for m in msgs], [m.text for m in msgs])
    replies = await reply_targets(ctx.deps.group_id, msgs)
    return [chat_line(m, people, ctx.deps.handles, replies) for m in msgs]


@chat_tool("search_history")
async def search_history(
    ctx: RunContext[Deps], query: str = "", days: int | None = None, user_id: int | None = None
) -> str:
    """检索本群历史聊天记录和话题摘要（关键词+语义）。days 限定最近几天。user_id 是 QQ 号，限定和这个人有关的消息：
    他说的、@ 他的、回复他的；只给 user_id 不给 query 时，按时间从新到旧列出这些消息。"""
    from yggdrasil.memory.search import find_by_qq_id, message_segments, replied_to
    from yggdrasil.memory.search import search_history as _search

    if ctx.deps.group_id is None:
        raise ToolError("私聊里不能检索群历史")
    if not query.strip() and user_id is None:
        raise ToolError("query 和 user_id 至少给一个")
    since = None
    if days:
        since = datetime.now().astimezone() - timedelta(days=days)
    # Only what came before the request: the asking message itself is no search result.
    asked = await find_by_qq_id(ctx.deps.group_id, ctx.deps.trigger_message_id) if ctx.deps.trigger_message_id else None
    hits = await _search(
        ctx.deps.group_id,
        query,
        since=since,
        until=asked.sent_at if asked else None,
        user_id=user_id,
        top_k=ctx.deps.settings.tools.history_top_k,
    )
    if not hits:
        return "没有找到相关记录"
    ids = [h.msg_id for h in hits if h.msg_id]
    ctx.deps.notes.messages(ctx.tool_call_id, ids)
    replies = await replied_to(ctx.deps.group_id, ids)
    people = await people_for(
        ctx, [*(h.user_id for h in hits if h.user_id), *(r.user_id for r in replies.values())], [h.text for h in hits]
    )
    segments = await message_segments(ctx.deps.group_id, ids)
    out = []
    for h in hits:
        when = h.when.astimezone().strftime("%Y-%m-%d %H:%M") if h.when else ""
        ref = f"#{h.msg_id}" if h.msg_id else f"{h.kind}:{h.ref_id}"
        who = ""
        if h.user_id:
            who = people.who(h.user_id, h.sender_name)
            if h.msg_id and (to := replies.get(h.msg_id)):
                who += f" 回复 #{to.id} {people.who(to.user_id, to.sender_name, is_self=to.is_self)}"
            who += ": "
        keys = ctx.deps.handles.register(segments.get(h.msg_id) or []) if h.msg_id else ""
        body = f"{who}{people.mentions(h.text)}{keys}"
        out.append(f"[{when}] ({ref})" + (f"\n{body}" if h.kind == "chunk" else f" {body}"))
    return "\n".join(out)


@chat_tool("get_messages_around")
async def get_messages_around(ctx: RunContext[Deps], message_id: int, before: int = 10, after: int = 10) -> str:
    """取某条历史消息（#id）前后的上下文。"""
    from yggdrasil.memory.search import messages_around

    if ctx.deps.group_id is None:
        raise ToolError("私聊里不能检索群历史")
    max_around = ctx.deps.settings.tools.messages_around_max
    msgs = await messages_around(ctx.deps.group_id, message_id, min(before, max_around), min(after, max_around))
    ctx.deps.notes.messages(ctx.tool_call_id, [m.id for m in msgs])
    return "\n".join(await _chat_lines(ctx, msgs)) or "无"


@chat_tool("recent_chat")
async def recent_chat(ctx: RunContext[Deps], minutes: int = 30) -> str:
    """取本群最近的聊天记录（最近 minutes 分钟，至少包含最近若干条）。只在目标需要群里的上下文才能讲清时用，
    比如短词、黑话、截图、引用的一句聊天；链接、文件、合并转发直接读原文，不需要它。"""
    from yggdrasil.memory.search import recent_messages

    if ctx.deps.group_id is None:
        raise ToolError("私聊里没有群聊记录")
    cfg = ctx.deps.settings.context
    msgs = await recent_messages(
        ctx.deps.group_id,
        limit=cfg.recent_messages,
        minutes=min(max(minutes, 1), 24 * 60),
        since=ctx.deps.chat_since or await background.since(ctx.deps.group_id),
    )
    if not msgs:
        return "这段时间没有聊天记录"
    lines = await _chat_lines(ctx, msgs)
    first, text = chat_tail(lines, cfg.max_context_chars)
    ctx.deps.notes.messages(ctx.tool_call_id, [m.id for m in msgs[first:]])
    return text


@chat_tool("search_images")
async def search_images(
    ctx: RunContext[Deps],
    query: str = "",
    image: str = "",
    kind: Literal["all", "photo", "sticker"] = "all",
    days: int | None = None,
    user_id: int | None = None,
) -> str:
    """按画面内容找本群发过的图片和表情包。query 用文字描述画面或图里的字；image 用一张图找同一张或相似的
    （img#N 句柄，或消息编号 #N），能查出一张图谁发过；两者给一个。kind：photo 只找照片和截图，sticker 只找表情包。
    days 限定最近几天，user_id 限定谁发的（QQ 号）。
    结果按相似度从高到低：文字找图 0.45 以上多半相关，0.4 以下多半不相关；以图找图 0.8 以上多半是同一张。
    要确认画面就用 view_image 看，要发给群友就把 img#N 放进回答某一节的 images。"""
    from yggdrasil.gallery import search as gallery
    from yggdrasil.gallery.pictures import Unreadable
    from yggdrasil.memory.search import find_by_qq_id

    deps = ctx.deps
    if deps.group_id is None:
        raise ToolError("私聊里没有群聊图片")
    query, image = query.strip(), image.strip()
    if bool(query) == bool(image):
        raise ToolError("query 和 image 要给一个，也只能给一个")
    if image:
        handle = await resolve_ref(ctx, image, "image", "file")
        blob, _ = await media_bytes(
            deps.qq, deps.group_id, deps.user_id, handle, IMAGE_MAX_DOWNLOAD, made=deps.made_images
        )
        try:
            vector = await gallery.query_vector(blob)
        except Unreadable as e:
            raise ToolError(f"{image} 不是能识别的图片") from e
    else:
        vector = await gallery.query_vector(query)
    # Only what came before the request: a picture sent with it is what the search is for.
    asked = await find_by_qq_id(deps.group_id, deps.trigger_message_id) if deps.trigger_message_id else None
    scope = gallery.Scope(
        group_id=deps.group_id,
        user_id=user_id,
        sticker=None if kind == "all" else kind == "sticker",
        since=datetime.now().astimezone() - timedelta(days=days) if days else None,
        until=asked.sent_at if asked else None,
    )
    found, _ = await gallery.find(scope, vector, floor=_IMAGE_FLOOR if image else _TEXT_FLOOR)
    if not found:
        return "没有找到相关的图片"
    sent = [s for p in found for s in p.sent]
    deps.notes.messages(ctx.tool_call_id, [s.message_id for s in sent])
    people = await people_for(ctx, [s.user_id for s in sent], [s.text for s in sent])
    out = []
    for p in found:
        key = deps.handles.add("image", p.sent[0].segment)
        times = f"，发过 {p.times} 次，最早 {p.first_sent.astimezone():%Y-%m-%d %H:%M}" if p.times > 1 else ""
        out.append(f"{key} 相似度 {p.similarity:.2f}{times}")
        out += [
            f"  [{s.sent_at.astimezone():%Y-%m-%d %H:%M}] (#{s.message_id}) "
            f"{people.who(s.user_id, s.sender_name)}: {people.mentions(s.text)}"
            for s in p.sent
        ]
        if p.times > len(p.sent):
            out.append(f"  （只列出最近 {len(p.sent)} 次）")
    return "\n".join(out)


@chat_tool("lookup_glossary")
async def lookup_glossary(ctx: RunContext[Deps], term: str) -> str:
    """查本群黑话/梗词典。"""
    from yggdrasil.memory.search import glossary_terms
    from yggdrasil.memory.search import lookup_glossary as _lookup

    if ctx.deps.group_id is None:
        raise ToolError("私聊里没有群词典")
    if not term.strip():
        entries = await glossary_terms(ctx.deps.group_id)
        names = sorted((f"{t.term}（{'、'.join(t.aliases)}）" if t.aliases else t.term for t in entries), key=str.lower)
        if not names:
            return "本群词典还是空的"
        shown = names[: ctx.deps.settings.tools.glossary_list_max]
        more = f"\n（共 {len(names)} 条，只列出前 {len(shown)} 条）" if len(names) > len(shown) else ""
        return f"本群词典的词条（查释义时传入词条名）：\n{'、'.join(shown)}{more}"
    terms = await _lookup(ctx.deps.group_id, term)
    if not terms:
        return f"词典里没有「{term}」"
    return "\n".join(f"{t.term}（别名：{'、'.join(t.aliases) or '无'}）：{t.definition}" for t in terms)


@chat_tool("get_profile")
async def get_profile(ctx: RunContext[Deps], user_id: int) -> str:
    """查群友画像（昵称、兴趣、常聊话题、最重要的几条事实）。user_id 是 QQ 号，即「名字(QQ号)」括号里的数字。"""
    from yggdrasil.memory.search import get_profile as _get

    if ctx.deps.group_id is None:
        raise ToolError("私聊里没有群友画像")
    p = await _get(ctx.deps.group_id, user_id)
    if p is None:
        return "没有这个人的画像（可能选择了不被记录）"
    who = (await people_for(ctx, [user_id])).who(p.user_id, p.display_name)
    out = f"{who}：{p.summary}\n兴趣：{'、'.join(p.interests)}\n特点：{'、'.join(p.traits)}"
    if p.facts:
        out += "\n事实：\n" + "\n".join(f"- {f}" for f in p.facts)
    return out
