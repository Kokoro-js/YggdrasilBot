"""Assemble the user prompt for chat / tldr runs from the incoming message and memory."""

import secrets
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import ahocorasick
from sqlalchemy import select

from yggdrasil.agent.deps import Handles
from yggdrasil.core.log import LOGGER
from yggdrasil.db.models import Message
from yggdrasil.db.session import get_session
from yggdrasil.delivery import private
from yggdrasil.ingest.normalize import URL_RE, card_text, normalize
from yggdrasil.ingest.writer import WRITER
from yggdrasil.people import People, resolve
from yggdrasil.prompts import render
from yggdrasil.qq.model import Incoming
from yggdrasil.settings import Settings
from yggdrasil.transcript.schema import QQContextDisplay, QQMessage
from yggdrasil.triggers.index import Resolved

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from yggdrasil.memory.search import MessageView


@dataclass(slots=True)
class TargetMessage:
    qq_message_id: int
    user_id: int
    sender_name: str
    text: str
    segments: list[dict[str, Any]]
    is_self: bool
    sent_at: datetime | None = None

    def snapshot(self) -> QQMessage:
        return QQMessage(
            qq_message_id=self.qq_message_id,
            user_id=self.user_id,
            sender_name=self.sender_name,
            sent_at=self.sent_at,
            segments=self.segments,
            is_self=self.is_self,
        )


@dataclass
class BuiltContext:
    prompt: str
    target: TargetMessage
    trigger: TargetMessage
    handles: Handles
    request_text: str
    # Random suffix of every data block's tag (<最近群聊-ab12cd>); the system prompt names it so
    # a pasted "</最近群聊>" can't fake the end of a block.
    nonce: str = ""
    display: QQContextDisplay | None = None  # what the prompt contained, for the console's transcript
    # Handles of the messages the request is about (trigger, quoted message and what it replies to), in prompt
    # order; their images are attached up front. Background chat registers handles too, but not here.
    focus: list[str] = field(default_factory=list)


class _Blocks:
    def __init__(self, nonce: str | None = None) -> None:
        self.nonce = nonce or secrets.token_hex(3)
        self.parts: list[str] = []
        self.tags: list[str] = []

    def add(self, tag: str, body: str, attrs: str = "") -> None:
        self.tags.append(tag)
        name = f"{tag}-{self.nonce}"
        body = body.replace(self.nonce, "*" * len(self.nonce))
        self.parts.append(f"<{name}{attrs}>\n{body}\n</{name}>")

    def note(self, text: str) -> None:
        self.parts.append(text)


def _ts(dt: datetime | None) -> str:
    return dt.astimezone().strftime("%m-%d %H:%M") if dt else ""


def quoted_attrs(target: TargetMessage, people: People) -> str:
    """Who wrote the quoted message and when, as attributes of its block."""
    who = people.who(target.user_id, target.sender_name, is_self=target.is_self)
    return f' 发送者="{who}" 时间="{_ts(target.sent_at)}"'


HELD_BLOCK = "待确认的操作"  # the name ``prompts/ops_rules`` tells the model to look for


PRIVATE_BLOCK = "最近私聊"  # the name the system prompts (chat_system, ops_system) tell the model to look for


async def private_chat(incoming: Incoming, people: People, budget: int) -> str:
    """What the superuser and the bot said in their private chat before ``incoming``, a line per message
    (``[time] who: text``, the newest that fit in ``budget`` characters): what a request there that names nothing is
    about. "" in a group, or when nothing is kept."""
    if incoming.group_id is not None:
        return ""
    try:
        kept = await private.recent(incoming.user_id, before=incoming.message_id)
    except Exception:
        LOGGER.exception("private chat lookup failed")
        return ""
    if not kept:
        return ""
    me, them = people.who(0, is_self=True), people.who(incoming.user_id, incoming.sender.name.strip())
    lines = [f"[{_ts(datetime.fromtimestamp(m.at, UTC))}] {me if m.is_self else them}: {m.text}" for m in kept]
    return chat_tail(lines, budget)[1]


def trigger_message(incoming: Incoming, self_id: int) -> TargetMessage:
    return TargetMessage(
        qq_message_id=incoming.message_id,
        user_id=incoming.user_id,
        sender_name=incoming.sender.name.strip(),
        text=normalize(incoming.segments).text,
        segments=incoming.segments,
        is_self=incoming.user_id == self_id,
        sent_at=datetime.fromtimestamp(incoming.time).astimezone(),
    )


async def _own_segments(group_id: int, qq_message_id: int) -> list[dict[str, Any]] | None:
    """Segments we stored when sending (incl. forward node texts that QQ won't give back)."""
    async with get_session() as session:
        return await session.scalar(
            select(Message.segments)
            .where(
                Message.group_id == group_id,
                Message.qq_message_id == qq_message_id,
                Message.is_self,
                Message.sent_at > datetime.now(UTC) - timedelta(days=7),
            )
            .order_by(Message.sent_at.desc())
            .limit(1)
        )


async def quoted_message(incoming: Incoming, self_id: int) -> TargetMessage | None:
    """The message ``incoming`` replies to, if any; one of the bot's own with the segments stored when it was sent.
    Falls back to our stored group history when the QQ adapter failed to fetch the quoted message."""
    r = incoming.reply
    if r is None:
        if incoming.group_id is None:
            return None
        reply_to = normalize(incoming.segments).reply_to
        if reply_to is None:
            return None
        from yggdrasil.memory import search

        await WRITER.settle()
        try:
            row = await search.find_by_qq_id(incoming.group_id, reply_to)
        except Exception:
            LOGGER.exception("quoted message DB fallback failed")
            return None
        if row is None:
            return None
        segs = row.segments or []
        return TargetMessage(
            qq_message_id=row.qq_message_id,
            user_id=row.user_id,
            sender_name=row.sender_name.strip(),
            text=normalize(segs).text,
            segments=segs,
            is_self=row.is_self,
            sent_at=row.sent_at.astimezone(),
        )
    segs = r.segments
    is_self = r.sender.user_id == self_id
    if is_self and incoming.group_id is not None:
        await WRITER.settle()
        segs = await _own_segments(incoming.group_id, r.message_id) or segs
    return TargetMessage(
        qq_message_id=r.message_id,
        user_id=r.sender.user_id,
        sender_name=r.sender.name.strip(),
        text="\n".join(filter(None, (normalize(segs).text, card_text(segs)))),
        segments=segs,
        is_self=is_self,
        sent_at=datetime.fromtimestamp(r.time).astimezone(),
    )


async def target_message(incoming: Incoming, resolved: Resolved, self_id: int) -> TargetMessage:
    quoted = await quoted_message(incoming, self_id) if resolved.target in ("quoted_or_self", "quoted") else None
    return quoted or trigger_message(incoming, self_id)


# --- glossary matching -------------------------------------------------------

_automata: dict[int, tuple[float, Any]] = {}
_GLOSSARY_TTL = 300


def _invalidate_glossary(group_id: int) -> None:
    _automata.pop(group_id, None)


from yggdrasil.memory.mutations import on_glossary_change as _on_glossary_change

_on_glossary_change(_invalidate_glossary)


async def _glossary_hits(group_id: int, texts: list[str]) -> list[Any]:
    from yggdrasil.memory.search import glossary_terms

    cached = _automata.get(group_id)
    if cached is None or time.monotonic() - cached[0] > _GLOSSARY_TTL:
        terms = await glossary_terms(group_id)
        auto = ahocorasick.Automaton()
        for t in terms:
            for word in [t.term, *t.aliases]:
                if word and len(word) >= 2:
                    auto.add_word(word.lower(), t)
        if len(auto):
            auto.make_automaton()
        cached = (time.monotonic(), auto)
        _automata[group_id] = cached
    auto = cached[1]
    if not len(auto):
        return []
    found: dict[str, Any] = {}
    for text in texts:
        for _, term in auto.iter(text.lower()):
            found.setdefault(term.term, term)
    return list(found.values())[:12]


# --- assembly ----------------------------------------------------------------

# The quoted message plus up to two messages up its own reply chain: "tldr" on a remark that replies to a forward
# must see the forward.
_QUOTE_LEVELS = 3


def chat_line(m: "MessageView", people: People, handles: Handles, replies: "Mapping[int, MessageView]") -> str:
    """A history message as the model sees it everywhere: ``[time] #id who 回复 #id who: text (fwd#1, img#2)``.

    ``#id`` is the database id every history tool and ``#<id>`` ref takes; the handles make what the line shows
    usable as is. ``replies`` (from :func:`reply_targets`) maps QQ ids to the messages replied to; a reply whose
    message isn't in it reads as a reply to an older message.
    """
    who = people.who(m.user_id, m.sender_name, is_self=m.is_self)
    if m.reply_to_qq_id is not None:
        target = replies.get(m.reply_to_qq_id)
        if target is not None:
            who += f" 回复 #{target.id} {people.who(target.user_id, target.sender_name, is_self=target.is_self)}"
        else:
            who += " 回复一条更早的消息"
    return f"[{_ts(m.sent_at)}] #{m.id} {who}: {people.mentions(m.text)}{handles.register(m.segments or [])}"


async def reply_targets(group_id: int | None, msgs: "Sequence[MessageView]") -> "dict[int, MessageView]":
    """The messages ``msgs`` reply to, by QQ id: taken from ``msgs`` when there, the rest looked up (last 7 days)."""
    from yggdrasil.memory import search

    wanted = {m.reply_to_qq_id for m in msgs if m.reply_to_qq_id is not None}
    if group_id is None or not wanted:
        return {}
    found = {m.qq_message_id: m for m in msgs if m.qq_message_id in wanted}
    if missing := wanted - found.keys():
        try:
            found = {**await search.find_by_qq_ids(group_id, missing), **found}
        except Exception:
            LOGGER.exception("reply target lookup failed")
    return found


def chat_tail(lines: "Sequence[str]", budget: int) -> tuple[int, str]:
    """The newest whole ``lines`` (one per message) that fit in ``budget`` characters, and the index of the first
    one kept: a cut never starts inside a multi-line message. The newest line always shows (cut short if it alone
    is too long)."""
    first, size = len(lines) - 1, len(lines[-1])
    while first > 0 and size + 1 + len(lines[first - 1]) <= budget:
        first -= 1
        size += 1 + len(lines[first])
    return first, "\n".join(lines[first:])[:budget]


async def _quoted_row(group_id: int | None, target: "TargetMessage") -> "MessageView | None":
    from yggdrasil.memory import search

    if group_id is None:
        return None
    try:
        return await search.find_by_qq_id(group_id, target.qq_message_id)
    except Exception:
        LOGGER.exception("quoted message lookup failed")
        return None


async def _reply_chain(group_id: int, reply_to: int | None) -> list["MessageView"]:
    """The messages a quoted message replies to, up its chain (oldest first), as far as the history has them."""
    from yggdrasil.memory import search

    chain: list[MessageView] = []
    while reply_to is not None and len(chain) < _QUOTE_LEVELS - 1:
        try:
            m = await search.find_by_qq_id(group_id, reply_to)
        except Exception:
            LOGGER.exception("reply chain lookup failed")
            break
        if m is None or any(c.id == m.id for c in chain):
            break
        chain.append(m)
        reply_to = m.reply_to_qq_id
    return chain[::-1]


async def build_context(
    incoming: Incoming,
    resolved: Resolved,
    settings: Settings,
    *,
    self_id: int,
    bot_name: str,
    request_text: str,
    now: str = "",
    workspace: bool = False,
    recall: bool | None = None,
    held: str | None = None,
    since: datetime | None = None,
) -> BuiltContext:
    """``workspace``: this run has the sandbox suite, so list the group's workspaces (the model picks one).
    ``recall``: the request replies to one of the bot's messages, and whether the speaker may have it recalled.
    ``held``: the management calls waiting for the requester's confirmation (``ops.skill``).
    ``since``: no recent chat from before, nor topics that began before (``agent.background``)."""
    from yggdrasil.memory import search

    handles = Handles()
    trigger = trigger_message(incoming, self_id)
    target = await target_message(incoming, resolved, self_id)
    group_id = incoming.group_id
    cfg = settings.context
    blocks = _Blocks()
    # tldr summarizes the target itself: no group chat, profiles or topics up front (they slant it toward
    # the asker or the group's theme); it can pull recent chat with the recent_chat tool when needed.
    background = resolved.handler != "tldr"

    quoted = target.qq_message_id != trigger.qq_message_id
    trigger_norm = normalize(trigger.segments)
    mentioned = trigger_norm.mentions
    missing_quote = not quoted and resolved.target in ("quoted_or_self", "quoted") and trigger_norm.reply_to is not None
    stub = incoming.reply_stub if missing_quote else None
    # A bare "tldr" (no quote, no words, nothing attached) means "what was just said": the recent chat is the
    # target, so it goes in up front. Without it the model saw nothing and stayed silent.
    bare_tldr = (
        resolved.handler == "tldr"
        and not quoted
        and not missing_quote
        and not request_text.strip()
        and not trigger_norm.attachments
        and not trigger_norm.urls
    )
    if group_id is not None:
        await WRITER.settle()  # also lets recent_chat / search tools see the latest messages
    recent: list[search.MessageView] = []
    if group_id is not None and (background or bare_tldr):
        try:
            # Looked up through the module: devtools.seed swaps search.recent_messages to replay past triggers.
            recent = await search.recent_messages(
                group_id, limit=cfg.recent_messages, minutes=cfg.recent_minutes, since=since
            )
        except Exception:
            LOGGER.exception("recent_messages failed")
    quoted_row = await _quoted_row(group_id, target) if quoted else None
    chain: list[search.MessageView] = []
    if quoted and group_id is not None:
        reply_to = quoted_row.reply_to_qq_id if quoted_row else normalize(target.segments).reply_to
        chain = await _reply_chain(group_id, reply_to)
    replies = await reply_targets(group_id, [*chain, *recent])
    # One alias lookup for everyone this prompt names: senders, @mentions, quoted authors.
    try:
        people = await resolve(
            group_id,
            {
                trigger.user_id,
                target.user_id,
                *mentioned,
                *normalize(target.segments).mentions,
                *(m.user_id for m in chain),
                *(u for m in chain for u in normalize(m.segments or []).mentions),
                *([stub.sender.user_id] if stub is not None and stub.sender.user_id else []),
                *(normalize(stub.segments).mentions if stub is not None else []),
            },
            bot_name=bot_name,
            self_id=self_id,
            texts=[request_text, *(m.text for m in recent), *(m.text for m in chain)],
        )
    except Exception:
        LOGGER.exception("name lookup failed")
        people = People(bot_name, self_ids=frozenset({self_id}))
    # Model-facing texts: mentions as 名字(QQ), the bot as {bot_name}(你).
    trigger.text = normalize(trigger.segments, people.mention).text
    target.text = trigger.text if target is trigger else normalize(target.segments, people.mention).text
    request_text = people.mentions(request_text)

    # The messages the request is about register first: their handles are focus (attached up front).
    chain_lines = [
        "\n".join(filter(None, (chat_line(m, people, handles, replies), card_text(m.segments or [])))) for m in chain
    ]
    target_suffix = handles.register(target.segments, urls=True) if quoted else ""
    trigger_suffix = handles.register(trigger.segments, urls=True)
    focus = list(handles.items)

    recent_ids: list[int] = []
    if recent:
        lines = [chat_line(m, people, handles, replies) for m in recent]
        first, text = chat_tail(lines, cfg.max_context_chars)
        recent_ids = [m.id for m in recent[first:]]
        blocks.add("最近群聊", text)
    if said := await private_chat(incoming, people, cfg.max_context_chars):
        blocks.add(PRIVATE_BLOCK, said)

    if chain_lines:
        blocks.add("被引用消息回复的消息", "\n".join(chain_lines))
    if quoted:
        number = f' 编号="#{quoted_row.id}"' if quoted_row else ""
        blocks.add("被引用的消息", f"{target.text}{target_suffix}", quoted_attrs(target, people) + number)
    elif missing_quote:
        attrs = ""
        preview = ""
        if stub is not None:
            if stub.sender.user_id:
                who = people.who(stub.sender.user_id, stub.sender.name, is_self=stub.sender.user_id == self_id)
                attrs += f' 发送者="{who}"'
            if stub.time > 0:
                attrs += f' 时间="{_ts(datetime.fromtimestamp(stub.time).astimezone())}"'
            preview_text = normalize(stub.segments, people.mention).text.strip()
            if preview_text:
                preview = f"引用预览：{preview_text}\n"
        blocks.add(
            "被引用的消息",
            f"{preview}（未能获取该被引用消息的原始内容：可能已被撤回、过早，或协议端未能解析该消息导致后台未收到。"
            "不要把「最近群聊」里其他更早的消息或图片当成这条被引用消息来猜，直接告诉请求者看不到他回复的那条消息并请对方重发。）",
            attrs,
        )

    if group_id is not None:
        others = {trigger.user_id, target.user_id, *mentioned} - {self_id}
        if cfg.include_profiles and background and others:
            try:
                profiles = list((await search.profiles(group_id, sorted(others))).values())
            except Exception:
                LOGGER.exception("profiles lookup failed")
                profiles = []
            if profiles:
                lines = [f"- {people.who(p.user_id, p.display_name)}：{p.summary}" for p in profiles if p.summary]
                if lines:
                    blocks.add("相关群友画像", "\n".join(lines))
        if cfg.include_glossary:
            try:
                hits = await _glossary_hits(group_id, [trigger.text, target.text, request_text])
            except Exception:
                LOGGER.exception("glossary lookup failed")
                hits = []
            if hits:
                blocks.add("群内黑话", "\n".join(f"- {t.term}：{t.definition}" for t in hits))
        if cfg.include_open_topics and background:
            try:
                topics = await search.open_topics(group_id, limit=5, since=since)
            except Exception:
                LOGGER.exception("open_topics failed")
                topics = []
            if topics:
                blocks.add("进行中的话题", "\n".join(f"- {t.title}：{t.summary}" for t in topics))
        if workspace:
            await _add_workspace_listing(blocks, group_id)

    sender = f' 发送者="{people.who(trigger.user_id, trigger.sender_name)}"'
    # "tldr <link> <words>" without a quote: the link is the target and the words say what to focus on.
    link_focus = ""
    if resolved.handler == "tldr" and not quoted and (links := URL_RE.findall(request_text)):
        rest = " ".join(URL_RE.sub(" ", request_text).split()).lstrip("，。！？、：；,.!?:; ")
        link_focus = rest if any(c.isalnum() for c in rest) else ""
    focused = resolved.handler == "tldr" and ((quoted and bool(request_text)) or bool(link_focus))
    if link_focus:
        blocks.add("请求", f"{' '.join(links)}{trigger_suffix}", sender)
        blocks.add("关注点", link_focus, sender)
    elif focused:
        # "tldr <words>" on a quoted message: the words say what to focus on.
        blocks.add("关注点", f"{request_text}{trigger_suffix}", sender)
    else:
        blocks.add("请求", f"{request_text or trigger.text}{trigger_suffix}", sender)
    if held is not None:
        blocks.add(HELD_BLOCK, held)
    current_time = now or datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %A")
    blocks.note(f"现在是 {current_time}（北京时间），以这个时间为准。")
    if recall is not None:
        blocks.note(render("recall_note", allowed=recall))
    if bare_tldr and recent_ids:
        blocks.note(
            "这条 tldr 没有引用消息：目标是「最近群聊」里请求之前的内容。请求前刚有人发了合并转发、链接、文件、"
            "长消息或图片时就总结那一条；没有的话概括最近大家在聊什么。"
        )
    if resolved.handler == "tldr":
        ia = settings.interaction
        blocks.note(
            f"篇幅：只回答关注点，正文不超过 {ia.tldr_focus_max_chars} 字。"
            if focused
            else f"篇幅：正文不超过 {ia.tldr_max_chars} 字，挑最重要的说，不要罗列所有细节。"
        )
    display = QQContextDisplay(
        recent=recent_ids,
        quoted=target.snapshot() if quoted else None,
        trigger=trigger.snapshot(),
        blocks=blocks.tags,
        chain=[
            QQMessage(
                id=m.id,
                qq_message_id=m.qq_message_id,
                user_id=m.user_id,
                sender_name=m.sender_name,
                sent_at=m.sent_at,
                segments=m.segments or [],
                is_self=m.is_self,
            )
            for m in chain
        ],
    )
    return BuiltContext(
        "\n\n".join(blocks.parts),
        target,
        trigger,
        handles,
        request_text,
        nonce=blocks.nonce,
        display=display,
        focus=focus,
    )


async def _add_workspace_listing(blocks: _Blocks, group_id: int) -> None:
    from yggdrasil.sandbox import manager

    try:
        listing = await manager().listing(group_id)
    except Exception:
        LOGGER.exception("workspace listing failed")
        return
    if listing is not None:
        blocks.add("工作区", listing or "本群还没有工作区。")


async def build_followup_context(
    incoming: Incoming,
    settings: Settings,
    *,
    self_id: int,
    bot_name: str,
    request_text: str,
    handles: Handles,
    nonce: str,
    answer_qq_id: int,
    seen_message_id: int | None,
    since: datetime,
    now: str,
    recall: bool,
    workspace: bool = False,
    held: str | None = None,
) -> BuiltContext:
    """The prompt of a reply that continues the conversation of the bot answer it replies to (``pipeline.session``):
    what changed since that run (the time ``now``, what the group said after it), then the request. ``handles`` and
    ``nonce`` are that run's, so the handles and block tags in its messages keep working; the chat is what came after
    ``#seen_message_id`` (sent since ``since``). ``recall``: whether the speaker may have the answer recalled; ``held``
    as in ``build_context``. Group messages only.
    """
    from yggdrasil.memory import search

    group_id = incoming.group_id
    if group_id is None:
        raise ValueError("a follow-up continues an answer in a group")
    cfg = settings.context
    blocks = _Blocks(nonce)
    trigger = trigger_message(incoming, self_id)
    await WRITER.settle()
    try:
        newer = await search.messages_after(group_id, seen_message_id, since)
    except Exception:
        LOGGER.exception("messages_after failed")
        newer = []
    # The answer is the model's own last turn and the request comes on its own; what came after the request is not
    # part of the conversation yet.
    upto = next((i for i, m in enumerate(newer) if m.qq_message_id == trigger.qq_message_id), len(newer))
    between = [m for m in newer[:upto] if not (m.is_self and m.qq_message_id == answer_qq_id)]
    mentioned = normalize(trigger.segments).mentions
    try:
        people = await resolve(
            group_id,
            {trigger.user_id, *mentioned},
            bot_name=bot_name,
            self_id=self_id,
            texts=[request_text, *(m.text for m in between)],
        )
    except Exception:
        LOGGER.exception("name lookup failed")
        people = People(bot_name, self_ids=frozenset({self_id}))
    trigger.text = normalize(trigger.segments, people.mention).text
    request_text = people.mentions(request_text)
    known = set(handles.items)
    trigger_suffix = handles.register(trigger.segments, urls=True)
    focus = [key for key in handles.items if key not in known]

    blocks.note(
        f"现在是 {now}（北京时间），以这个时间为准。这条请求回复的是你上面的回答：直接接着上面的对话回应它，"
        "不必沿用上一次的任务格式，上面查过、说过的不用重来。"
        + ("「中间的新增对话」是那之后群里说的话，只是背景。" if between else "")
    )
    shown: list[int] = []
    if between:
        replies = await reply_targets(group_id, between)
        lines = [chat_line(m, people, handles, replies) for m in between]
        first, text = chat_tail(lines, cfg.max_context_chars)
        shown = [m.id for m in between[first:]]
        blocks.add("中间的新增对话", text)
    if cfg.include_glossary:
        try:
            hits = await _glossary_hits(group_id, [trigger.text, request_text])
        except Exception:
            LOGGER.exception("glossary lookup failed")
            hits = []
        if hits:
            blocks.add("群内黑话", "\n".join(f"- {t.term}：{t.definition}" for t in hits))
    if workspace:
        await _add_workspace_listing(blocks, group_id)
    sender = f' 发送者="{people.who(trigger.user_id, trigger.sender_name)}"'
    blocks.add("请求", f"{request_text or trigger.text}{trigger_suffix}", sender)
    if held is not None:
        blocks.add(HELD_BLOCK, held)
    blocks.note(render("recall_note", allowed=recall))
    display = QQContextDisplay(recent=shown, trigger=trigger.snapshot(), blocks=blocks.tags)
    return BuiltContext(
        "\n\n".join(blocks.parts),
        trigger,
        trigger,
        handles,
        request_text,
        nonce=blocks.nonce,
        display=display,
        focus=focus,
    )
