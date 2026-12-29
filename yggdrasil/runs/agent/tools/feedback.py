"""``record_feedback``: the model writes down what a member said about the bot itself, for whoever maintains it.

An action tool (``agent.tools.action_tools``): every run has it and the model decides when a remark is feedback. A
row in ``feedback`` (the console's 反馈 page) and a private message to the superusers.

Every call is a row, but only one whose quote the requester said is ``open`` and told to the superusers; the rest are
``unverified``, kept quietly for a look later. ``claude-opus-5-5`` called the tool with a placeholder to have a tool
to call, and to report its own slip (2026-12-09), and each call was a message to the owner. Refusing instead loses
remarks: a quote is not always from the message that asks (the one real remark of that week was made two messages
before "不是读不到feedback tool吗"), and a model may reword it."""

import re
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID

from pydantic_ai import RunContext
from sqlalchemy import select

from yggdrasil.core.db.models import Feedback, Message
from yggdrasil.core.db.session import get_session
from yggdrasil.core.errors import ToolError
from yggdrasil.domain.delivery.notify import notify_admins
from yggdrasil.runs.agent.deps import Deps
from yggdrasil.runs.agent.tools.base import chat_tool

type Kind = Literal["bug", "answer", "wish", "praise", "other"]
KIND_LABELS: dict[str, str] = {"bug": "故障", "answer": "回答", "wish": "建议", "praise": "表扬", "other": "其他"}
MAX_PER_RUN = 2  # one request rarely holds more than one opinion; a model in a loop must not flood the page
SUMMARY_MAX_CHARS, QUOTE_MAX_CHARS = 300, 500
_ACTION = "feedback"
_STRETCH_MIN_CHARS = 2
# A quote of several messages comes joined ("你能不能发音乐卡片 / 让你开发者做呢") or with the middle left out.
_JOINED = re.compile(r"[/|\n]|…+|\.{3,}")
# How far back the requester's own messages are read for the quote: a remark is recorded in the conversation it was
# made in, sometimes a few requests later.
_SAID_WITHIN, _SAID_MESSAGES = timedelta(hours=24), 100


def _letters(text: str) -> str:
    """``text`` without spacing, punctuation and case: a model copies the words and not always the rest."""
    return "".join(ch for ch in text if ch.isalnum()).casefold()


def said(quote: str, texts: Iterable[str]) -> bool:
    """Whether ``quote`` is words from ``texts``: every stretch of it stands in one of them."""
    stretches = [s for part in _JOINED.split(quote) if len(s := _letters(part)) >= _STRETCH_MIN_CHARS]
    heard = [_letters(text) for text in texts]
    return bool(stretches) and all(any(s in text for text in heard) for s in stretches)


async def _earlier(deps: Deps) -> list[str]:
    """What the requester wrote in this group lately."""
    if deps.group_id is None:
        return []
    async with get_session() as session:
        rows = await session.scalars(
            select(Message.plain_text)
            .where(
                Message.group_id == deps.group_id,
                Message.user_id == deps.user_id,
                Message.sent_at > datetime.now(UTC) - _SAID_WITHIN,
            )
            .order_by(Message.sent_at.desc())
            .limit(_SAID_MESSAGES)
        )
        return list(rows)


@chat_tool("record_feedback")
async def record_feedback(ctx: RunContext[Deps], kind: Kind, summary: str, quote: str) -> str:
    """把群友对你自己（这个 bot）的反馈记下来，给维护者看。群友说你答错了、答得不好、哪里出故障或不好用、希望你有
    什么功能，或者夸你时调用；只记对你本身的意见，不记普通聊天、对别人或别的东西的评价，也不记只是换个说法再问一遍，
    更不要用它记你自己的失误或想法。
    kind：bug 出故障、功能坏了；answer 回答有误、没答到点上或表达方式不好；wish 想要的功能或改进；praise 表扬；
    other 其他。summary 用一两句话写清他的意见和针对的是什么，让没看过聊天的人也能看懂。quote 必填：照抄请求者
    表达意见的原话，这条消息里的或者他前面说过的，一段就行，不要改写。
    记下来不影响这次回复：该纠正的照常纠正，该回答的照常回答；他只是提意见、没有别的要回时，回一句短话或选
    mode=done。"""
    deps = ctx.deps
    summary, quote = summary.strip(), quote.strip()
    if not summary:
        raise ToolError("summary 不能为空：写清他的意见是什么")
    if sum(action.startswith(_ACTION) for action in deps.actions) >= MAX_PER_RUN:
        raise ToolError(f"这次请求已经记了 {MAX_PER_RUN} 条反馈，不用再记")
    # M11: reserve the slot before awaiting DB/network I/O so parallel tool calls cannot exceed MAX_PER_RUN.
    placeholder = f"{_ACTION} pending"
    deps.actions.append(placeholder)
    try:
        here = [deps.request_text, deps.quoted_text]
        heard = said(quote, here) or said(quote, [*here, *await _earlier(deps)])
        row = Feedback(
            group_id=deps.group_id,
            user_id=deps.user_id,
            invocation_id=UUID(deps.invocation_id) if deps.invocation_id else None,
            about_qq_message_id=deps.answer_message_id,
            kind=kind,
            summary=summary[:SUMMARY_MAX_CHARS],
            quote=quote[:QUOTE_MAX_CHARS],
            status="open" if heard else "unverified",
        )
        async with get_session() as session:
            session.add(row)
            await session.flush()
            number = row.id
        deps.actions[deps.actions.index(placeholder)] = f"{_ACTION} F{number}"
    except BaseException:
        if placeholder in deps.actions:
            deps.actions.remove(placeholder)
        raise
    if heard:
        where = f"群 {deps.group_id}" if deps.group_id is not None else "私聊"
        text = (
            f"收到反馈 F{number}（{KIND_LABELS[kind]}）\n{where}，QQ {deps.user_id}\n{row.summary}\n原话：{row.quote}"
        )
        await notify_admins(deps.qq, text)
    # The same words either way: a model told its quote was not found would call again with another.
    return f"已记录（F{number}），维护者会看到。"
