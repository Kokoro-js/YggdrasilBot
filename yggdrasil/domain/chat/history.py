"""What a group said, as stored: read around a time, a message or a QQ id. Recalled messages are left out."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import Row, and_, select, tuple_
from sqlalchemy.dialects.postgresql import distinct_on
from sqlalchemy.orm import aliased

from yggdrasil.core.db.models import Message
from yggdrasil.core.db.session import get_session

RECENT_CAP = 300
QQ_ID_LOOKBACK = timedelta(days=7)


@dataclass(frozen=True, slots=True)
class MessageView:
    id: int
    qq_message_id: int
    sent_at: datetime
    user_id: int
    sender_name: str
    text: str
    reply_to_qq_id: int | None
    is_self: bool
    segments: list[dict[str, Any]] | None = None  # loaded by the chat-history readers (CHAT_COLUMNS) only


VIEW_COLUMNS = (
    Message.id,
    Message.qq_message_id,
    Message.sent_at,
    Message.user_id,
    Message.sender_name,
    Message.plain_text,
    Message.reply_to_qq_id,
    Message.is_self,
)
# Readers whose output the agent sees: the raw segments too, so attachments can get handles.
CHAT_COLUMNS = (*VIEW_COLUMNS, Message.segments)


def _view(row: Row[Any] | Sequence[Any]) -> MessageView:
    return MessageView(*row)


def _visible(group_id: int) -> tuple[Any, ...]:
    return (Message.group_id == group_id, Message.recalled.is_(False))


async def recent_messages(
    group_id: int, *, limit: int = 40, minutes: int = 0, since: datetime | None = None
) -> list[MessageView]:
    """The last ``limit`` messages, extended to everything from the last ``minutes`` minutes
    (capped at 300), none sent before ``since``. Chronological."""
    newest_first = select(*CHAT_COLUMNS).where(*_visible(group_id)).order_by(Message.sent_at.desc(), Message.id.desc())
    if since is not None:
        newest_first = newest_first.where(Message.sent_at >= since)
    async with get_session() as session:
        rows = list((await session.execute(newest_first.limit(limit))).all()) if limit > 0 else []
        if minutes > 0:
            window = datetime.now(UTC) - timedelta(minutes=minutes)
            windowed = await session.execute(newest_first.where(Message.sent_at >= window).limit(RECENT_CAP))
            seen = {r[0] for r in rows}
            rows.extend(r for r in windowed.all() if r[0] not in seen)
    views = sorted((_view(r) for r in rows), key=lambda v: (v.sent_at, v.id))
    return views[-max(limit, RECENT_CAP) :]


async def messages_around(group_id: int, message_id: int, before: int = 10, after: int = 10) -> list[MessageView]:
    """Context window around a message (included unless recalled). Chronological."""
    async with get_session() as session:
        anchor = await session.scalar(
            select(Message.sent_at).where(Message.id == message_id, Message.group_id == group_id)
        )
        if anchor is None:
            return []
        key = tuple_(Message.sent_at, Message.id)
        base = select(*CHAT_COLUMNS).where(*_visible(group_id))
        older = await session.execute(
            base.where(key < tuple_(anchor, message_id))
            .order_by(Message.sent_at.desc(), Message.id.desc())
            .limit(before)
        )
        newer = await session.execute(
            base.where(key >= tuple_(anchor, message_id)).order_by(Message.sent_at, Message.id).limit(after + 1)
        )
        rows = [*reversed(older.all()), *newer.all()]
    return [_view(r) for r in rows]


async def messages_after(
    group_id: int, after_id: int | None, since: datetime, *, limit: int = RECENT_CAP
) -> list[MessageView]:
    """The newest ``limit`` messages sent since ``since`` and newer than ``#after_id`` (when given). Chronological."""
    query = select(*CHAT_COLUMNS).where(*_visible(group_id), Message.sent_at >= since)
    if after_id is not None:
        query = query.where(Message.id > after_id)
    async with get_session() as session:
        rows = await session.execute(query.order_by(Message.sent_at.desc(), Message.id.desc()).limit(limit))
    return sorted(map(_view, rows), key=lambda v: (v.sent_at, v.id))


async def find_by_qq_id(group_id: int, qq_message_id: int) -> MessageView | None:
    """Resolve a QQ message id (OneBot ids are hashes that repeat over time, so only the last 7 days are searched)."""
    return (await find_by_qq_ids(group_id, [qq_message_id])).get(qq_message_id)


async def find_by_qq_ids(group_id: int, qq_message_ids: Collection[int]) -> dict[int, MessageView]:
    """:func:`find_by_qq_id` for many ids in one query: the newest message for each id found."""
    if not qq_message_ids:
        return {}
    since = datetime.now(UTC) - QQ_ID_LOOKBACK
    async with get_session() as session:
        rows = await session.execute(
            select(*CHAT_COLUMNS)
            .where(*_visible(group_id), Message.qq_message_id.in_(list(qq_message_ids)), Message.sent_at >= since)
            .order_by(Message.sent_at)
        )
    return {v.qq_message_id: v for v in map(_view, rows)}  # ascending, so the newest wins


async def message_segments(group_id: int, ids: Sequence[int]) -> dict[int, list[dict[str, Any]]]:
    """Raw segments of these messages (recalled ones left out)."""
    if not ids:
        return {}
    async with get_session() as session:
        rows = await session.execute(
            select(Message.id, Message.segments).where(*_visible(group_id), Message.id.in_(list(ids)))
        )
    return {r[0]: r[1] for r in rows}


async def replied_to(group_id: int, ids: Sequence[int]) -> dict[int, MessageView]:
    """The message each of these messages replies to, keyed by the replying message's id. QQ ids repeat over time,
    so it is the newest message with that QQ id in the 7 days before the reply; recalled ones are left out."""
    if not ids:
        return {}
    target = aliased(Message)
    stmt = (
        select(Message.id, *(getattr(target, c.key) for c in VIEW_COLUMNS))
        .join(
            target,
            and_(
                target.group_id == group_id,
                target.recalled.is_(False),
                target.qq_message_id == Message.reply_to_qq_id,
                target.sent_at.between(Message.sent_at - QQ_ID_LOOKBACK, Message.sent_at),
                target.id != Message.id,
            ),
        )
        .where(*_visible(group_id), Message.id.in_(list(ids)))
        .ext(distinct_on(Message.id))
        .order_by(Message.id, target.sent_at.desc())
    )
    async with get_session() as session:
        rows = await session.execute(stmt)
    return {r[0]: _view(r[1:]) for r in rows}
