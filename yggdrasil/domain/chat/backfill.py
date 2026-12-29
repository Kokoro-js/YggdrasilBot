"""Import recent group history via ``QQ.history`` (throttled), and keep a message known only from a quote."""

import asyncio
import time
from collections.abc import Callable
from datetime import UTC, datetime

from sqlalchemy import select, update

from yggdrasil.core.audit import audited_write
from yggdrasil.core.db.models import Group, Message
from yggdrasil.core.db.session import get_session
from yggdrasil.core.log import LOGGER
from yggdrasil.core.runtime import snapshot
from yggdrasil.domain.chat.writer import WRITER, IncomingMessage
from yggdrasil.qq import client as qq_client
from yggdrasil.qq import model as qq_model

_PAGE = 50
_PAUSE_S = 1.5
QUOTED_MAX_AGE_S = 7 * 86400
_running: dict[int, asyncio.Task] = {}


def request_backfill(group_id: int, *, before: datetime | None = None) -> bool:
    """Start a background backfill; False if one is already running for the group."""
    task = _running.get(group_id)
    if task and not task.done():
        return False
    task = asyncio.create_task(backfill(group_id, before=before), name=f"backfill-{group_id}")
    task.add_done_callback(_failed)
    _running[group_id] = task
    return True


async def start_backfill(group_id: int, actor: str) -> bool:
    """:func:`request_backfill` on behalf of ``actor``, for the audit log."""
    if not request_backfill(group_id):
        return False
    async with audited_write(actor, "group", "backfill", group_id):
        pass
    return True


def _failed(task: asyncio.Task[int]) -> None:
    """Nobody awaits a backfill: say so when one died, or the gap it was to fill stays unnoticed."""
    if not task.cancelled() and (error := task.exception()) is not None:
        LOGGER.opt(exception=error).error("{} failed", task.get_name())


async def _stored(group_id: int, page: list[qq_model.Message], self_id: int) -> Callable[[qq_model.Message], bool]:
    """Tells which of ``page``'s messages are stored already, from the rows sent in the page's own span.

    Only that span is read: a group's whole history does not fit in memory, and a protocol's message ids repeat over
    time, so an id counts only next to its send time. Ids are protocol-native (Milky seq, OneBot hash): history
    stored through another protocol (or endpoint) carries other ids, so a message is also matched by sender + send
    second. Our own sends are stamped locally: allow ±1s.
    """
    times = [m.time for m in page]
    start, end = datetime.fromtimestamp(min(times) - 2, UTC), datetime.fromtimestamp(max(times) + 2, UTC)
    async with get_session() as session:
        rows = (
            await session.execute(
                select(Message.qq_message_id, Message.user_id, Message.sent_at).where(
                    Message.group_id == group_id, Message.sent_at.between(start, end)
                )
            )
        ).all()
    known_ids = {r.qq_message_id for r in rows}
    known_at = {(r.user_id, int(r.sent_at.timestamp())) for r in rows}

    def stored(m: qq_model.Message) -> bool:
        drift = (-1, 0, 1) if m.sender.user_id == self_id else (0,)
        return m.message_id in known_ids or any((m.sender.user_id, m.time + d) in known_at for d in drift)

    return stored


def _row(group_id: int, m: qq_model.Message, self_id: int) -> IncomingMessage:
    return IncomingMessage(
        group_id=group_id,
        user_id=m.sender.user_id,
        qq_message_id=m.message_id,
        message_seq=m.seq,
        sent_at=datetime.fromtimestamp(m.time, UTC),
        sender_name=m.sender.name,
        segments=m.segments,
        is_self=m.sender.user_id == self_id,
    )


async def keep_quoted(group_id: int, quoted: qq_model.Message, self_id: int) -> bool:
    """Store ``quoted``, a message known only from the quote in a reply to it (``Incoming.reply_from_quote``), unless
    it is stored already; whether it was. Only a recent one: a quote of something old says nothing about a gap in
    what the bot has, and would stand alone in a month of its own."""
    if not quoted.sender.user_id or time.time() - quoted.time > QUOTED_MAX_AGE_S:
        return False
    await WRITER.flush()  # the quoted message may have arrived a moment ago
    if (await _stored(group_id, [quoted], self_id))(quoted):
        return False
    WRITER.submit(_row(group_id, quoted, self_id))
    LOGGER.info("kept message {} in group {}: known only from a quote", quoted.message_id, group_id)
    return True


async def backfill(group_id: int, *, before: datetime | None = None) -> int:
    """Import up to ``memory.backfill_messages`` of history, skipping what is stored.

    With ``before`` it is a catch-up after a reconnect: only messages sent before then (newer ones
    arrive live), stopping at the first page that reaches stored history.
    """
    qq = qq_client.connected()
    if qq is None:
        LOGGER.warning("backfill {}: no bot connected", group_id)
        return 0
    target = snapshot().settings(group_id).memory.backfill_messages
    await WRITER.flush()  # what just arrived live is stored before the first page is compared with the table
    seen: set[int] = set()
    imported = 0
    cursor: int | None = None
    oldest_time: int | None = None
    while len(seen) < target:
        try:
            history = await qq.history(group_id, before=cursor, limit=_PAGE)
        except qq_model.QQError as e:
            LOGGER.warning("backfill {} page failed: {}", group_id, e)
            break
        batch = [m for m in history if m.message_id not in seen]
        if not batch:
            break
        stored = await _stored(group_id, batch, qq.self_id)
        reached_known = False
        for m in batch:
            seen.add(m.message_id)
            if stored(m):
                reached_known = True
                continue
            if not m.sender.user_id:
                continue
            if before is not None and m.time >= before.timestamp():
                continue
            WRITER.submit(_row(group_id, m, qq.self_id))
            imported += 1
        oldest = min(batch, key=lambda m: m.time)
        if (oldest_time is not None and oldest.time >= oldest_time) or (before is not None and reached_known):
            break
        cursor, oldest_time = oldest.message_id, oldest.time
        await WRITER.flush()
        await asyncio.sleep(_PAUSE_S)
    await WRITER.flush()
    if before is None:
        async with get_session() as session:
            await session.execute(
                update(Group).where(Group.group_id == group_id).values(backfilled_at=datetime.now(UTC))
            )
    LOGGER.info("backfill {}: imported {} messages ({} scanned)", group_id, imported, len(seen))
    return imported
