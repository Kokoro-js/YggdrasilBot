"""Batched persistence of group messages (10k+/day) plus recall marking.

One queue for all groups, written in batches. A batch that fails because the database is away goes back whole and is
tried again; one that fails over what a row holds is halved until that row stands alone, which is then dropped with an
error (it can never be stored, and kept at the head of the queue it stopped ingestion for every group: prod,
2026-11, a NUL in a group card).
"""

import asyncio
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import DBAPIError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from yggdrasil.core.db.models import Message, UserAlias
from yggdrasil.core.db.partitions import confirm_months, ensure_month
from yggdrasil.core.db.session import get_session
from yggdrasil.core.log import LOGGER
from yggdrasil.core.metrics import MESSAGES_DROPPED, MESSAGES_INGESTED
from yggdrasil.qq.normalize import normalize

type PostCommit = Callable[[], None]
type FlushHook = Callable[[AsyncSession, list["IncomingMessage"]], Awaitable[PostCommit | None]]


@dataclass(slots=True)
class IncomingMessage:
    group_id: int
    user_id: int
    qq_message_id: int
    message_seq: int | None
    sent_at: datetime
    sender_name: str
    segments: list[dict[str, Any]]
    is_self: bool = False


# Postgres text and jsonb reject NUL. SnowLuma passes some group cards through as raw protobuf
# bytes (e.g. "\x12\nName | \n\x0c\n\nsuffix\x10\x00"); a name never contains control characters.
_NAME_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def clean_sender_name(name: str) -> str:
    return _NAME_CONTROL.sub("", name).strip()


def strip_nul(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, dict):
        return {k: strip_nul(v) for k, v in value.items()}
    if isinstance(value, list):
        return [strip_nul(v) for v in value]
    return value


def _kind(segments: list[dict[str, Any]]) -> str:
    types = {s.get("type") for s in segments}
    for kind in ("forward", "file", "image", "market_face", "record", "video", "light_app"):
        if kind in types:
            return kind
    return "text"


class IngestWriter:
    def __init__(
        self, flush_interval: float = 1.0, max_batch: int = 200, *, hooks: Sequence[FlushHook] | None = None
    ) -> None:
        self._queue: list[IncomingMessage] = []
        self._lock = asyncio.Lock()
        self._wake = asyncio.Event()
        self._flush_interval = flush_interval
        self._max_batch = max_batch
        self._hooks: list[FlushHook] = list(hooks or ())

    def register_hook(self, hook: FlushHook) -> None:
        """Register a flush hook run inside the write transaction, returning an optional post-commit callback."""
        if hook not in self._hooks:
            self._hooks.append(hook)

    def reset(self) -> None:
        """Drop any queued messages without writing (for test isolation)."""
        self._queue.clear()
        self._wake.clear()

    def submit(self, msg: IncomingMessage) -> None:
        self._queue.append(msg)
        MESSAGES_INGESTED.add(1, {"group": str(msg.group_id), "kind": _kind(msg.segments)})
        if len(self._queue) >= self._max_batch:
            self._wake.set()

    async def run(self) -> None:
        while True:
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=self._flush_interval)
            except TimeoutError:
                pass
            self._wake.clear()
            try:
                await self.flush()
            except asyncio.CancelledError:
                raise
            except Exception:
                LOGGER.exception("ingest flush failed; {} messages kept for retry", len(self._queue))

    @property
    def pending(self) -> int:
        """Messages waiting to be stored: a few between flushes, growing while the database refuses them."""
        return len(self._queue)

    async def flush(self) -> int:
        """Store what is queued; the number stored. Raises when the database is away, with the queue as it was."""
        async with self._lock:
            if not self._queue:
                return 0
            todo, self._queue = [self._queue], []  # a stack: the batch to try next is last
            stored = 0
            while todo:
                batch = todo.pop()
                try:
                    await self._write(batch)
                except BaseException as e:
                    if not _row_fault(e):
                        self._queue[:0] = [m for part in (batch, *reversed(todo)) for m in part]  # in order, to retry
                        raise
                    if len(batch) > 1:
                        half = len(batch) // 2
                        todo += [batch[half:], batch[:half]]
                        continue
                    [m] = batch
                    MESSAGES_DROPPED.add(1, {"group": str(m.group_id)})
                    LOGGER.opt(exception=e).error(
                        "ingest dropped message {} of {} in group {} (sent {}): it cannot be stored",
                        m.qq_message_id,
                        m.user_id,
                        m.group_id,
                        m.sent_at.isoformat(),
                    )
                else:
                    stored += len(batch)
            return stored

    async def settle(self) -> None:
        """``flush`` for a reader that wants the latest messages stored before it looks: it goes on without them when
        the flush fails, which the writer's own loop reports and retries."""
        try:
            await self.flush()
        except Exception as e:
            LOGGER.warning("flush before a read failed, reading what is stored: {!r}", e)

    async def _write(self, batch: list[IncomingMessage]) -> None:
        rows, aliases, cleaned = [], {}, []
        for m in batch:
            segments = strip_nul(m.segments)
            norm = normalize(segments)
            name = clean_sender_name(m.sender_name)
            cleaned.append(replace(m, segments=segments, sender_name=name))
            rows.append(
                {
                    "sent_at": m.sent_at,
                    "group_id": m.group_id,
                    "user_id": m.user_id,
                    "qq_message_id": m.qq_message_id,
                    "message_seq": m.message_seq,
                    "reply_to_qq_id": norm.reply_to,
                    "sender_name": name,
                    "plain_text": norm.text,
                    "segments": segments,
                    "is_self": m.is_self,
                }
            )
            if name and not m.is_self:
                aliases[(m.group_id, m.user_id, name)] = m.sent_at
        after: list[PostCommit] = []
        async with get_session() as session:
            conn = await session.connection()
            months = {r["sent_at"].replace(day=1, hour=0, minute=0, second=0, microsecond=0) for r in rows}
            made = [await ensure_month(conn, month) for month in months]
            await session.execute(insert(Message), rows)
            if aliases:
                stmt = insert(UserAlias).values(
                    [{"group_id": g, "user_id": u, "name": n, "last_seen": t} for (g, u, n), t in aliases.items()]
                )
                await session.execute(
                    stmt.on_conflict_do_update(
                        index_elements=["group_id", "user_id", "name"], set_={"last_seen": stmt.excluded.last_seen}
                    )
                )
            for hook in self._hooks:
                if (cb := await hook(session, cleaned)) is not None:
                    after.append(cb)
        confirm_months(made)  # only now: a rolled-back transaction takes the new partition with it
        for cb in after:
            cb()

    async def mark_recalled(self, group_id: int, qq_message_id: int) -> None:
        await self.flush()
        async with get_session() as session:
            # Recent window only: qq ids repeat over long periods.
            result = await session.execute(
                update(Message)
                .where(
                    Message.group_id == group_id,
                    Message.qq_message_id == qq_message_id,
                    Message.sent_at > func.now() - text("interval '7 days'"),
                )
                .values(recalled=True, recalled_at=datetime.now(UTC))
                .returning(Message.id)
            )
            ids = [r[0] for r in result]
            if ids:
                # Topics containing the message get recomputed by the next consolidation pass.
                await session.execute(
                    text(
                        "UPDATE topics SET dirty = true WHERE id IN "
                        "(SELECT topic_id FROM topic_messages WHERE message_id = ANY(:ids))"
                    ),
                    {"ids": ids},
                )


def _row_fault(error: BaseException) -> bool:
    """Whether a batch failed over what one of its rows holds, which no retry cures: Postgres calling the data bad
    (SQLSTATE class 22: an encoding it rejects, a value out of range), or our own handling of the row raising."""
    if isinstance(error, DBAPIError):
        return str(getattr(error.orig, "sqlstate", None) or "").startswith("22")
    return isinstance(error, Exception) and not isinstance(error, SQLAlchemyError | OSError | TimeoutError)


WRITER = IngestWriter()
