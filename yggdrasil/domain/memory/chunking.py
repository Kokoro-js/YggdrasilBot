"""Conversation chunks: the unit of vector search over raw history.

Messages are cut into chunks at time gaps and size limits. The trailing chunk stays
open until its last message is older than the gap, so a conversation in progress is
re-chunked on a later run instead of being split mid-way.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import delete, select, update

from yggdrasil.core.db.models import Message, MessageChunk
from yggdrasil.core.db.session import get_session
from yggdrasil.core.runtime import snapshot
from yggdrasil.domain.chat.history import VIEW_COLUMNS, MessageView
from yggdrasil.domain.chat.people import People
from yggdrasil.domain.memory.common import format_line, people_for, pipeline_state
from yggdrasil.domain.memory.vectors import delete_vectors

PIPELINE = "chunk"
BATCH = 2000
RECALL_LOOKBACK = timedelta(days=7)


@dataclass(slots=True)
class ChunkPlan:
    chunks: list[dict[str, Any]] = field(default_factory=list)  # ``chunk_values`` of each
    # Id of the last message not belonging to the open tail; None if nothing was consumed.
    watermark: int | None = None


def chunk_values(messages: Sequence[MessageView], lines: Sequence[str]) -> dict[str, Any]:
    """The ``message_chunks`` columns of a chunk of these id-ordered messages, each rendered as its line."""
    return {
        "first_msg_id": messages[0].id,
        "last_msg_id": messages[-1].id,
        "start_at": min(m.sent_at for m in messages),
        "end_at": max(m.sent_at for m in messages),
        "msg_count": len(messages),
        "text": "\n".join(lines),
    }


def split_chunks(
    messages: Sequence[MessageView],
    people: People,
    *,
    gap: timedelta,
    max_messages: int,
    max_chars: int,
    now: datetime,
    more_pending: bool = False,
) -> ChunkPlan:
    """Cut id-ordered, non-recalled messages into closed chunks.

    A chunk ends when the next message is more than ``gap`` later, or when adding it would
    exceed ``max_messages`` / ``max_chars``. The last chunk is closed only if nothing follows
    (``more_pending`` False) and its last message is older than ``gap`` relative to ``now``.
    Messages with empty text are skipped.
    """
    plan = ChunkPlan()
    current: list[tuple[int, MessageView, str]] = []  # (index in input, message, line)
    chars = 0

    def close() -> None:
        plan.chunks.append(chunk_values([m for _, m, _ in current], [line for _, _, line in current]))

    for i, m in enumerate(messages):
        if not m.text.strip():
            continue
        line = format_line(m, people)[:max_chars]
        if current and (
            m.sent_at - current[-1][1].sent_at > gap
            or len(current) >= max_messages
            or chars + len(line) + 1 > max_chars
        ):
            close()
            current, chars = [], 0
        current.append((i, m, line))
        chars += len(line) + 1
    if current and not more_pending and now - current[-1][1].sent_at > gap:
        close()
        current = []
    # Everything before the open tail is consumed (including skipped empty messages).
    if current:
        first_open = current[0][0]
        plan.watermark = messages[first_open - 1].id if first_open > 0 else None
    elif messages:
        plan.watermark = messages[-1].id
    return plan


async def _rechunk_recalled(group_id: int, checked_at: datetime) -> int:
    """Rebuild chunks containing messages recalled since ``checked_at``; returns chunks touched.

    Reads, the name lookup and the writes use separate transactions: ``people_for`` opens its own session and must not
    wait on a lock while this one holds ``messages`` open.
    """
    async with get_session() as session:
        q = select(Message.id).where(
            Message.group_id == group_id,
            Message.recalled.is_(True),
            Message.recalled_at > checked_at,
            Message.sent_at >= checked_at - RECALL_LOOKBACK,
        )
        recalled_ids = list((await session.scalars(q)).all())
        if not recalled_ids:
            return 0
        chunks: dict[int, MessageChunk] = {}
        for mid in recalled_ids:
            for c in await session.scalars(
                select(MessageChunk).where(
                    MessageChunk.group_id == group_id,
                    MessageChunk.first_msg_id <= mid,
                    MessageChunk.last_msg_id >= mid,
                )
            ):
                chunks[c.id] = c
        kept: dict[int, list[MessageView]] = {}
        for c in chunks.values():
            rows = await session.execute(
                select(*VIEW_COLUMNS)
                .where(
                    Message.group_id == group_id,
                    Message.recalled.is_(False),
                    Message.id.between(c.first_msg_id, c.last_msg_id),
                    Message.sent_at.between(c.start_at, c.end_at),
                )
                .order_by(Message.id)
            )
            kept[c.id] = [MessageView(*r) for r in rows if r.plain_text.strip()]
    bot_name = snapshot().settings(group_id).persona.name
    people = await people_for(group_id, [v for views in kept.values() for v in views], bot_name=bot_name)
    async with get_session() as session:
        for chunk_id, views in kept.items():
            await delete_vectors(session, "chunk", [chunk_id])
            if not views:
                await session.execute(delete(MessageChunk).where(MessageChunk.id == chunk_id))
                continue
            await session.execute(
                update(MessageChunk)
                .where(MessageChunk.id == chunk_id)
                .values(**chunk_values(views, [format_line(v, people) for v in views]))
            )
    return len(kept)


async def chunk_group(group_id: int, *, now: datetime | None = None) -> dict[str, int]:
    """Persist newly closed chunks for one group and rebuild chunks hit by recalls.

    Vectors are filled afterwards by :func:`yggdrasil.domain.memory.vectors.embed_missing`.
    """
    mem = snapshot().settings(group_id).memory
    gap = timedelta(minutes=mem.chunk_gap_minutes)
    created = 0
    while True:
        started = now or datetime.now(UTC)
        # Read, look up names, then write: people_for opens its own session, so it must not run while this read
        # transaction holds messages (a pending DDL lock between the two deadlocked the job on 2026-11-01).
        async with get_session() as session:
            st = await pipeline_state(session, PIPELINE, group_id)
            watermark = st.last_msg_id
            rows = await session.execute(
                select(*VIEW_COLUMNS)
                .where(Message.group_id == group_id, Message.recalled.is_(False), Message.id > watermark)
                .order_by(Message.id)
                .limit(BATCH)
            )
            views = [MessageView(*r) for r in rows]
        people = await people_for(group_id, views, bot_name=snapshot().settings(group_id).persona.name)
        plan = split_chunks(
            views,
            people,
            gap=gap,
            max_messages=mem.chunk_max_messages,
            max_chars=mem.chunk_max_chars,
            now=started,
            more_pending=len(views) == BATCH,
        )
        async with get_session() as session:
            session.add_all(MessageChunk(group_id=group_id, **values) for values in plan.chunks)
            if plan.watermark is not None:
                st = await pipeline_state(session, PIPELINE, group_id)
                st.last_msg_id = plan.watermark
        created += len(plan.chunks)
        if len(views) < BATCH or plan.watermark is None:
            break

    async with get_session() as session:
        checked = (await pipeline_state(session, PIPELINE, group_id)).state.get("recall_checked_at")
    started = datetime.now(UTC)
    # On the first run every chunk was just built without recalled messages.
    rebuilt = await _rechunk_recalled(group_id, datetime.fromisoformat(checked)) if checked else 0
    async with get_session() as session:
        st = await pipeline_state(session, PIPELINE, group_id)
        st.state = {**st.state, "recall_checked_at": started.isoformat()}
    return {"created": created, "rebuilt": rebuilt}
