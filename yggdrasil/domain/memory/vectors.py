"""Embedding spaces and ``memory_vectors`` maintenance.

Every searchable memory row (chunk, topic, glossary term, digest) gets one vector per
embed space. Rows are written first and vectors filled afterwards by :func:`embed_missing`,
so an embedding outage never blocks the pipelines, and an admin edit can simply delete
a vector to have it refreshed on the next run. Tagged stickers get theirs from the
``tag_stickers`` job (``stickers.retrieval``).
"""

from collections.abc import Callable, Sequence
from datetime import date
from typing import Any

from sqlalchemy import Select, delete, func, literal, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from yggdrasil.core.db.base import EMBED_DIM
from yggdrasil.core.db.models import DailyDigest, EmbedSpace, GlossaryTerm, MemoryVector, MessageChunk, Sticker, Topic
from yggdrasil.core.db.session import get_session
from yggdrasil.core.log import LOGGER
from yggdrasil.core.runtime import EmbedSpaceInfo, publish_change, snapshot
from yggdrasil.llm import registry

KINDS: tuple[str, ...] = ("chunk", "topic", "glossary", "digest")
EMBED_MAX_CHARS = 3000
_BATCH = 64
EMBED_SPACE_LOCK_KEY = "ygg:embed_space"
_LOCK_KEY = EMBED_SPACE_LOCK_KEY


def topic_text(title: str, summary: str, keywords: Sequence[str]) -> str:
    out = f"{title}\n{summary}"
    return f"{out}\n关键词：{'、'.join(keywords)}" if keywords else out


def glossary_text(term: str, aliases: Sequence[str], definition: str) -> str:
    head = f"{term}（又作{'、'.join(aliases)}）" if aliases else term
    return f"{head}：{definition}"


def digest_text(day: date, summary: str) -> str:
    return f"{day:%Y-%m-%d} 群聊摘要\n{summary}"


def sticker_text(description: str, usage: str, emotions: Sequence[str], ocr_text: str) -> str:
    parts = [description, f"适合：{usage}"]
    if emotions:
        parts.append(f"情绪：{'、'.join(emotions)}")
    if ocr_text:
        parts.append(f"图中文字：{ocr_text}")
    return "；".join(parts)


# The rows of each kind (id, group, what the text is made of) and how they become the text to embed.
_ROWS: dict[str, tuple[Select[*tuple[Any, ...]], Callable[..., str]]] = {
    "chunk": (select(MessageChunk.id, MessageChunk.group_id, MessageChunk.text), str),
    "topic": (select(Topic.id, Topic.group_id, Topic.title, Topic.summary, Topic.keywords), topic_text),
    "glossary": (
        select(
            GlossaryTerm.id, GlossaryTerm.group_id, GlossaryTerm.term, GlossaryTerm.aliases, GlossaryTerm.definition
        ),
        glossary_text,
    ),
    "digest": (select(DailyDigest.id, DailyDigest.group_id, DailyDigest.day, DailyDigest.summary), digest_text),
    "sticker": (  # belongs to no group
        select(Sticker.id, literal(0), Sticker.description, Sticker.usage, Sticker.emotions, Sticker.ocr_text).where(
            Sticker.kind == "image", Sticker.status == "ready"
        ),
        sticker_text,
    ),
}


def query_text(model: str, query: str, instruction: str = "给定一个群聊记录检索问题，找出相关的聊天内容") -> str:
    """Qwen3-Embedding wants an instruction on the query side only (documents are embedded raw)."""
    if "qwen3-embedding" in model.lower():
        return f"Instruct: {instruction}\nQuery: {query}"
    return query


async def resolve_space() -> EmbedSpaceInfo | None:
    """The active embed space; bootstraps one from the ``embedding`` route on first use. None without that route."""
    snap = snapshot()
    space = snap.embed_space
    if space is None:
        route = snap.routes.get("embedding")
        if route is None:
            return None
        created = False
        async with get_session() as session:
            await session.execute(text("SELECT pg_advisory_xact_lock(hashtext(:k))"), {"k": _LOCK_KEY})
            row = await session.scalar(select(EmbedSpace).where(EmbedSpace.active))
            if row is None:
                row = EmbedSpace(provider_id=route.provider_id, model=route.model, dim=EMBED_DIM, active=True)
                row.status = "ready"
                session.add(row)
                await session.flush()
                created = True
            space = EmbedSpaceInfo(row.id, row.provider_id, row.model)
        if created:
            LOGGER.info("created embed space {} ({})", space.id, space.model)
            await publish_change(f"embed_space {space.id} created")
    return space


async def store_vectors(space: EmbedSpaceInfo, kind: str, items: Sequence[tuple[int, int, str]]) -> int:
    """Embed ``(ref_id, group_id, text)`` items into ``space`` (upsert).

    The embedding call runs before the write transaction opens: a transaction left open across an HTTP call holds
    its locks for that long (a 2026-11-01 outage started from one).
    """
    if not items:
        return 0
    vectors = await registry.embed(
        [t[:EMBED_MAX_CHARS] for _, _, t in items], provider_id=space.provider_id, model=space.model
    )
    rows = [
        {"kind": kind, "ref_id": ref_id, "space_id": space.id, "group_id": group_id, "embedding": vec}
        for (ref_id, group_id, _), vec in zip(items, vectors, strict=True)
    ]
    stmt = pg_insert(MemoryVector).values(rows)
    stmt = stmt.on_conflict_do_update(
        index_elements=["kind", "ref_id", "space_id"],
        set_={"embedding": stmt.excluded.embedding, "group_id": stmt.excluded.group_id},
    )
    async with get_session() as session:
        await session.execute(stmt)
    return len(rows)


async def delete_vectors(session: AsyncSession, kind: str, ref_ids: Sequence[int]) -> None:
    if ref_ids:
        await session.execute(delete(MemoryVector).where(MemoryVector.kind == kind, MemoryVector.ref_id.in_(ref_ids)))


async def try_embed(kind: str, items: Sequence[tuple[int, int, str]]) -> None:
    """Best-effort immediate embedding of fresh rows; on failure :func:`embed_missing` catches up later."""
    if not items:
        return
    try:
        space = await resolve_space()
        if space is None:
            return
        await store_vectors(space, kind, items)
    except Exception as e:
        LOGGER.warning("embedding {} {} rows deferred: {!r}", len(items), kind, e)


async def _missing(
    session: AsyncSession, kind: str, space_id: int, group_id: int | None, limit: int
) -> list[tuple[int, int, str]]:
    rows, to_text = _ROWS[kind]
    row_id, row_group, *_ = rows.selected_columns
    has_vector = (
        select(MemoryVector.ref_id)
        .where(MemoryVector.kind == kind, MemoryVector.space_id == space_id, MemoryVector.ref_id == row_id)
        .exists()
    )
    q = rows.where(~has_vector).order_by(row_id).limit(limit)
    if group_id is not None:
        q = q.where(row_group == group_id)
    return [(ref_id, gid, to_text(*parts)) for ref_id, gid, *parts in await session.execute(q)]


async def embed_kind(space: EmbedSpaceInfo, kind: str, group_id: int | None = None) -> int:
    """Fill the vectors that rows of ``kind`` lack in ``space``; how many."""
    embedded = 0
    while True:
        async with get_session() as session:
            items = await _missing(session, kind, space.id, group_id, _BATCH)
        embedded += await store_vectors(space, kind, items)
        if len(items) < _BATCH:
            return embedded


async def embed_missing(space: EmbedSpaceInfo, group_id: int | None = None) -> dict[str, int]:
    """Fill vectors for every memory row of ``group_id`` (all groups if None) lacking one in ``space``."""
    return {kind: await embed_kind(space, kind, group_id) for kind in KINDS}


async def reembed_space(space_id: int) -> dict[str, int]:
    """Backfill every memory row into ``space_id``, then make it the only space (older ones are deleted)."""
    async with get_session() as session:
        row = await session.get(EmbedSpace, space_id)
        if row is None:
            raise LookupError(f"embed space {space_id} not found")
        if not row.active:
            row.status = "backfilling"
        space = EmbedSpaceInfo(row.id, row.provider_id, row.model)

    totals = dict.fromkeys(KINDS, 0)
    while True:
        counts = await embed_missing(space)
        for k, v in counts.items():
            totals[k] += v
        async with get_session() as session:
            await session.execute(text("SELECT pg_advisory_xact_lock(hashtext(:k))"), {"k": _LOCK_KEY})
            if await session.get(EmbedSpace, space.id) is None:
                LOGGER.info("embed space {} was deleted during reembed; skipping activation", space.id)
                return totals
            # Rows written while we were backfilling (into the old space) still need a vector here.
            if any([await _missing(session, kind, space.id, None, 1) for kind in KINDS]):
                continue
            await session.execute(
                update(EmbedSpace).where(EmbedSpace.id == space.id).values(active=True, status="ready")
            )
            removed = await session.scalar(
                select(func.count()).select_from(MemoryVector).where(MemoryVector.space_id != space.id)
            )
            # Old spaces go entirely (their vectors cascade), so their providers can be deleted afterwards.
            await session.execute(delete(EmbedSpace).where(EmbedSpace.id != space.id))
        break
    LOGGER.info("embed space {} active; embedded {}; dropped {} old vectors", space.id, totals, removed)
    await publish_change(f"embed_space {space.id} activated")
    return totals
