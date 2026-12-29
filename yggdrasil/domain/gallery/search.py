"""Finding pictures by what they show."""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from sqlalchemy import ColumnElement, Integer, Select, and_, cast, func, select

from yggdrasil.core.db.models import ChatImage, ChatImageSighting, Message
from yggdrasil.core.db.session import get_session
from yggdrasil.core.errors import ToolError
from yggdrasil.domain.gallery import TASK
from yggdrasil.domain.gallery.index import embed
from yggdrasil.domain.gallery.pictures import for_embedding
from yggdrasil.llm import registry

SENT_MAX = 5  # messages listed for a picture
_QUERY_TIMEOUT_S = 30  # someone is waiting for the answer; the client's own limit is minutes, for the indexing


@dataclass(frozen=True, slots=True)
class Scope:
    """Which messages count. Recalled ones never do."""

    group_id: int | None = None
    user_id: int | None = None
    sticker: bool | None = None  # sent as a sticker (True), as a photo (False)
    since: datetime | None = None
    until: datetime | None = None

    def conditions(self) -> list[ColumnElement[bool]]:
        out: list[ColumnElement[bool]] = [Message.recalled.is_(False)]
        if self.group_id is not None:
            out.append(ChatImageSighting.group_id == self.group_id)
        if self.user_id is not None:
            out.append(Message.user_id == self.user_id)
        if self.sticker is not None:
            out.append(ChatImageSighting.sticker.is_(self.sticker))
        if self.since is not None:
            out.append(ChatImageSighting.sent_at >= self.since)
        if self.until is not None:
            out.append(ChatImageSighting.sent_at < self.until)
        return out


@dataclass(frozen=True, slots=True)
class Sent:
    """A message that carried the picture."""

    message_id: int
    group_id: int
    user_id: int
    sender_name: str
    sent_at: datetime
    text: str
    segment: dict[str, Any]


@dataclass(slots=True)
class Picture:
    id: int
    sha1: str
    status: str
    width: int | None
    height: int | None
    frames: int | None
    times: int  # messages in scope that carried it
    first_sent: datetime
    similarity: float | None  # cosine to the query; None when listed without one
    sent: list[Sent] = field(default_factory=list)  # newest first, at most SENT_MAX


async def query_vector(query: str | bytes) -> list[float]:
    """The vector of a text or a picture to search with. Raises ``TaskNotConfigured`` without a route, ``Unreadable``
    for bytes that are no picture and ``ToolError`` when the model does not answer in time."""
    item = query if isinstance(query, str) else await asyncio.to_thread(for_embedding, query)
    try:
        async with asyncio.timeout(_QUERY_TIMEOUT_S):
            [vector] = await embed([item])
    except TimeoutError as e:
        raise ToolError(f"图片向量模型 {_QUERY_TIMEOUT_S} 秒内没有响应，稍后再试") from e
    return vector


async def vector_of(image_id: int) -> list[float] | None:
    """The stored vector of a picture (None: it has none yet)."""
    stmt = select(ChatImage.embedding).where(ChatImage.id == image_id, *searchable())
    async with get_session() as session:
        return await session.scalar(stmt)


def searchable() -> tuple[ColumnElement[bool], ...]:
    """Pictures with a vector of the current model: vectors of two models cannot be compared."""
    return (ChatImage.embed_model == registry.route(TASK).model, ChatImage.embedding.is_not(None))


def similarity(vector: Sequence[float]) -> ColumnElement[float]:
    return 1 - ChatImage.embedding.cosine_distance(list(vector))


def _carried_by[S: Select[*tuple[Any, ...]]](stmt: S) -> S:
    return stmt.select_from(ChatImageSighting).join(
        Message,
        and_(
            Message.group_id == ChatImageSighting.group_id,
            Message.qq_message_id == ChatImageSighting.qq_message_id,
            Message.sent_at == ChatImageSighting.sent_at,
        ),
    )


async def find(
    scope: Scope, vector: Sequence[float] | None = None, *, floor: float = 0.0, limit: int = 8, offset: int = 0
) -> tuple[list[Picture], int]:
    """The pictures nearest to ``vector`` with at least ``floor`` similarity, nearest first, or the newest without
    one; and how many there are in all.

    The search is exact: the group's pictures are compared one by one. An HNSW index filtered afterwards would come
    back short for a small group, and 20,000 vectors take well under a second."""
    seen = (
        _carried_by(
            select(
                ChatImageSighting.image_id,
                func.count().label("times"),
                func.min(ChatImageSighting.sent_at).label("first_sent"),
                func.max(ChatImageSighting.sent_at).label("last_sent"),
            )
        )
        .where(*scope.conditions())
        .group_by(ChatImageSighting.image_id)
        .cte("seen")
    )
    columns = (ChatImage.id, ChatImage.sha1, ChatImage.status, ChatImage.width, ChatImage.height, ChatImage.frames)
    stmt = select(*columns, seen.c.times, seen.c.first_sent).join(seen, seen.c.image_id == ChatImage.id)
    if vector is None:
        stmt = stmt.add_columns(cast(None, Integer).label("similarity")).order_by(
            seen.c.last_sent.desc(), ChatImage.id.desc()
        )
    else:
        score = similarity(vector)
        stmt = stmt.add_columns(score.label("similarity")).where(*searchable(), score >= floor)
        stmt = stmt.order_by(score.desc(), ChatImage.id.desc())
    stmt = stmt.add_columns(func.count().over().label("total")).limit(limit).offset(offset)
    async with get_session() as session:
        rows = (await session.execute(stmt)).all()
        found = {r.id: Picture(*r[:-1]) for r in rows}
        if found:
            await _add_messages(session, found, scope)
    return list(found.values()), rows[0].total if rows else 0


async def _add_messages(session: Any, found: dict[int, Picture], scope: Scope) -> None:
    newest = func.row_number().over(partition_by=ChatImageSighting.image_id, order_by=Message.sent_at.desc())
    ranked = (
        _carried_by(
            select(
                ChatImageSighting.image_id,
                Message.id,
                Message.group_id,
                Message.user_id,
                Message.sender_name,
                Message.sent_at,
                Message.plain_text,
                Message.segments,
                newest.label("place"),
            )
        )
        .where(ChatImageSighting.image_id.in_(list(found)), *scope.conditions())
        .subquery()
    )
    stmt = select(ranked).where(ranked.c.place <= SENT_MAX).order_by(ranked.c.image_id, ranked.c.place)
    for r in (await session.execute(stmt)).all():
        picture = found[r.image_id]
        segment = next(s for s in r.segments if str((s.get("data") or {}).get("sha1") or "").lower() == picture.sha1)
        picture.sent.append(
            Sent(r.id, r.group_id, r.user_id, r.sender_name, r.sent_at, r.plain_text, dict(segment["data"]))
        )
