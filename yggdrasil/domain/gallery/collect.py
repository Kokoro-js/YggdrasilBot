"""Which message carried which picture, and the pictures themselves, downloaded while QQ still has them.

Runs in the bot process, which holds the QQ connection that renews an expired link. The ingest writer's hook records
the pictures of each batch of messages in the batch's own transaction, new ones as ``pending``; ``fetch_forever``
downloads what is pending, newest first. The table is the queue, so a restart loses nothing and ``backfill`` only has
to add rows.

A picture without a content sha1 has no stable identity and is skipped (0.5 % of the photos in prod).
"""

import asyncio
from collections.abc import AsyncIterator, Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import case, func, or_, select, tuple_, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from yggdrasil.core.db.models import ChatImage, ChatImageBlob, ChatImageSighting, Message
from yggdrasil.core.db.session import get_session
from yggdrasil.core.log import LOGGER
from yggdrasil.core.runtime import snapshot
from yggdrasil.domain.chat.writer import IncomingMessage
from yggdrasil.domain.gallery import TASK
from yggdrasil.domain.gallery.pictures import Unreadable, shrink
from yggdrasil.domain.media import IMAGE_MAX_DOWNLOAD, MediaTooLarge, media_bytes
from yggdrasil.domain.media.handles import Handle
from yggdrasil.qq import client
from yggdrasil.qq.client import QQ
from yggdrasil.qq.segments import Segment

TOO_LARGE = "too_large"
UNREADABLE = "unreadable"
_CONCURRENCY = 3
_BATCH = 24
_IDLE_S = 60.0  # how often to look for retries that are due when no new picture comes in
_MAX_ATTEMPTS = 4
_RETRY = timedelta(minutes=5)  # doubled after every attempt
_PAGE = 500


@dataclass(frozen=True, slots=True)
class Seen:
    """One picture in one message."""

    sha1: str
    ref: str
    url: str
    sticker: bool
    group_id: int
    qq_message_id: int
    sent_at: datetime


@dataclass(frozen=True, slots=True)
class _Pending:
    id: int
    ref: str
    url: str
    attempts: int


def pictures(segments: Iterable[Segment], group_id: int, qq_message_id: int, sent_at: datetime) -> list[Seen]:
    out = []
    for segment in segments:
        data = segment.get("data") or {}
        if segment.get("type") != "image" or not data.get("sha1"):
            continue
        ref, url = str(data.get("ref") or ""), str(data.get("url") or "")
        sha1 = str(data["sha1"]).lower()
        out.append(Seen(sha1, ref, url, bool(data.get("sticker")), group_id, qq_message_id, sent_at))
    return out


async def record(session: AsyncSession, seen: Sequence[Seen]) -> None:
    """Store the pictures and the messages that carried them. A picture QQ or the cache no longer had becomes pending
    again when a newer message brings it back; recording the same message twice changes nothing."""
    newest: dict[str, Seen] = {}
    oldest: dict[str, datetime] = {}
    for s in seen:
        oldest[s.sha1] = min(oldest.get(s.sha1, s.sent_at), s.sent_at)
        if s.sha1 not in newest or s.sent_at >= newest[s.sha1].sent_at:
            newest[s.sha1] = s
    if not newest:
        return
    rows = [
        {
            "sha1": s.sha1,
            "ref": s.ref,
            "url": s.url,
            "status": "sticker" if s.sticker else "pending",
            "first_seen": oldest[s.sha1],
            "last_seen": s.sent_at,
        }
        for _, s in sorted(newest.items())  # one lock order for the live writer and a backfill
    ]
    stmt = insert(ChatImage).values(rows)
    new, newer = stmt.excluded, stmt.excluded.last_seen > ChatImage.last_seen
    again = newer & ChatImage.status.in_(("evicted", "failed"))
    upsert = stmt.on_conflict_do_update(
        index_elements=["sha1"],
        set_={
            "ref": case((newer, new.ref), else_=ChatImage.ref),
            "url": case((newer, new.url), else_=ChatImage.url),
            "status": case((again, "pending"), else_=ChatImage.status),
            "attempts": case((again, 0), else_=ChatImage.attempts),
            "retry_at": case((again, None), else_=ChatImage.retry_at),
            "first_seen": func.least(ChatImage.first_seen, new.first_seen),
            "last_seen": func.greatest(ChatImage.last_seen, new.last_seen),
        },
    ).returning(ChatImage.sha1, ChatImage.id)
    ids = {row.sha1: row.id for row in await session.execute(upsert)}
    sightings = {
        (ids[s.sha1], s.group_id, s.qq_message_id, s.sent_at): s.sticker for s in seen
    }  # a message may carry a picture twice
    await session.execute(
        insert(ChatImageSighting)
        .values(
            [
                {"image_id": i, "group_id": g, "qq_message_id": m, "sent_at": at, "sticker": sticker}
                for (i, g, m, at), sticker in sightings.items()
            ]
        )
        .on_conflict_do_nothing()
    )


class Fetcher:
    """Downloads the pending pictures into the cache."""

    def __init__(self) -> None:
        self._wake = asyncio.Event()

    def wake(self) -> None:
        self._wake.set()

    async def run(self) -> None:
        while True:
            self._wake.clear()
            busy = False
            try:
                busy = await self.fetch_batch() > 0
            except Exception:
                LOGGER.exception("fetching chat pictures failed")
            if not busy:
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=_IDLE_S)
                except TimeoutError:
                    pass

    async def fetch_batch(self) -> int:
        """Try the newest pending pictures that are due; how many it tried. None without a QQ connection: no link
        could be renewed, and an attempt would count."""
        qq = client.connected()
        if qq is None:
            return 0
        due = or_(ChatImage.retry_at.is_(None), ChatImage.retry_at <= func.now())
        stmt = (
            select(ChatImage.id, ChatImage.ref, ChatImage.url, ChatImage.attempts)
            .where(ChatImage.status == "pending", due)
            .order_by(ChatImage.last_seen.desc())
            .limit(_BATCH)
        )
        async with get_session() as session:
            pending = [_Pending(*row) for row in (await session.execute(stmt)).all()]
        slots = asyncio.Semaphore(_CONCURRENCY)

        async def one(item: _Pending) -> None:
            async with slots:
                await _fetch(qq, item)

        await asyncio.gather(*(one(item) for item in pending))
        return len(pending)


async def _fetch(qq: QQ, item: _Pending) -> None:
    handle = Handle("img", "image", {"ref": item.ref, "url": item.url})
    try:
        blob, _ = await media_bytes(qq, None, 0, handle, IMAGE_MAX_DOWNLOAD)
        copy = await asyncio.to_thread(shrink, blob)
    except MediaTooLarge:
        values = {"status": "failed", "error": TOO_LARGE}
    except Unreadable:
        values = {"status": "failed", "error": UNREADABLE}
    except Exception as e:
        attempts = item.attempts + 1
        values = {"attempts": attempts, "error": f"{type(e).__name__}: {e}"[:300]}
        if attempts >= _MAX_ATTEMPTS:
            values["status"] = "failed"
        else:
            values["retry_at"] = datetime.now(UTC) + _RETRY * 2**item.attempts
    else:
        values = {"status": "cached", "error": "", "attempts": 0, "retry_at": None}
        values |= {"width": copy.width, "height": copy.height, "frames": copy.frames}
        stored = insert(ChatImageBlob).values(image_id=item.id, size=len(copy.data), data=copy.data)
        async with get_session() as session:
            await session.execute(stored.on_conflict_do_nothing())
            await session.execute(update(ChatImage).where(ChatImage.id == item.id).values(**values))
        return
    LOGGER.warning("chat picture {} not fetched: {}", item.id, values["error"])
    async with get_session() as session:
        await session.execute(update(ChatImage).where(ChatImage.id == item.id).values(**values))


FETCHER = Fetcher()


async def ingest_hook(session: AsyncSession, batch: list[IncomingMessage]) -> Callable[[], None] | None:
    """IngestWriter flush hook: record the members' pictures inside the batch transaction, fetch them after it."""
    if TASK not in snapshot().routes:
        return None
    seen = [p for m in batch if not m.is_self for p in pictures(m.segments, m.group_id, m.qq_message_id, m.sent_at)]
    if not seen:
        return None
    await record(session, seen)
    return FETCHER.wake


async def _stored_pictures(photos_since: datetime) -> AsyncIterator[list[Seen]]:
    """The pictures in the stored messages, oldest first, a page at a time: photos sent after ``photos_since`` and
    every sticker (the originals of stickers are kept, so their age does not matter)."""
    after: tuple[datetime, int] | None = None
    image = or_(
        Message.segments.contains([{"type": "image", "data": {"sticker": True}}]),
        (Message.sent_at >= photos_since) & Message.segments.contains([{"type": "image"}]),
    )
    while True:
        stmt = select(Message.id, Message.segments, Message.group_id, Message.qq_message_id, Message.sent_at)
        stmt = stmt.where(image, Message.is_self.is_(False), Message.recalled.is_(False))
        if after is not None:
            stmt = stmt.where(tuple_(Message.sent_at, Message.id) > after)
        async with get_session() as session:
            rows = (await session.execute(stmt.order_by(Message.sent_at, Message.id).limit(_PAGE))).all()
        if not rows:
            return
        after = (rows[-1].sent_at, rows[-1].id)
        found = [p for r in rows for p in pictures(r.segments, r.group_id, r.qq_message_id, r.sent_at)]
        yield [p for p in found if p.sticker or p.sent_at >= photos_since]


async def backfill(days: int) -> AsyncIterator[int]:
    """Record the pictures of the messages stored already: the photos of the last ``days`` days (QQ has deleted the
    older ones) and every sticker. Yields how many were recorded so far. Safe to repeat."""
    total = 0
    async for page in _stored_pictures(datetime.now(UTC) - timedelta(days=days)):
        async with get_session() as session:
            await record(session, page)
        total += len(page)
        yield total
