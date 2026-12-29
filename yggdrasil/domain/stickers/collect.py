"""Sticker collection in the bot process: record each sticker sighting and save the image while its link is fresh.

A custom sticker (an ``image`` segment with ``sticker`` set) is identified by its content sha1 (``image.sha1``, the
same under every protocol); one without a sha1 has no stable identity and is skipped. A market face is identified by
``"<emoji_package_id>:<emoji_id>"`` and sent by id, so it needs no image.

QQ image links expire (the rkey rotates roughly hourly), so a custom sticker's image is downloaded right after the
message is stored; if the link already fails, the protocol refreshes it from the segment's ``ref``
(``QQ.media_url``). A later sighting retries stickers whose download failed (except oversized ones).
"""

import asyncio
import io
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import httpx
from PIL import Image
from sqlalchemy import Update, delete, func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from yggdrasil.core.db.models import Sticker, StickerBlob, StickerUsage, TranscriptBlob
from yggdrasil.core.db.session import get_session
from yggdrasil.core.errors import ToolError
from yggdrasil.core.log import LOGGER
from yggdrasil.domain.chat.writer import IncomingMessage
from yggdrasil.domain.media import download
from yggdrasil.domain.transcript.notes import blob_id
from yggdrasil.qq import client
from yggdrasil.qq.segments import Segment

MAX_BYTES = 5 * 1024 * 1024
TOO_LARGE = "too_large"
_CONCURRENCY = 4

type UsageKey = tuple[str, str, int]
"""(kind, ref, group_id)."""


@dataclass(slots=True)
class Sighting:
    """One distinct sticker seen in a batch of messages."""

    kind: str
    ref: str
    summary: str
    url: str = ""  # image: the download link from the newest sighting
    media_ref: str = ""  # image: the segment's ``ref``, to refresh the link
    emoji_id: str | None = None
    package_id: str | None = None
    key: str = ""


@dataclass(frozen=True, slots=True)
class PendingFetch:
    sticker_id: int
    url: str
    media_ref: str


def sighting(segment: Segment) -> Sighting | None:
    """The sticker in a segment, or ``None`` if it is not one."""
    data = segment.get("data") or {}
    summary = str(data.get("summary") or "").strip("[]")
    match segment.get("type"):
        case "market_face" if data.get("emoji_id") and data.get("emoji_package_id"):
            package, emoji = str(data["emoji_package_id"]), str(data["emoji_id"])
            key = str(data.get("key") or "")
            return Sighting("mface", f"{package}:{emoji}", summary, emoji_id=emoji, package_id=package, key=key)
        case "image" if data.get("sticker") and data.get("sha1"):
            ref = str(data["sha1"]).lower()
            return Sighting("image", ref, summary, url=str(data.get("url") or ""), media_ref=str(data.get("ref") or ""))
    return None


async def record(
    session: AsyncSession, seen: dict[tuple[str, str], Sighting], usage: Counter[UsageKey]
) -> list[PendingFetch]:
    """Upsert the batch's stickers and per-group counts; returns the images that still need downloading."""
    counts = Counter[tuple[str, str]]()
    for (kind, ref, _group), n in usage.items():
        counts[kind, ref] += n
    stmt = insert(Sticker).values(
        [
            {
                "kind": s.kind,
                "ref": s.ref,
                "summary": s.summary,
                "emoji_id": s.emoji_id,
                "package_id": s.package_id,
                "key": s.key,
                "status": "fetching" if s.kind == "image" else "ready",
                "seen_count": counts[k],
            }
            for k, s in seen.items()
        ]
    )
    upsert = stmt.on_conflict_do_update(
        index_elements=["kind", "ref"],
        set_={
            "seen_count": Sticker.seen_count + stmt.excluded.seen_count,
            "last_seen": func.now(),
            "summary": stmt.excluded.summary,
            "key": stmt.excluded.key,
        },
    ).returning(Sticker.id, Sticker.kind, Sticker.ref, Sticker.status, Sticker.error)
    rows = (await session.execute(upsert)).all()
    ids = {(kind, ref): sid for sid, kind, ref, _, _ in rows}
    usage_stmt = insert(StickerUsage).values(
        [{"sticker_id": ids[kind, ref], "group_id": g, "count": n} for (kind, ref, g), n in usage.items()]
    )
    await session.execute(
        usage_stmt.on_conflict_do_update(
            index_elements=["sticker_id", "group_id"],
            set_={"count": StickerUsage.count + usage_stmt.excluded.count, "last_seen": func.now()},
        )
    )
    # A failed download is retried with the newer link; an oversized image is not worth fetching again.
    unfetched = [
        (sid, kind, ref)
        for sid, kind, ref, status, error in rows
        if kind == "image" and status in ("fetching", "failed") and error != TOO_LARGE
    ]
    if not unfetched:
        return []
    blob_ids = select(StickerBlob.sticker_id).where(StickerBlob.sticker_id.in_([sid for sid, _, _ in unfetched]))
    have_blob = set((await session.scalars(blob_ids)).all())
    return [
        PendingFetch(sid, seen[kind, ref].url, seen[kind, ref].media_ref)
        for sid, kind, ref in unfetched
        if sid not in have_blob
    ]


class Collector:
    """Downloads sticker images in the background, a few at a time, one task per sticker."""

    def __init__(self) -> None:
        self._sem = asyncio.Semaphore(_CONCURRENCY)
        self._inflight: set[int] = set()
        self._tasks: set[asyncio.Task[None]] = set()

    def schedule(self, items: list[PendingFetch]) -> None:
        for item in items:
            if item.sticker_id in self._inflight:
                continue
            self._inflight.add(item.sticker_id)
            task = asyncio.create_task(self._fetch(item), name=f"sticker-fetch-{item.sticker_id}")
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def drain(self) -> None:
        """Wait for scheduled downloads (tests, shutdown)."""
        while self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _fetch(self, item: PendingFetch) -> None:
        try:
            async with self._sem:
                blob = await fetch_image(item)
                mime, width, height, frames = await asyncio.to_thread(inspect_image, blob)
            async with get_session() as session:
                await session.execute(
                    insert(StickerBlob).values(sticker_id=item.sticker_id, data=blob).on_conflict_do_nothing()
                )
                # A run may have shown it before it was collected: from now on this is the copy.
                await session.execute(delete(TranscriptBlob).where(TranscriptBlob.sha256 == blob_id(blob)))
                await session.execute(
                    _unfetched(item.sticker_id).values(
                        status="untagged",
                        error="",
                        mime=mime,
                        size_bytes=len(blob),
                        width=width,
                        height=height,
                        frames=frames,
                    )
                )
        except Exception as exc:
            LOGGER.warning("sticker {} download failed: {!r}", item.sticker_id, exc)
            error = TOO_LARGE if isinstance(exc, ToolError) else f"download: {exc}"[:300]
            async with get_session() as session:
                await session.execute(_unfetched(item.sticker_id).values(status="failed", error=error))
        finally:
            self._inflight.discard(item.sticker_id)


def _unfetched(sticker_id: int) -> Update:
    return update(Sticker).where(Sticker.id == sticker_id, Sticker.status.in_(("fetching", "failed")))


async def fetch_image(item: PendingFetch) -> bytes:
    """The sticker image; asks the protocol for a fresh link when the stored one no longer works."""
    if item.url:
        try:
            return await download(item.url, MAX_BYTES)
        except httpx.HTTPStatusError as exc:
            if not 400 <= exc.response.status_code < 500:
                raise
    if not item.media_ref:
        raise RuntimeError("link expired and the sticker has no ref to refresh it")
    qq = client.connected()
    if qq is None:
        raise RuntimeError("link expired and no QQ connection to refresh it")
    segment = {"type": "image", "data": {"ref": item.media_ref, "url": item.url}}
    fresh = await qq.media_url(segment, group_id=None, user_id=0)
    if not fresh or fresh == item.url:
        raise RuntimeError("link expired and could not be refreshed")
    return await download(fresh, MAX_BYTES)


def inspect_image(blob: bytes) -> tuple[str, int, int, int]:
    """(mime, width, height, frames); raises for data that is not an image."""
    with Image.open(io.BytesIO(blob)) as img:
        mime = Image.MIME.get(img.format or "", "")
        if not mime:
            raise ValueError(f"unsupported image format {img.format!r}")
        return mime, img.width, img.height, int(getattr(img, "n_frames", 1))


COLLECTOR = Collector()


async def ingest_hook(session: AsyncSession, batch: list[IncomingMessage]) -> Callable[[], None] | None:
    """IngestWriter flush hook: record sticker sightings inside the batch transaction and schedule fetches after."""
    stickers: dict[tuple[str, str], Sighting] = {}
    usage = Counter[UsageKey]()
    for m in batch:
        if m.is_self:
            continue
        for segment in m.segments:
            if (s := sighting(segment)) is not None:
                stickers[s.kind, s.ref] = s
                usage[s.kind, s.ref, m.group_id] += 1
    if not stickers:
        return None
    pending = await record(session, stickers, usage)
    return lambda: COLLECTOR.schedule(pending)
