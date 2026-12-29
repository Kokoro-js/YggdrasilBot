"""Registered worker tasks and their schedules (cron, Asia/Shanghai).

Per-group steps are isolated: one group's failure is logged and the rest still run;
the job then fails as a whole so ``ygg.job.runs{outcome="error"}`` reflects it. A Redis
lock per (job, group) keeps overlapping runs (slow LLM, several workers) from
processing the same group twice.
"""

from collections.abc import Awaitable, Callable
from typing import Any

from redis.asyncio.lock import Lock
from redis.exceptions import LockError
from sqlalchemy import text

from yggdrasil.app.worker.broker import TIMEZONE, broker
from yggdrasil.core.db.partitions import ensure_partitions
from yggdrasil.core.db.session import engine
from yggdrasil.core.kv import redis_client
from yggdrasil.core.log import LOGGER
from yggdrasil.core.runtime import snapshot
from yggdrasil.core.telemetry import TRACER
from yggdrasil.domain.events import sweep
from yggdrasil.domain.gallery import TASK as IMAGE_EMBEDDING
from yggdrasil.domain.gallery import index as gallery_index
from yggdrasil.domain.memory import vectors
from yggdrasil.domain.memory.chunking import chunk_group
from yggdrasil.domain.memory.common import memory_groups
from yggdrasil.domain.memory.curation import curate_group
from yggdrasil.domain.memory.digest import digest_group
from yggdrasil.domain.memory.glossary import define_group, mine_group
from yggdrasil.domain.memory.profiles import update_group
from yggdrasil.domain.memory.topics import consolidate_group
from yggdrasil.domain.stickers.drop import maybe_drop
from yggdrasil.domain.stickers.retrieval import embed_pending
from yggdrasil.domain.stickers.tagging import tag_pending


def _cron(expr: str) -> list[dict[str, str]]:
    return [{"cron": expr, "cron_offset": TIMEZONE}]


class GroupFailures(RuntimeError):
    def __init__(self, job: str, groups: list[int]) -> None:
        super().__init__(f"{job} failed for groups {groups}")
        self.groups = groups


def _lock(run: str, ttl: int) -> Lock:
    """Held while a job runs. Entering raises ``LockError`` when another run holds it; that it expired before the end
    is only logged."""
    return redis_client().lock(f"ygg:job:{run}", timeout=ttl, blocking=False, raise_on_release_error=False)


async def for_each_group(job: str, step: Callable[[int], Awaitable[Any]], *, lock_ttl: int = 1800) -> dict[int, Any]:
    """Run ``step`` for every memory-enabled group, isolating failures."""
    results: dict[int, Any] = {}
    failed: list[int] = []
    for group_id in memory_groups(snapshot()):
        try:
            async with _lock(f"{job}:{group_id}", lock_ttl):
                with TRACER.start_as_current_span(f"{job} group", attributes={"ygg.group_id": group_id}):
                    results[group_id] = await step(group_id)
        except LockError:
            LOGGER.info("{}: group {} is still being processed; skipped", job, group_id)
        except Exception:
            failed.append(group_id)
            LOGGER.exception("{}: group {} failed", job, group_id)
    LOGGER.info("{}: {}", job, results)
    if failed:
        raise GroupFailures(job, failed)
    return results


# Hourly at an odd minute, away from the */5 and */15 jobs; partitions are made three months ahead, so a run that gives
# up on the lock just tries again an hour later.
@broker.task(task_name="maintain_partitions", schedule=_cron("47 * * * *"))
async def maintain_partitions() -> list[str]:
    async with engine().begin() as conn:
        # Attaching a partition needs an exclusive lock on messages, and every later query on messages queues behind
        # the waiting DDL: give up quickly instead of stalling ingest and replies (2026-11-01: 90 minutes).
        await conn.execute(text("SET LOCAL lock_timeout = '3s'"))
        names = await ensure_partitions(conn, ahead=3)
    LOGGER.info("message partitions ensured: {}", names)
    return names


@broker.task(task_name="sweep_bot_events", schedule=_cron("20 3 * * *"))
async def sweep_bot_events() -> dict[str, int]:
    stats = await sweep()
    LOGGER.info("bot events swept: {}", stats)
    return stats


async def _chunk_and_embed(group_id: int) -> dict[str, int]:
    stats = await chunk_group(group_id)
    space = await vectors.resolve_space()
    if space is not None:
        stats |= await vectors.embed_missing(space, group_id)
    return stats


@broker.task(task_name="chunk_and_embed", schedule=_cron("*/5 * * * *"))
async def chunk_and_embed() -> dict[int, Any]:
    return await for_each_group("chunk_and_embed", _chunk_and_embed, lock_ttl=900)


@broker.task(task_name="consolidate_topics", schedule=_cron("*/15 * * * *"))
async def consolidate_topics() -> dict[int, Any]:
    return await for_each_group("consolidate_topics", consolidate_group, lock_ttl=3600)


# A minute after the other */5 jobs.
@broker.task(task_name="drop_stickers", schedule=_cron("1-59/5 * * * *"))
async def drop_stickers() -> dict[int, str]:
    """Maybe a sticker in each enabled group with ``sticker_drop.enabled`` (``stickers.drop``)."""
    snap = snapshot()
    results: dict[int, str] = {}
    failed: list[int] = []
    try:
        async with _lock("drop_stickers", 240):
            for group_id in sorted(snap.groups):
                if not (snap.group_enabled(group_id) and snap.settings(group_id).sticker_drop.enabled):
                    continue
                try:
                    drop = await maybe_drop(group_id)
                except Exception:
                    failed.append(group_id)
                    LOGGER.exception("drop_stickers: group {} failed", group_id)
                    continue
                results[group_id] = drop.outcome if drop.fit is None else f"{drop.outcome} fit={drop.fit:.2f}"
    except LockError:
        LOGGER.info("drop_stickers: previous run still going; skipped")
        return {}
    if any(outcome != "quiet" for outcome in results.values()):
        LOGGER.info("drop_stickers: {}", results)
    if failed:
        raise GroupFailures("drop_stickers", failed)
    return results


@broker.task(task_name="daily_digest", schedule=_cron("5 * * * *"))
async def daily_digest() -> dict[int, Any]:
    return await for_each_group("daily_digest", digest_group)


# Before update_profiles, so topics closed by then are scored and the low ones archived before profiles read them.
@broker.task(task_name="curate_memory", schedule=_cron("20 * * * *"))
async def curate_memory() -> dict[int, Any]:
    return await for_each_group("curate_memory", curate_group, lock_ttl=3600)


@broker.task(task_name="update_profiles", schedule=_cron("25 * * * *"))
async def update_profiles() -> dict[int, Any]:
    return await for_each_group("update_profiles", update_group, lock_ttl=3600)


@broker.task(task_name="mine_glossary", schedule=_cron("30 4 * * *"))
async def mine_glossary() -> dict[int, Any]:
    return await for_each_group("mine_glossary", mine_group)


@broker.task(task_name="define_glossary", schedule=_cron("0 5 * * *"))
async def define_glossary() -> dict[int, Any]:
    return await for_each_group("define_glossary", define_group)


@broker.task(task_name="tag_stickers", schedule=_cron("*/5 * * * *"))
async def tag_stickers() -> dict[str, int]:
    """Describe, tag and moderate newly collected stickers (task ``sticker``), then embed the tagged ones."""
    try:
        async with _lock("tag_stickers", 1800):
            stats = await tag_pending()
            stats |= await embed_pending()
    except LockError:
        LOGGER.info("tag_stickers: previous run still going; skipped")
        return {}
    LOGGER.info("tag_stickers: {}", stats)
    return stats


@broker.task(task_name="index_images", schedule=_cron("* * * * *"))
async def index_images() -> dict[str, int]:
    """Give new chat pictures their vectors, then keep the picture cache under ``gallery.cache_max_mb``."""
    snap = snapshot()
    if IMAGE_EMBEDDING not in snap.routes:
        return {}
    try:
        async with _lock("index_images", 1800):
            try:
                embedded = await gallery_index.embed_pending()
            finally:  # an embedding outage must not let the cache grow
                evicted = await gallery_index.evict(snap.settings().gallery.cache_max_mb * 1024 * 1024)
    except LockError:
        LOGGER.info("index_images: previous run still going; skipped")
        return {}
    stats = {"embedded": embedded, "evicted": evicted}
    if any(stats.values()):
        LOGGER.info("index_images: {}", stats)
    return stats


@broker.task(task_name="reembed_space")
async def reembed_space(space_id: int) -> dict[str, int]:
    """On demand (dashboard): embed all memory into ``space_id`` and switch to it."""
    try:
        async with _lock("reembed_space", 6 * 3600):
            return await vectors.reembed_space(space_id)
    except LockError as e:
        raise RuntimeError("another re-embedding is running") from e
