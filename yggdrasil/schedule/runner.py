"""Event-driven scheduler loop and ``remind`` delivery.

Follow-up AI runs live in ``yggdrasil.pipeline.followup`` and are wired via :func:`configure` at startup
(same pattern as ``yggdrasil.sandbox.jobs`` + ``yggdrasil.pipeline.report``) so ``yggdrasil.schedule`` stays
strictly below ``agent`` / ``execution`` / ``pipeline``.
"""

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta

from yggdrasil.core import inflight
from yggdrasil.core.log import LOGGER
from yggdrasil.delivery.send import MessageDropped, send_text
from yggdrasil.qq import client as qq_client
from yggdrasil.qq.client import QQ
from yggdrasil.qq.model import Dropped, QQError, Unconfirmed
from yggdrasil.qq.state import identity
from yggdrasil.runtime import snapshot
from yggdrasil.schedule import store
from yggdrasil.schedule.store import TaskRecord

type FollowupRunner = Callable[[QQ, TaskRecord], Awaitable[str]]

_MAX_SLEEP_S = 60.0
_MAX_CONCURRENT = 4
_QUOTE_MAX_AGE = timedelta(hours=24)

_wakeup: asyncio.Event | None = None
_sem: asyncio.Semaphore | None = None
_followup_runner: FollowupRunner | None = None


def configure(*, followup: FollowupRunner) -> None:
    """Register the pipeline callback that executes due ``mode="followup"`` tasks."""
    global _followup_runner
    _followup_runner = followup


def poke() -> None:
    """Wake the scheduler loop immediately after a task is created or modified."""
    if _wakeup is not None:
        _wakeup.set()


def _semaphore() -> asyncio.Semaphore:
    global _sem
    if _sem is None:
        _sem = asyncio.Semaphore(_MAX_CONCURRENT)
    return _sem


async def run_forever() -> None:
    """Sleep until the earliest due task (or poke / 60s safety net) and dispatch due tasks via ``inflight.track``."""
    global _wakeup
    _wakeup = asyncio.Event()
    try:
        while True:
            _wakeup.clear()
            try:
                expired = await store.expire_overdue()
                if expired:
                    LOGGER.info("expired {} overdue scheduled task(s)", expired)
                due = await store.claim_due(limit=_MAX_CONCURRENT)
                for task in due:
                    inflight.track(_run_one(task))
                next_at = await store.next_due_at()
            except asyncio.CancelledError:
                raise
            except Exception:
                LOGGER.exception("scheduled task loop tick failed")
                next_at = None
                sleep_s = 10.0
            else:
                if next_at is None:
                    sleep_s = _MAX_SLEEP_S
                else:
                    sleep_s = max(0.0, min((next_at - datetime.now(UTC)).total_seconds(), _MAX_SLEEP_S))
            if sleep_s <= 0:
                await asyncio.sleep(0.2)
                continue
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(_wakeup.wait(), timeout=sleep_s)
    finally:
        _wakeup = None


def should_quote_trigger(task: TaskRecord, *, now: datetime | None = None) -> int | None:
    """Quote the originating group message only when it is present and recent (< 24h)."""
    if task.group_id is None or not task.trigger_qq_message_id:
        return None
    current = (now or datetime.now(UTC)).astimezone(UTC)
    if current - task.created_at.astimezone(UTC) >= _QUOTE_MAX_AGE:
        return None
    return task.trigger_qq_message_id


async def send_task_text(qq: QQ, *, task: TaskRecord, text: str, mention: bool) -> None:
    """Send a plain text message for ``task``, retrying once without ``reply_to`` if QQ rejects a stale quote."""
    ident = await identity(qq)
    reply_to = should_quote_trigger(task)
    mention_id = task.user_id if (mention and task.group_id is not None) else None
    try:
        await send_text(
            qq,
            group_id=task.group_id,
            user_id=task.user_id,
            reply_to=reply_to,
            text=text,
            self_id=ident.self_id,
            nickname=ident.nickname,
            mention_user_id=mention_id,
        )
    except (Dropped, MessageDropped, Unconfirmed):
        raise
    except QQError:
        if reply_to is None:
            raise
        LOGGER.info("scheduled task {}: reply_to={} rejected, retrying without quote", task.label, reply_to)
        await send_text(
            qq,
            group_id=task.group_id,
            user_id=task.user_id,
            reply_to=None,
            text=text,
            self_id=ident.self_id,
            nickname=ident.nickname,
            mention_user_id=mention_id,
        )


def _fire_time_cancel_reason(task: TaskRecord) -> str | None:
    """Check whether ``task`` is still allowed to fire under current runtime settings, bans, and roles."""
    snap = snapshot()
    is_super = task.user_id in snap.superusers
    if task.group_id is None:
        if not is_super:
            return "发起人已不是超级管理员，私聊定时任务已取消"
        if not snap.settings().tools.schedule:
            return "定时任务功能已关闭"
        return None
    if not snap.group_enabled(task.group_id):
        return f"群 {task.group_id} 已停用"
    if not snap.settings(task.group_id).tools.schedule:
        return "本群定时任务功能已关闭"
    if not is_super and snap.banned(task.user_id, task.group_id):
        return "发起人已被封禁"
    return None


async def _run_one(task: TaskRecord) -> None:
    """Execute one claimed task under the concurrency semaphore."""
    async with _semaphore():
        try:
            await execute_task(task)
        except Exception:
            LOGGER.exception("unhandled error executing scheduled task {}", task.label)
            await store.finish_task(task.id, status="failed", error="执行时发生未预期错误")


async def execute_task(task: TaskRecord, *, qq: QQ | None = None, followup: FollowupRunner | None = None) -> str:
    """Run a single claimed ``TaskRecord``; returns its resulting status."""
    if reason := _fire_time_cancel_reason(task):
        LOGGER.info("scheduled task {} cancelled at fire time: {}", task.label, reason)
        await store.finish_task(task.id, status="cancelled", error=reason, cancelled_by="system")
        return "cancelled"

    conn = qq if qq is not None else qq_client.connected()
    if conn is None:
        status = await store.defer_task(
            task.id, fire_at=task.fire_at, attempts=task.attempts, burn_attempt=False, reason="QQ 连接暂不可用"
        )
        poke()
        return status

    if task.mode == "remind":
        return await _run_remind(conn, task)

    run_fn = followup or _followup_runner
    if run_fn is None:
        LOGGER.error("scheduled followup {} has no configured followup runner", task.label)
        await store.finish_task(task.id, status="failed", error="定时跟进执行器未初始化")
        return "failed"
    return await run_fn(conn, task)


async def _run_remind(qq: QQ, task: TaskRecord) -> str:
    try:
        await send_task_text(qq, task=task, text=f"定时提醒（{task.label}）：{task.title}", mention=True)
    except Unconfirmed:
        # Never retry Unconfirmed: QQ usually delivered the message despite missing ack.
        LOGGER.warning("scheduled remind {} unconfirmed; marking done to prevent duplicate", task.label)
        await store.finish_task(task.id, status="done", error="QQ 未返回确认回执")
        return "done"
    except (Dropped, MessageDropped) as exc:
        await store.finish_task(task.id, status="failed", error=f"消息被 QQ 拦截：{exc}")
        return "failed"
    except QQError as exc:
        LOGGER.warning("scheduled remind {} send failed: {}", task.label, exc)
        status = await store.defer_task(
            task.id, fire_at=task.fire_at, attempts=task.attempts, burn_attempt=True, reason=str(exc)
        )
        poke()
        return status
    await store.finish_task(task.id, status="done")
    return "done"
