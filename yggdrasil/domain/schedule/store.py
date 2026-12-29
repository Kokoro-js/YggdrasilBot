"""Postgres storage and time parsing for one-shot scheduled tasks (``scheduled_tasks``)."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID
from zoneinfo import ZoneInfo

from sqlalchemy import ColumnElement, func, select, text, update

from yggdrasil.core.db.models import ScheduledTask
from yggdrasil.core.db.session import get_session
from yggdrasil.core.errors import ToolError

type Role = Literal["member", "admin", "owner", "superuser"]
type TaskMode = Literal["remind", "followup"]
type TaskStatus = Literal["pending", "running", "done", "cancelled", "expired", "failed"]

TZ = ZoneInfo("Asia/Shanghai")
MIN_DELAY_S = 60
MAX_DELAY_S = 30 * 86400
TITLE_MAX_CHARS = 200
PROMPT_MAX_CHARS = 2000
MAX_PENDING_PER_USER = 3
MAX_PENDING_PER_GROUP = 10
MAX_PENDING_SUPERUSER = 30
GRACE_PERIOD = timedelta(hours=1)
STALE_RUNNING_AGE = timedelta(minutes=15)
MAX_ATTEMPTS = 3
DEFER_BACKOFF = timedelta(seconds=30)

# Namespaced advisory lock domain (arbitrary 32-bit constant) for atomic limit checks across parallel tool calls.
_ADVISORY_DOMAIN_USER = 0x53434855  # "SCHU"
_ADVISORY_DOMAIN_GROUP = 0x53434847  # "SCHG"


@dataclass(frozen=True, slots=True)
class TaskRecord:
    """Detached snapshot of one ``scheduled_tasks`` row."""

    id: int
    created_at: datetime
    group_id: int | None
    user_id: int
    trigger_qq_message_id: int | None
    mode: TaskMode
    title: str
    prompt: str
    fire_at: datetime
    next_attempt_at: datetime
    attempts: int
    status: TaskStatus
    created_invocation_id: UUID | None
    fired_invocation_id: UUID | None
    claimed_at: datetime | None
    fired_at: datetime | None
    cancelled_at: datetime | None
    cancelled_by: str | None
    error: str | None

    @property
    def label(self) -> str:
        return f"T{self.id}"


def _to_record(row: ScheduledTask) -> TaskRecord:
    return TaskRecord(
        id=row.id,
        created_at=row.created_at,
        group_id=row.group_id,
        user_id=row.user_id,
        trigger_qq_message_id=row.trigger_qq_message_id,
        mode=row.mode,  # type: ignore[arg-type]
        title=row.title,
        prompt=row.prompt,
        fire_at=row.fire_at,
        next_attempt_at=row.next_attempt_at,
        attempts=row.attempts,
        status=row.status,  # type: ignore[arg-type]
        created_invocation_id=row.created_invocation_id,
        fired_invocation_id=row.fired_invocation_id,
        claimed_at=row.claimed_at,
        fired_at=row.fired_at,
        cancelled_at=row.cancelled_at,
        cancelled_by=row.cancelled_by,
        error=row.error,
    )


def format_bj(dt: datetime) -> str:
    """Format ``dt`` in Beijing time (Asia/Shanghai)."""
    return dt.astimezone(TZ).strftime("%Y-%m-%d %H:%M:%S")


def format_delta(seconds: float) -> str:
    """Human-readable Chinese duration for confirmation replies."""
    total = max(round(seconds), 0)
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    parts: list[str] = []
    if days:
        parts.append(f"{days} 天")
    if hours:
        parts.append(f"{hours} 小时")
    if minutes:
        parts.append(f"{minutes} 分钟")
    if secs and not days and not hours:
        parts.append(f"{secs} 秒")
    return "".join(parts) or "不到 1 秒"


def resolve_fire_at(*, delay_seconds: int | None, fire_at: str | None, now: datetime | None = None) -> datetime:
    """Validate and resolve either ``delay_seconds`` or ISO-8601 ``fire_at`` (naive -> Asia/Shanghai) into UTC."""
    current = (now or datetime.now(UTC)).astimezone(UTC)
    if (delay_seconds is None) == (fire_at is None or not fire_at.strip()):
        raise ToolError("delay_seconds 和 fire_at 必须且只能提供一个")
    if delay_seconds is not None:
        if delay_seconds < MIN_DELAY_S:
            raise ToolError(f"定时时间太短，至少需要 {MIN_DELAY_S} 秒（1 分钟）后")
        if delay_seconds > MAX_DELAY_S:
            raise ToolError("定时时间太长，最多支持 30 天以内")
        return current + timedelta(seconds=delay_seconds)

    raw = (fire_at or "").strip()
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ToolError(f"fire_at 格式不正确：{raw!r}（请用北京时间 ISO 格式，例如 2026-12-18T09:00）") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=TZ)
    target = parsed.astimezone(UTC)
    delta = (target - current).total_seconds()
    if delta < MIN_DELAY_S:
        raise ToolError(f"定时时间必须至少在当前时间（北京时间 {format_bj(current)}）的 {MIN_DELAY_S} 秒之后")
    if delta > MAX_DELAY_S:
        raise ToolError("定时时间太长，最多支持 30 天以内")
    return target


def parse_task_id(raw: str | int) -> int:
    """Parse ``T12`` / ``t12`` / ``12`` into integer task id."""
    if isinstance(raw, int):
        if raw <= 0:
            raise ToolError("任务编号必须为正整数（如 T12）")
        return raw
    cleaned = raw.strip().lstrip("#").lstrip("Tt")
    if not cleaned.isdigit() or (tid := int(cleaned)) <= 0:
        raise ToolError(f"无法识别的任务编号：{raw!r}（请使用形如 T12 的编号）")
    return tid


def _lock_key(val: int) -> int:
    # Fold 64-bit QQ ids cleanly into signed 32-bit int for pg_advisory_xact_lock(int, int).
    folded = (val ^ (val >> 32)) & 0xFFFFFFFF
    return folded - 0x100000000 if folded >= 0x80000000 else folded


async def create_task(
    *,
    group_id: int | None,
    user_id: int,
    trigger_qq_message_id: int | None,
    mode: TaskMode,
    title: str,
    prompt: str,
    fire_at: datetime,
    created_invocation_id: UUID | None,
    superuser: bool = False,
) -> TaskRecord:
    """Persist a new pending task while atomically enforcing per-user and per-group caps."""
    title = title.strip()[:TITLE_MAX_CHARS]
    prompt = prompt.strip()[:PROMPT_MAX_CHARS]
    if not title:
        raise ToolError("title 不能为空")
    if mode == "followup" and not prompt:
        raise ToolError("mode=followup 时 prompt 不能为空，请写清到点要查什么和完整背景")

    target_utc = fire_at.astimezone(UTC)
    user_cap = MAX_PENDING_SUPERUSER if superuser else MAX_PENDING_PER_USER

    async with get_session() as session:
        # Serialize concurrent creations per user and per group (always group then user to avoid deadlock).
        if group_id is not None:
            await session.execute(select(func.pg_advisory_xact_lock(_ADVISORY_DOMAIN_GROUP, _lock_key(group_id))))
        await session.execute(select(func.pg_advisory_xact_lock(_ADVISORY_DOMAIN_USER, _lock_key(user_id))))

        active_statuses = ("pending", "running")
        user_count = int(
            await session.scalar(
                select(func.count(ScheduledTask.id)).where(
                    ScheduledTask.user_id == user_id,
                    ScheduledTask.status.in_(active_statuses),
                )
            )
            or 0
        )
        if user_count >= user_cap:
            raise ToolError(f"你当前已有 {user_count} 个未执行的定时任务（上限 {user_cap} 个），请先取消不需要的任务")

        if group_id is not None and not superuser:
            group_count = int(
                await session.scalar(
                    select(func.count(ScheduledTask.id)).where(
                        ScheduledTask.group_id == group_id,
                        ScheduledTask.status.in_(active_statuses),
                    )
                )
                or 0
            )
            if group_count >= MAX_PENDING_PER_GROUP:
                raise ToolError(
                    f"本群当前已有 {group_count} 个未执行的定时任务（上限 {MAX_PENDING_PER_GROUP} 个），请稍后再设"
                )

        row = ScheduledTask(
            group_id=group_id,
            user_id=user_id,
            trigger_qq_message_id=trigger_qq_message_id,
            mode=mode,
            title=title,
            prompt=prompt if mode == "followup" else "",
            fire_at=target_utc,
            next_attempt_at=target_utc,
            status="pending",
            created_invocation_id=created_invocation_id,
        )
        session.add(row)
        await session.flush()
        await session.refresh(row)
        return _to_record(row)


async def list_tasks(
    *,
    group_id: int | None,
    user_id: int,
    role: Role,
    include_recent: bool = False,
) -> tuple[list[TaskRecord], list[TaskRecord]]:
    """Return ``(active, recent_finished)`` scoped to this chat.

    Members see only their own tasks; group admins/owners and superusers see all tasks in the group.
    In private chat (``group_id is None``), lists that superuser's private tasks.
    """
    scope_conds: list[ColumnElement[bool]] = (
        [ScheduledTask.group_id == group_id] if group_id is not None else [ScheduledTask.group_id.is_(None)]
    )
    if group_id is None or role == "member":
        scope_conds.append(ScheduledTask.user_id == user_id)

    async with get_session() as session:
        active_rows = list(
            await session.scalars(
                select(ScheduledTask)
                .where(*scope_conds, ScheduledTask.status.in_(("pending", "running")))
                .order_by(ScheduledTask.fire_at.asc())
                .limit(50)
            )
        )
        recent_rows: list[ScheduledTask] = []
        if include_recent:
            recent_rows = list(
                await session.scalars(
                    select(ScheduledTask)
                    .where(*scope_conds, ScheduledTask.status.notin_(("pending", "running")))
                    .order_by(ScheduledTask.created_at.desc())
                    .limit(10)
                )
            )
    return [_to_record(r) for r in active_rows], [_to_record(r) for r in recent_rows]


async def cancel_task(
    *,
    task_id: int,
    group_id: int | None,
    user_id: int,
    role: Role,
) -> TaskRecord:
    """Cancel a pending task if the caller is authorized (requester, or admin/owner/superuser in the same group)."""
    async with get_session() as session:
        row = await session.scalar(select(ScheduledTask).where(ScheduledTask.id == task_id).with_for_update())
        if row is None or row.group_id != group_id:
            raise ToolError(f"当前聊天里找不到定时任务 T{task_id}")
        if row.user_id != user_id and (group_id is None or role == "member"):
            raise ToolError(f"你没有权限取消 T{task_id}（只有发起人或群管理员可以取消）")
        if row.status == "running":
            raise ToolError(f"T{task_id} 正在执行中，无法取消")
        if row.status != "pending":
            raise ToolError(f"T{task_id} 当前状态为 {row.status}，不需要取消")
        now = datetime.now(UTC)
        row.status = "cancelled"
        row.cancelled_at = now
        row.cancelled_by = f"qq:{user_id}"
        await session.flush()
        return _to_record(row)


async def expire_overdue(*, now: datetime | None = None) -> int:
    """Mark pending tasks whose ``fire_at`` is older than ``GRACE_PERIOD`` as ``expired``."""
    current = (now or datetime.now(UTC)).astimezone(UTC)
    cutoff = current - GRACE_PERIOD
    async with get_session() as session:
        result = await session.execute(
            update(ScheduledTask)
            .where(ScheduledTask.status == "pending", ScheduledTask.fire_at < cutoff)
            .values(status="expired", error="已超过宽限时间（1 小时）未执行")
        )
        return int(result.rowcount or 0)  # pyright: ignore[reportAttributeAccessIssue]


async def claim_due(*, limit: int = 8, now: datetime | None = None) -> list[TaskRecord]:
    """Atomically claim up to ``limit`` due pending tasks (``FOR UPDATE SKIP LOCKED``)."""
    current = (now or datetime.now(UTC)).astimezone(UTC)
    async with get_session() as session:
        rows = list(
            await session.scalars(
                select(ScheduledTask)
                .where(ScheduledTask.status == "pending", ScheduledTask.next_attempt_at <= current)
                .order_by(ScheduledTask.next_attempt_at.asc())
                .limit(limit)
                .with_for_update(skip_locked=True)
            )
        )
        for row in rows:
            row.status = "running"
            row.claimed_at = current
        await session.flush()
        return [_to_record(r) for r in rows]


async def next_due_at() -> datetime | None:
    """Earliest ``next_attempt_at`` among pending tasks, or None when the queue is empty."""
    async with get_session() as session:
        return await session.scalar(
            select(func.min(ScheduledTask.next_attempt_at)).where(ScheduledTask.status == "pending")
        )


async def finish_task(
    task_id: int,
    *,
    status: Literal["done", "failed", "cancelled"],
    fired_invocation_id: UUID | None = None,
    error: str | None = None,
    cancelled_by: str | None = None,
) -> None:
    now = datetime.now(UTC)
    values: dict[str, object] = {"status": status, "error": error[:500] if error else None}
    if fired_invocation_id is not None:
        values["fired_invocation_id"] = fired_invocation_id
    if status == "done":
        values["fired_at"] = now
    elif status == "cancelled":
        values["cancelled_at"] = now
        values["cancelled_by"] = cancelled_by or "system"
    async with get_session() as session:
        await session.execute(update(ScheduledTask).where(ScheduledTask.id == task_id).values(**values))


async def defer_task(
    task_id: int,
    *,
    fire_at: datetime,
    attempts: int,
    burn_attempt: bool,
    reason: str,
    backoff: timedelta = DEFER_BACKOFF,
) -> Literal["pending", "expired", "failed"]:
    """Re-queue a claimed task for retry, or terminate it if past grace window or retry cap."""
    now = datetime.now(UTC)
    next_attempts = attempts + 1 if burn_attempt else attempts
    if now >= fire_at + GRACE_PERIOD:
        await finish_task(task_id, status="failed", error=f"超出宽限时间仍未完成：{reason}")
        return "expired"
    if burn_attempt and next_attempts >= MAX_ATTEMPTS:
        await finish_task(task_id, status="failed", error=f"重试 {next_attempts} 次后失败：{reason}")
        return "failed"
    next_at = min(now + backoff, fire_at + GRACE_PERIOD)
    async with get_session() as session:
        await session.execute(
            update(ScheduledTask)
            .where(ScheduledTask.id == task_id)
            .values(
                status="pending",
                attempts=next_attempts,
                next_attempt_at=next_at,
                claimed_at=None,
                error=reason[:500],
            )
        )
    return "pending"


async def recover_stale(*, older_than: timedelta = STALE_RUNNING_AGE) -> int:
    """Mark orphaned ``running`` tasks older than ``older_than`` as ``failed`` (safe across rolling updates)."""
    cutoff = datetime.now(UTC) - older_than
    async with get_session() as session:
        result = await session.execute(
            update(ScheduledTask)
            .where(
                ScheduledTask.status == "running",
                ScheduledTask.claimed_at.is_not(None),
                ScheduledTask.claimed_at < cutoff,
            )
            .values(status="failed", error="进程异常退出，任务执行中断")
        )
        return int(result.rowcount or 0)  # pyright: ignore[reportAttributeAccessIssue]


async def pending_count() -> int:
    async with get_session() as session:
        return int(
            await session.scalar(
                select(func.count(ScheduledTask.id)).where(
                    ScheduledTask.status == "pending",
                    text("fire_at >= now() - interval '1 hour'"),
                )
            )
            or 0
        )
