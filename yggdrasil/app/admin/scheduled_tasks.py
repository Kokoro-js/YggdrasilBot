"""Admin API for one-shot scheduled tasks (``scheduled_tasks``): list and cancel pending tasks."""

from datetime import UTC, datetime
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Query
from pydantic import BaseModel
from sqlalchemy import ColumnElement, func, select

from yggdrasil.app.admin.auth import Actor
from yggdrasil.app.admin.common import Page
from yggdrasil.core.audit import Conflict, audited_write, not_found
from yggdrasil.core.db.models import ScheduledTask
from yggdrasil.core.db.session import get_session
from yggdrasil.domain.schedule.runner import poke

router = APIRouter(prefix="/scheduled-tasks", tags=["scheduled-tasks"])

ScheduledTaskMode = Literal["remind", "followup"]
ScheduledTaskStatus = Literal["pending", "running", "done", "cancelled", "expired", "failed"]


class ScheduledTaskOut(BaseModel):
    id: int
    created_at: datetime
    group_id: int | None
    user_id: int
    trigger_qq_message_id: int | None
    mode: ScheduledTaskMode
    title: str
    prompt: str
    fire_at: datetime
    next_attempt_at: datetime
    attempts: int
    status: ScheduledTaskStatus
    created_invocation_id: UUID | None
    fired_invocation_id: UUID | None
    claimed_at: datetime | None
    fired_at: datetime | None
    cancelled_at: datetime | None
    cancelled_by: str | None
    error: str | None


def _out(row: ScheduledTask) -> ScheduledTaskOut:
    return ScheduledTaskOut(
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


@router.get("")
async def list_scheduled_tasks(
    status: ScheduledTaskStatus | None = None,
    mode: ScheduledTaskMode | None = None,
    group_id: int | None = None,
    user_id: int | None = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> Page[ScheduledTaskOut]:
    """List scheduled tasks; pending queue is sorted soonest-first, otherwise newest-first."""
    cond: list[ColumnElement[bool]] = []
    if status:
        cond.append(ScheduledTask.status == status)
    if mode:
        cond.append(ScheduledTask.mode == mode)
    if group_id is not None:
        cond.append(ScheduledTask.group_id == group_id)
    if user_id is not None:
        cond.append(ScheduledTask.user_id == user_id)

    order = (
        (ScheduledTask.fire_at.asc(), ScheduledTask.id.asc())
        if status == "pending"
        else (ScheduledTask.created_at.desc(), ScheduledTask.id.desc())
    )
    async with get_session() as s:
        total = await s.scalar(select(func.count()).select_from(ScheduledTask).where(*cond)) or 0
        rows = list(await s.scalars(select(ScheduledTask).where(*cond).order_by(*order).limit(limit).offset(offset)))
    return Page[ScheduledTaskOut](items=[_out(r) for r in rows], total=total)


@router.post("/{task_id}/cancel")
async def cancel_scheduled_task(task_id: int, actor: Actor) -> ScheduledTaskOut:
    """Cancel a pending scheduled task."""
    async with audited_write(actor, "scheduled_task", "cancel", task_id, reload=False) as c:
        row = await c.session.scalar(select(ScheduledTask).where(ScheduledTask.id == task_id).with_for_update())
        if row is None:
            raise not_found("定时任务")
        if row.status != "pending":
            raise Conflict(f"定时任务 T{task_id} 当前状态为 {row.status}，无法取消")
        row.status = "cancelled"
        row.cancelled_at = datetime.now(UTC)
        row.cancelled_by = actor
        await c.session.flush()
        out = _out(row)
    poke()
    return out
