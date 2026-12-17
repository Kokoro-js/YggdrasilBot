"""Feedback members gave the bot about itself (``agent.tools.feedback``): the list and marking it handled."""

from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field
from sqlalchemy import ScalarSelect, func, select

from yggdrasil.admin.auth import Actor
from yggdrasil.admin.common import Page, change, not_found
from yggdrasil.db.models import Feedback, Invocation
from yggdrasil.db.session import get_session

router = APIRouter(prefix="/feedback", tags=["feedback"])

FeedbackKind = Literal["bug", "answer", "wish", "praise", "other"]
# ``unverified``: recorded with a quote the requester did not say (``agent.tools.feedback``); only the tool sets it.
FeedbackStatus = Literal["unverified", "open", "done", "invalid"]
HandledStatus = Literal["open", "done", "invalid"]
# QQ message ids repeat over time: the answer a remark is about went out shortly before the remark.
_ANSWER_WINDOW = timedelta(days=7)


class FeedbackOut(BaseModel):
    id: int
    created_at: datetime
    group_id: int | None
    user_id: int
    kind: str
    summary: str
    quote: str
    status: str
    note: str
    handled_by: str | None
    handled_at: datetime | None
    invocation_id: UUID | None = Field(description="记录这条反馈的那次调用")
    about_invocation_id: UUID | None = Field(description="群友回复的那条 bot 消息所属的调用（被评价的回答）")


class HandleIn(BaseModel):
    status: HandledStatus
    note: str = Field(default="", max_length=2000)


def _out(row: Feedback, about: UUID | None) -> FeedbackOut:
    return FeedbackOut(
        id=row.id,
        created_at=row.created_at,
        group_id=row.group_id,
        user_id=row.user_id,
        kind=row.kind,
        summary=row.summary,
        quote=row.quote,
        status=row.status,
        note=row.note,
        handled_by=row.handled_by,
        handled_at=row.handled_at,
        invocation_id=row.invocation_id,
        about_invocation_id=about,
    )


def _about() -> ScalarSelect[UUID]:
    """The newest run before the remark whose answer is the bot message the remark replied to."""
    return (
        select(Invocation.id)
        .where(
            Feedback.about_qq_message_id.is_not(None),
            Invocation.reply_qq_message_id == Feedback.about_qq_message_id,
            Invocation.group_id.is_not_distinct_from(Feedback.group_id),
            Invocation.created_at <= Feedback.created_at,
            Invocation.created_at > Feedback.created_at - _ANSWER_WINDOW,
        )
        .order_by(Invocation.created_at.desc())
        .limit(1)
        .correlate(Feedback)
        .scalar_subquery()
    )


@router.get("")
async def list_feedback(
    status: FeedbackStatus | None = None,
    kind: FeedbackKind | None = None,
    group_id: int | None = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> Page[FeedbackOut]:
    cond = [Feedback.status == status] if status else []
    if kind:
        cond.append(Feedback.kind == kind)
    if group_id is not None:
        cond.append(Feedback.group_id == group_id)
    async with get_session() as s:
        total = await s.scalar(select(func.count()).select_from(Feedback).where(*cond)) or 0
        rows = await s.execute(
            select(Feedback, _about())
            .where(*cond)
            .order_by(Feedback.created_at.desc(), Feedback.id.desc())
            .limit(limit)
            .offset(offset)
        )
        return Page[FeedbackOut](items=[_out(row, about) for row, about in rows.all()], total=total)


@router.post("/{feedback_id}/handle")
async def handle_feedback(feedback_id: int, body: HandleIn, actor: Actor) -> FeedbackOut:
    """Mark a row handled (``done``) or not feedback at all (``invalid``), with an optional note, or open it (again,
    or for the first time when the tool kept it as ``unverified``);
    the note is kept either way."""
    async with change(actor, "feedback", body.status, feedback_id, reload=False) as c:
        row = await c.session.get(Feedback, feedback_id)
        if row is None:
            raise not_found("反馈")
        closed = body.status != "open"
        row.status, row.note = body.status, body.note.strip()
        row.handled_by = actor if closed else None
        row.handled_at = datetime.now(UTC) if closed else None
        await c.session.flush()
        about = await c.session.scalar(select(_about()).where(Feedback.id == feedback_id))
        return _out(row, about)
