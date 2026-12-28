"""Moderation review queue."""

from datetime import datetime
from typing import Literal, Self
from uuid import UUID

from fastapi import APIRouter, Query
from pydantic import BaseModel, model_validator

from yggdrasil.admin.auth import Actor
from yggdrasil.admin.common import Page, VerdictOut, conflict
from yggdrasil.db.models import ReviewItem
from yggdrasil.moderation import review as review_mod
from yggdrasil.schema import BotReply

router = APIRouter(prefix="/reviews", tags=["reviews"])

ReviewStatus = Literal["pending", "sending", "approved", "rejected", "expired"]


class ReviewOut(BaseModel):
    id: int
    created_at: datetime
    invocation_id: UUID | None
    group_id: int
    user_id: int
    request_text: str
    reply: BotReply
    verdict: VerdictOut
    status: str
    decided_by: str | None
    decided_at: datetime | None
    expires_at: datetime


class DecideIn(BaseModel):
    action: Literal["approve", "reject", "edit"]
    text: str | None = None

    @model_validator(mode="after")
    def _edit_needs_text(self) -> Self:
        if self.action == "edit" and not (self.text or "").strip():
            raise ValueError("修改后发送需要填写文本")
        return self


def _out(r: ReviewItem) -> ReviewOut:
    return ReviewOut(
        id=r.id,
        created_at=r.created_at,
        invocation_id=r.invocation_id,
        group_id=r.group_id,
        user_id=r.user_id,
        request_text=r.request_text,
        reply=BotReply.model_validate(r.reply),
        verdict=VerdictOut.model_validate(r.verdict),
        status=r.status,
        decided_by=r.decided_by,
        decided_at=r.decided_at,
        expires_at=r.expires_at,
    )


@router.get("")
async def list_reviews(
    status: ReviewStatus | None = None,
    group_id: int | None = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> Page[ReviewOut]:
    rows, total = await review_mod.list_reviews(status=status, group_id=group_id, limit=limit, offset=offset)
    return Page[ReviewOut](items=[_out(r) for r in rows], total=total)


@router.post("/{review_id}/decide")
async def decide_review(review_id: int, body: DecideIn, actor: Actor) -> ReviewOut:
    try:
        item = await review_mod.decide(
            review_id, body.action, actor, edited_text=body.text if body.action == "edit" else None
        )
    except review_mod.ReviewError as e:
        raise conflict(str(e)) from e
    return _out(item)
