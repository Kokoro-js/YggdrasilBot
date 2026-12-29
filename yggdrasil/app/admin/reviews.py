"""Moderation review queue."""

from datetime import datetime
from typing import Literal, Self
from uuid import UUID

from fastapi import APIRouter, Query
from pydantic import BaseModel, model_validator

from yggdrasil.app.admin.auth import Actor
from yggdrasil.app.admin.common import Page, VerdictOut
from yggdrasil.core.schema import BotReply
from yggdrasil.domain.moderation import review as review_mod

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


@router.get("")
async def list_reviews(
    status: ReviewStatus | None = None,
    group_id: int | None = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> Page[ReviewOut]:
    rows, total = await review_mod.list_reviews(status=status, group_id=group_id, limit=limit, offset=offset)
    return Page[ReviewOut](items=[ReviewOut.model_validate(r, from_attributes=True) for r in rows], total=total)


@router.post("/{review_id}/decide")
async def decide_review(review_id: int, body: DecideIn, actor: Actor) -> ReviewOut:
    item = await review_mod.decide(
        review_id, body.action, actor, edited_text=body.text if body.action == "edit" else None
    )
    return ReviewOut.model_validate(item, from_attributes=True)
