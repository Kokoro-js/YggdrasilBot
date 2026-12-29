"""Bot events (requests and notices) with request decisions."""

from datetime import datetime
from typing import Any, Literal

from fastapi import APIRouter, Query
from pydantic import BaseModel

from yggdrasil.app.admin.auth import Actor
from yggdrasil.app.admin.common import Page
from yggdrasil.domain import events

router = APIRouter(prefix="/events", tags=["events"])

EventStatus = Literal["pending", "approved", "rejected", "expired", "failed"]


class EventOut(BaseModel):
    id: int
    at: datetime
    kind: str
    group_id: int | None
    user_id: int | None
    operator_id: int | None
    data: dict[str, Any]
    status: str | None
    handled_by: str | None
    handled_at: datetime | None


class EventDecideIn(BaseModel):
    approve: bool
    reason: str | None = None


@router.get("")
async def list_events(
    kind: str | None = Query(None, description="类型前缀，例如 request. 或 notice.group_ban"),
    status: EventStatus | None = None,
    group_id: int | None = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> Page[EventOut]:
    rows, total = await events.list_events(kind=kind, status=status, group_id=group_id, limit=limit, offset=offset)
    return Page[EventOut](items=[EventOut.model_validate(e, from_attributes=True) for e in rows], total=total)


@router.post("/{event_id}/decide")
async def decide_event(event_id: int, body: EventDecideIn, actor: Actor) -> EventOut:
    row = await events.decide_request(event_id, body.approve, actor, body.reason)
    return EventOut.model_validate(row, from_attributes=True)
