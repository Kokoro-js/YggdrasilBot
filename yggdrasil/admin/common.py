"""Shared helpers for admin routers: audited mutations and paging."""

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any

from fastapi import HTTPException, status
from pydantic import BaseModel

from yggdrasil.audit import Change, audited_write
from yggdrasil.people import known_names


class Page[T](BaseModel):
    items: list[T]
    total: int


# On a route (``openapi_extra=NEEDS_CONFIRM``): hard to take back, or costly. The API itself runs it as asked; a caller
# acting for someone (the ops agent, ``ops.panel``) holds the call until that person has confirmed it.
NEEDS_CONFIRM: dict[str, Any] = {"x-confirm": True}


class Ok(BaseModel):
    ok: bool = True


class PersonOut(BaseModel):
    """A QQ user offered as a filter option."""

    user_id: int
    names: list[str]  # every group card / nickname seen in any group, latest first; [] when never seen in a group


async def people_out(user_ids: Sequence[int]) -> list[PersonOut]:
    """``user_ids`` in the given order, each with their names."""
    names = await known_names(user_ids)
    return [PersonOut(user_id=u, names=names.get(u, [])) for u in user_ids]


class VerdictOut(BaseModel):
    """A moderation verdict (``moderation.guard.Verdict``) as stored on invocations and review items."""

    stage: str
    verdict: str  # Safe | Unsafe | Controversial | Skipped | Error
    score: float
    categories: list[str] = []
    action: str = "pass"  # pass | review | drop
    model: str = ""
    latency_ms: int = 0


@asynccontextmanager
async def change(
    actor: str, entity: str, action: str, entity_id: object = "", *, reload: bool = True
) -> AsyncIterator[Change]:
    """Admin router wrapper over :func:`yggdrasil.audit.audited_write` (defaults to ``reload=True``)."""
    async with audited_write(actor, entity, action, entity_id, reload=reload) as c:
        yield c


def not_found(what: str = "对象") -> HTTPException:
    return HTTPException(status.HTTP_404_NOT_FOUND, f"{what}不存在")


def conflict(message: str) -> HTTPException:
    return HTTPException(status.HTTP_409_CONFLICT, message)


def unavailable(message: str) -> HTTPException:
    return HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, message)


def unprocessable(message: str) -> HTTPException:
    return HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, message)
