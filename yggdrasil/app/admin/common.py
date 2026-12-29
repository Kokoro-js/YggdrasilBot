"""Answer models the admin routers share."""

from collections.abc import Sequence

from pydantic import BaseModel

from yggdrasil.domain.chat.people import known_names


class Page[T](BaseModel):
    items: list[T]
    total: int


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
