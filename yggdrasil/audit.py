"""Audited database writes and transport-agnostic domain errors shared by stores, domain modules and admin routers."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from yggdrasil import runtime
from yggdrasil.core.log import LOGGER
from yggdrasil.db.models import ConfigAudit
from yggdrasil.db.session import get_session


@dataclass(frozen=True, slots=True)
class FieldError:
    """One field-level validation error without transport framing (routers add HTTP ``loc`` prefixes)."""

    loc: tuple[str | int, ...]
    msg: str
    type: str


class DomainError(Exception):
    """An operation refused because the target is missing, invalid, or in a conflicting state."""

    def __init__(self, detail: Any, *, errors: list[FieldError] | None = None) -> None:
        super().__init__(detail)
        self.detail = detail
        self.errors = errors


class NotFound(DomainError):
    pass


class Conflict(DomainError):
    pass


class Invalid(DomainError):
    pass


def not_found(what: str = "对象") -> NotFound:
    return NotFound(f"{what}不存在")


@dataclass
class Change:
    session: AsyncSession
    entity_id: str
    detail: dict[str, Any] = field(default_factory=dict)


@asynccontextmanager
async def audited_write(
    actor: str,
    entity: str,
    action: str,
    entity_id: object = "",
    *,
    reload: bool = False,
) -> AsyncIterator[Change]:
    """Session for one audited mutation: writes ``config_audit`` in the same transaction.

    When ``reload=True`` (entities cached in ``runtime.Snapshot``), publishes a reload signal after commit.
    Publish failures are logged rather than failing an already-committed write; ``runtime.listen_forever``
    reconciles on reconnect and on its periodic refresh timer.
    """
    async with get_session() as session:
        c = Change(session, str(entity_id))
        yield c
        session.add(ConfigAudit(actor=actor, entity=entity, entity_id=c.entity_id, action=action, detail=c.detail))
    if reload:
        reason = f"{entity}.{action} {c.entity_id}".strip()
        try:
            await runtime.publish_change(reason)
        except Exception:
            LOGGER.exception("committed {} but failed to publish config reload", reason)
