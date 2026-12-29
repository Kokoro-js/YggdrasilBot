"""Audited database writes and the domain errors shared by stores, domain modules and admin routers."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from yggdrasil.core import runtime
from yggdrasil.core.db.models import ConfigAudit
from yggdrasil.core.db.session import get_session
from yggdrasil.core.log import LOGGER


@dataclass(frozen=True, slots=True)
class FieldError:
    """One field-level validation error without transport framing (routers add HTTP ``loc`` prefixes)."""

    loc: tuple[str | int, ...]
    msg: str
    type: str


class DomainError(Exception):
    """An operation refused; ``status`` is what the admin API answers."""

    status = 400

    def __init__(self, detail: Any, *, errors: list[FieldError] | None = None) -> None:
        super().__init__(detail)
        self.detail = detail
        self.errors = errors


class NotFound(DomainError):
    status = 404


class Conflict(DomainError):
    status = 409


class Invalid(DomainError):
    status = 422


class Unavailable(DomainError):
    status = 503


def not_found(what: str) -> NotFound:
    return NotFound(f"{what}不存在")


async def get_or_404[T](session: AsyncSession, model: type[T], key: object, what: str) -> T:
    """The row with primary key ``key``, or ``NotFound``."""
    row = await session.get(model, key)
    if row is None:
        raise not_found(what)
    return row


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
