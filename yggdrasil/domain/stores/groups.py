"""Group whitelist, names and settings overrides (pure DB store; backfill stays in ``domain.chat.backfill``)."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import select

from yggdrasil.core.audit import audited_write, get_or_404
from yggdrasil.core.db.models import Group
from yggdrasil.core.db.session import get_session
from yggdrasil.domain.stores.settings import global_doc, validate_doc


class GroupOut(BaseModel):
    group_id: int
    name: str
    enabled: bool
    settings: dict[str, Any]
    backfilled_at: datetime | None
    created_at: datetime
    updated_at: datetime


class GroupIn(BaseModel):
    name: str = ""
    enabled: bool = False
    settings: dict[str, Any] | None = Field(None, description="省略则保留原有覆盖")


async def list_groups() -> list[GroupOut]:
    async with get_session() as s:
        rows = await s.scalars(select(Group).order_by(Group.group_id))
        return [GroupOut.model_validate(g, from_attributes=True) for g in rows]


async def get_group(group_id: int) -> GroupOut | None:
    async with get_session() as s:
        g = await s.get(Group, group_id)
        return None if g is None else GroupOut.model_validate(g, from_attributes=True)


async def upsert_group(group_id: int, body: GroupIn, actor: str) -> GroupOut:
    if body.settings is not None:
        validate_doc(await global_doc(), body.settings)
    async with audited_write(actor, "group", "upsert", group_id, reload=True) as c:
        g = await c.session.get(Group, group_id)
        if g is None:
            g = Group(group_id=group_id, settings={})
            c.session.add(g)
        c.detail = {"before_enabled": g.enabled, "enabled": body.enabled, "name": body.name}
        g.name = body.name.strip()
        g.enabled = body.enabled
        if body.settings is not None:
            g.settings = body.settings
            c.detail["settings"] = body.settings
    return GroupOut.model_validate(g, from_attributes=True)


async def delete_group(group_id: int, actor: str) -> None:
    async with audited_write(actor, "group", "delete", group_id, reload=True) as c:
        g = await get_or_404(c.session, Group, group_id, f"群 {group_id} ")
        c.detail = {"name": g.name, "settings": dict(g.settings)}
        await c.session.delete(g)
