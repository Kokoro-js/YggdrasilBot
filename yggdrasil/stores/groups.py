"""Group whitelist, names and settings overrides (pure DB store; backfill stays in ``yggdrasil.backfill``)."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import select

from yggdrasil.audit import audited_write, not_found
from yggdrasil.db.models import Group
from yggdrasil.db.session import get_session
from yggdrasil.stores.settings import global_doc, validate_doc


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


def _out(g: Group) -> GroupOut:
    return GroupOut(
        group_id=g.group_id,
        name=g.name,
        enabled=g.enabled,
        settings=dict(g.settings),
        backfilled_at=g.backfilled_at,
        created_at=g.created_at,
        updated_at=g.updated_at,
    )


async def list_groups() -> list[GroupOut]:
    async with get_session() as s:
        return [_out(g) for g in (await s.scalars(select(Group).order_by(Group.group_id))).all()]


async def group_exists(group_id: int) -> bool:
    async with get_session() as s:
        return await s.get(Group, group_id) is not None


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
        await c.session.flush()
        await c.session.refresh(g)
    return _out(g)


async def delete_group(group_id: int, actor: str) -> None:
    async with audited_write(actor, "group", "delete", group_id, reload=True) as c:
        g = await c.session.get(Group, group_id)
        if g is None:
            raise not_found(f"群 {group_id} ")
        c.detail = {"name": g.name, "settings": dict(g.settings)}
        await c.session.delete(g)
