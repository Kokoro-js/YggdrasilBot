"""Group whitelist, names, settings overrides and history backfill."""

from fastapi import APIRouter

from yggdrasil.app.admin.auth import Actor
from yggdrasil.app.admin.common import Ok
from yggdrasil.core.audit import Conflict, not_found
from yggdrasil.core.schema import NEEDS_CONFIRM
from yggdrasil.domain.chat.backfill import start_backfill
from yggdrasil.domain.stores import groups as groups_store
from yggdrasil.domain.stores.groups import GroupIn, GroupOut

router = APIRouter(prefix="/groups", tags=["groups"])


@router.get("")
async def list_groups() -> list[GroupOut]:
    return await groups_store.list_groups()


@router.put("/{group_id}")
async def upsert_group(group_id: int, body: GroupIn, actor: Actor) -> GroupOut:
    return await groups_store.upsert_group(group_id, body, actor)


@router.delete("/{group_id}", openapi_extra=NEEDS_CONFIRM)
async def delete_group(group_id: int, actor: Actor) -> Ok:
    await groups_store.delete_group(group_id, actor)
    return Ok()


@router.post("/{group_id}/backfill")
async def backfill_group(group_id: int, actor: Actor) -> Ok:
    if await groups_store.get_group(group_id) is None:
        raise not_found(f"群 {group_id} ")
    if not await start_backfill(group_id, actor):
        raise Conflict("这个群的回填正在进行中")
    return Ok()
