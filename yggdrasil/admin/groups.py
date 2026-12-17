"""Group whitelist, names, settings overrides and history backfill."""

from fastapi import APIRouter

from yggdrasil.admin.auth import Actor
from yggdrasil.admin.common import NEEDS_CONFIRM, Ok, change, conflict, not_found, unavailable
from yggdrasil.stores import groups as groups_store
from yggdrasil.stores.groups import GroupOut

router = APIRouter(prefix="/groups", tags=["groups"])


# Kept in this module so OpenAPI's disambiguated schema name (yggdrasil__admin__groups__GroupIn) stays stable.
class GroupIn(groups_store.GroupIn):
    pass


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
    try:
        from yggdrasil.backfill import request_backfill
    except ImportError as e:
        raise unavailable(f"回填模块不可用: {e}") from e
    if not await groups_store.group_exists(group_id):
        raise not_found(f"群 {group_id} ")
    if not request_backfill(group_id):
        raise conflict("这个群的回填正在进行中")
    async with change(actor, "group", "backfill", group_id, reload=False):
        pass
    return Ok()
