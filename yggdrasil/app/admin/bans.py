"""Bans: members the bot does not answer for a while (``runtime.Snapshot.banned``, checked in ``bot.plugin``)."""

from fastapi import APIRouter

from yggdrasil.app.admin.auth import Actor
from yggdrasil.app.admin.common import Ok
from yggdrasil.domain.stores import bans as bans_store
from yggdrasil.domain.stores.bans import BanIn, BanOut

router = APIRouter(prefix="/bans", tags=["bans"])


@router.get("")
async def list_bans() -> list[BanOut]:
    """The bans in force, the one that ends last first."""
    return await bans_store.list_bans()


@router.post("")
async def create_ban(body: BanIn, actor: Actor) -> BanOut:
    """Ban a member from now on for ``minutes``. A ban he already has in the same scope is replaced."""
    return await bans_store.create_ban(body, actor)


@router.delete("/{ban_id}")
async def delete_ban(ban_id: int, actor: Actor) -> Ok:
    """Lift a ban before it runs out."""
    await bans_store.delete_ban(ban_id, actor)
    return Ok()
