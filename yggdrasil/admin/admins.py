"""Admins: ``qq`` superusers (reviews, admin commands) and ``email`` dashboard users."""

from fastapi import APIRouter

from yggdrasil.admin.auth import Actor
from yggdrasil.admin.common import NEEDS_CONFIRM, Ok
from yggdrasil.stores import admins as admins_store
from yggdrasil.stores.admins import AdminIn, AdminKind, AdminOut

router = APIRouter(prefix="/admins", tags=["admins"])


@router.get("")
async def list_admins() -> list[AdminOut]:
    return await admins_store.list_admins()


@router.post("", openapi_extra=NEEDS_CONFIRM)
async def add_admin(body: AdminIn, actor: Actor) -> AdminOut:
    return await admins_store.add_admin(body, actor)


@router.delete("/{kind}/{value}", openapi_extra=NEEDS_CONFIRM)
async def remove_admin(kind: AdminKind, value: str, actor: Actor) -> Ok:
    await admins_store.remove_admin(kind, value, actor)
    return Ok()
