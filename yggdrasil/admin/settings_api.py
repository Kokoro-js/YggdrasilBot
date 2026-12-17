"""Global and per-group settings documents (validated by :class:`yggdrasil.settings.Settings`)."""

from typing import Any

from fastapi import APIRouter

from yggdrasil.admin.auth import Actor
from yggdrasil.settings import Settings
from yggdrasil.stores import settings as settings_store
from yggdrasil.stores.settings import SettingsView, global_doc, validate_doc

__all__ = ["SettingsView", "global_doc", "router", "validate_doc"]

router = APIRouter(prefix="/settings", tags=["settings"])


@router.get("/schema")
async def get_settings_schema() -> dict[str, Any]:
    return Settings.model_json_schema()


@router.get("/global")
async def get_global_settings() -> SettingsView:
    return await settings_store.get_global_settings()


@router.put("/global")
async def put_global_settings(body: dict[str, Any], actor: Actor) -> SettingsView:
    return await settings_store.put_global_settings(body, actor)


@router.get("/groups/{group_id}")
async def get_group_settings(group_id: int) -> SettingsView:
    return await settings_store.get_group_settings(group_id)


@router.put("/groups/{group_id}")
async def put_group_settings(group_id: int, body: dict[str, Any], actor: Actor) -> SettingsView:
    return await settings_store.put_group_settings(group_id, body, actor)
