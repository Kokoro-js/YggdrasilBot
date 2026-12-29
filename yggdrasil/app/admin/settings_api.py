"""Global and per-group settings documents (validated by :class:`yggdrasil.core.settings.Settings`)."""

from typing import Any

from fastapi import APIRouter

from yggdrasil.app.admin.auth import Actor
from yggdrasil.core.settings import Settings
from yggdrasil.domain.stores import settings as settings_store
from yggdrasil.domain.stores.settings import SettingsView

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
