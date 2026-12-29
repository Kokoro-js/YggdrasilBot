"""Global and per-group settings documents (validated by :class:`yggdrasil.core.settings.Settings`)."""

from typing import Any

from pydantic import BaseModel, ValidationError
from sqlalchemy import select

from yggdrasil.core.audit import FieldError, Invalid, audited_write, get_or_404
from yggdrasil.core.db.models import Group, SettingsDoc
from yggdrasil.core.db.session import get_session
from yggdrasil.core.settings import Settings, effective_settings


class SettingsView(BaseModel):
    value: dict[str, Any]  # the stored (sparse) document
    effective: dict[str, Any]  # merged over defaults (and global, for groups)
    defaults: dict[str, Any]  # what ``value`` is merged over


def _unknown_keys(doc: dict[str, Any]) -> list[tuple[str | int, ...]]:
    """Where ``doc`` has keys pydantic would silently ignore (typos). Its other errors count only once it is merged."""
    try:
        Settings.model_validate(doc, extra="forbid")
    except ValidationError as e:
        return [err["loc"] for err in e.errors() if err["type"] == "extra_forbidden"]
    return []


def validate_doc(global_doc: dict[str, Any], group_doc: dict[str, Any] | None) -> None:
    """Validate a document by merging it the way the runtime does; raises ``Invalid`` on bad types or unknown keys."""
    if unknown := _unknown_keys(global_doc if group_doc is None else group_doc):
        raise Invalid(
            f"未知的设置项：{', '.join('.'.join(map(str, loc)) for loc in unknown)}",
            errors=[FieldError(loc, "未知的设置项", "extra_forbidden") for loc in unknown],
        )
    try:
        effective_settings(global_doc, group_doc)
    except ValidationError as e:
        raise Invalid(
            "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()),
            errors=[FieldError(tuple(err["loc"]), err["msg"], err["type"]) for err in e.errors()],
        ) from e


async def global_doc() -> dict[str, Any]:
    async with get_session() as s:
        doc = await s.get(SettingsDoc, "global")
        return dict(doc.value) if doc else {}


async def stored_doc(group_id: int | None) -> dict[str, Any]:
    """The document as it is stored, valid or not: a broken one has to be readable to be repaired."""
    if group_id is None:
        return await global_doc()
    async with get_session() as s:
        return dict((await get_or_404(s, Group, group_id, f"群 {group_id} ")).settings)


def _view(global_doc: dict[str, Any], group_doc: dict[str, Any] | None) -> SettingsView:
    defaults = Settings() if group_doc is None else effective_settings(global_doc, None)
    return SettingsView(
        value=global_doc if group_doc is None else group_doc,
        effective=effective_settings(global_doc, group_doc).model_dump(mode="json"),
        defaults=defaults.model_dump(mode="json"),
    )


async def get_global_settings() -> SettingsView:
    return _view(await global_doc(), None)


async def put_global_settings(body: dict[str, Any], actor: str) -> SettingsView:
    validate_doc(body, None)
    async with audited_write(actor, "settings", "update", "global", reload=True) as c:
        # Global edits must stay valid when merged with every group's overrides (otherwise that group breaks at load).
        for g in (await c.session.scalars(select(Group).order_by(Group.group_id))).all():
            if not g.settings:
                continue
            try:
                effective_settings(body, g.settings)
            except ValidationError as e:
                who = f"群 {g.name}({g.group_id})" if g.name else f"群 {g.group_id}"
                raise Invalid(
                    f"与{who}的覆盖冲突：" + "; ".join(err["msg"] for err in e.errors()),
                    errors=[
                        FieldError(tuple(err["loc"]), f"与{who}的覆盖冲突：{err['msg']}", err["type"])
                        for err in e.errors()
                    ],
                ) from e
        doc = await c.session.get(SettingsDoc, "global")
        if doc is None:
            c.session.add(SettingsDoc(key="global", value=body))
        else:
            doc.value = body
        c.detail = {"value": body}
    return _view(body, None)


async def get_group_settings(group_id: int) -> SettingsView:
    return _view(await global_doc(), await stored_doc(group_id))


async def put_group_settings(group_id: int, body: dict[str, Any], actor: str) -> SettingsView:
    base = await global_doc()
    validate_doc(base, body)
    async with audited_write(actor, "group", "settings", group_id, reload=True) as c:
        g = await get_or_404(c.session, Group, group_id, f"群 {group_id} ")
        g.settings = body
        c.detail = {"value": body}
    return _view(base, body)
