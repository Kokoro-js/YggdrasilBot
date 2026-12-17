"""Global and per-group settings documents (validated by :class:`yggdrasil.settings.Settings`)."""

import typing
from typing import Any

from pydantic import BaseModel, ValidationError
from sqlalchemy import select

from yggdrasil.audit import FieldError, Invalid, audited_write, not_found
from yggdrasil.db.models import Group, SettingsDoc
from yggdrasil.db.session import get_session
from yggdrasil.settings import Settings, effective_settings


class SettingsView(BaseModel):
    value: dict[str, Any]  # the stored (sparse) document
    effective: dict[str, Any]  # merged over defaults (and global, for groups)
    defaults: dict[str, Any]  # what ``value`` is merged over


def _unknown_keys(doc: dict[str, Any], model: type[BaseModel], prefix: str = "") -> list[str]:
    """Keys pydantic would silently ignore (typos); nested models and dict[str, Model] are walked."""
    out: list[str] = []
    for key, value in doc.items():
        field = model.model_fields.get(key)
        path = f"{prefix}{key}"
        if field is None:
            out.append(path)
            continue
        if not isinstance(value, dict):
            continue
        ann = field.annotation
        if isinstance(ann, type) and issubclass(ann, BaseModel):
            out += _unknown_keys(value, ann, f"{path}.")
        elif typing.get_origin(ann) is dict:
            item = typing.get_args(ann)[1]
            if isinstance(item, type) and issubclass(item, BaseModel):
                for k, v in value.items():
                    if isinstance(v, dict):
                        out += _unknown_keys(v, item, f"{path}.{k}.")
    return out


def validate_doc(global_doc: dict[str, Any], group_doc: dict[str, Any] | None) -> Settings:
    """Validate a document by merging it the way the runtime does; raises ``Invalid`` on bad types or unknown keys."""
    unknown = _unknown_keys(group_doc if group_doc is not None else global_doc, Settings)
    if unknown:
        raise Invalid(
            f"未知的设置项：{', '.join(unknown)}",
            errors=[FieldError(tuple(k.split(".")), "未知的设置项", "extra_forbidden") for k in unknown],
        )
    try:
        return effective_settings(global_doc, group_doc)
    except ValidationError as e:
        raise Invalid(
            "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()),
            errors=[FieldError(tuple(err["loc"]), err["msg"], err["type"]) for err in e.errors()],
        ) from e


async def global_doc() -> dict[str, Any]:
    async with get_session() as s:
        doc = await s.get(SettingsDoc, "global")
        return dict(doc.value) if doc else {}


async def get_global_settings() -> SettingsView:
    value = await global_doc()
    return SettingsView(
        value=value,
        effective=effective_settings(value, None).model_dump(mode="json"),
        defaults=Settings().model_dump(mode="json"),
    )


async def put_global_settings(body: dict[str, Any], actor: str) -> SettingsView:
    effective = validate_doc(body, None)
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
    return SettingsView(
        value=body, effective=effective.model_dump(mode="json"), defaults=Settings().model_dump(mode="json")
    )


async def get_group_settings(group_id: int) -> SettingsView:
    base = await global_doc()
    async with get_session() as s:
        g = await s.get(Group, group_id)
        if g is None:
            raise not_found(f"群 {group_id} ")
        value = dict(g.settings)
    return SettingsView(
        value=value,
        effective=effective_settings(base, value).model_dump(mode="json"),
        defaults=effective_settings(base, None).model_dump(mode="json"),
    )


async def put_group_settings(group_id: int, body: dict[str, Any], actor: str) -> SettingsView:
    base = await global_doc()
    effective = validate_doc(base, body)
    async with audited_write(actor, "group", "settings", group_id, reload=True) as c:
        g = await c.session.get(Group, group_id)
        if g is None:
            raise not_found(f"群 {group_id} ")
        g.settings = body
        c.detail = {"value": body}
    return SettingsView(
        value=body,
        effective=effective.model_dump(mode="json"),
        defaults=effective_settings(base, None).model_dump(mode="json"),
    )
