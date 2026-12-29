"""Command trigger rules (``command_triggers``)."""

import re
import string
from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel, Field, field_validator, model_validator
from sqlalchemy import select

from yggdrasil.core.audit import audited_write, get_or_404
from yggdrasil.core.db.models import CommandTrigger
from yggdrasil.core.db.session import get_session
from yggdrasil.domain.triggers.commands import COMMANDS
from yggdrasil.domain.triggers.index import MATCH_TYPES, ROLES, TARGETS

SCOPES = ("global", "group", "private")
_PATTERN_TYPES = ("keyword_prefix", "keyword_exact", "regex")


class TriggerFields(BaseModel):
    handler: str
    scope: str = "global"
    group_id: int | None = None
    match_type: str
    patterns: list[str] = Field(default_factory=list)
    arg_template: str | None = None
    require_mention: bool = False
    target: str = "quoted_or_self"
    priority: int = 100
    enabled: bool = True
    cooldown_s: int = Field(0, ge=0)
    allowed_roles: list[str] = Field(default_factory=list)
    note: str = ""


class TriggerIn(TriggerFields):
    scope: Literal["global", "group", "private"] = "global"

    @field_validator("handler")
    @classmethod
    def _handler(cls, v: str) -> str:
        if v not in COMMANDS:
            raise ValueError(f"未知 handler {v!r}，可选: {', '.join(COMMANDS)}")
        return v

    @field_validator("match_type")
    @classmethod
    def _match_type(cls, v: str) -> str:
        if v not in MATCH_TYPES:
            raise ValueError(f"未知匹配方式 {v!r}，可选: {', '.join(MATCH_TYPES)}")
        return v

    @field_validator("target")
    @classmethod
    def _target(cls, v: str) -> str:
        if v not in TARGETS:
            raise ValueError(f"未知目标 {v!r}，可选: {', '.join(TARGETS)}")
        return v

    @field_validator("allowed_roles")
    @classmethod
    def _roles(cls, v: list[str]) -> list[str]:
        bad = [r for r in v if r not in ROLES]
        if bad:
            raise ValueError(f"未知角色 {bad}，可选: {', '.join(ROLES)}")
        return list(dict.fromkeys(v))

    @field_validator("patterns")
    @classmethod
    def _patterns(cls, v: list[str]) -> list[str]:
        return [p for p in (p.strip() for p in v) if p]

    @field_validator("arg_template")
    @classmethod
    def _arg_template(cls, v: str | None) -> str | None:
        if not v or not v.strip():
            return None
        try:
            fields = [f for _, f, _, _ in string.Formatter().parse(v) if f is not None]
        except ValueError as e:
            raise ValueError(f"参数模板格式错误: {e}") from e
        for f in fields:
            name = re.split(r"[.\[!:]", f, maxsplit=1)[0]
            if name not in ("", "rest") and not name.isdigit():
                raise ValueError(f"参数模板只能引用 {{0}}、{{1}}… 或 {{rest}}，不能引用 {{{f}}}")
        return v

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        if self.scope == "group" and self.group_id is None:
            raise ValueError("群级规则必须指定 group_id")
        if self.scope != "group" and self.group_id is not None:
            raise ValueError("只有群级规则可以指定 group_id")
        if self.match_type in _PATTERN_TYPES and not self.patterns:
            raise ValueError(f"{self.match_type} 规则至少需要一个 pattern")
        if self.match_type == "regex":
            for p in self.patterns:
                try:
                    re.compile(p, re.IGNORECASE | re.DOTALL)
                except re.error as e:
                    raise ValueError(f"正则 {p!r} 无法编译: {e}") from e
        return self


class TriggerOut(TriggerFields):
    id: int
    created_at: datetime
    updated_at: datetime


def _apply(t: CommandTrigger, body: TriggerIn) -> None:
    for key, value in body.model_dump().items():
        setattr(t, key, value)


async def list_triggers() -> list[TriggerOut]:
    async with get_session() as s:
        rows = await s.scalars(select(CommandTrigger).order_by(CommandTrigger.priority, CommandTrigger.id))
        return [TriggerOut.model_validate(t, from_attributes=True) for t in rows]


async def get_trigger(trigger_id: int) -> TriggerIn:
    """The rule as it can be saved again."""
    async with get_session() as s:
        t = await get_or_404(s, CommandTrigger, trigger_id, f"规则 {trigger_id} ")
        return TriggerIn.model_validate(t, from_attributes=True)


async def create_trigger(body: TriggerIn, actor: str, *, restore_id: int | None = None) -> TriggerOut:
    """``restore_id``: the id a deleted rule had, so that what refers to it finds it again."""
    async with audited_write(actor, "trigger", "create", reload=True) as c:
        t = CommandTrigger()
        if restore_id is not None:
            t.id = restore_id
        _apply(t, body)
        c.session.add(t)
        await c.session.flush()
        c.entity_id, c.detail = str(t.id), body.model_dump()
    return TriggerOut.model_validate(t, from_attributes=True)


async def update_trigger(trigger_id: int, body: TriggerIn, actor: str) -> TriggerOut:
    async with audited_write(actor, "trigger", "update", trigger_id, reload=True) as c:
        t = await get_or_404(c.session, CommandTrigger, trigger_id, "规则")
        _apply(t, body)
        c.detail = body.model_dump()
    return TriggerOut.model_validate(t, from_attributes=True)


async def delete_trigger(trigger_id: int, actor: str) -> None:
    async with audited_write(actor, "trigger", "delete", trigger_id, reload=True) as c:
        t = await get_or_404(c.session, CommandTrigger, trigger_id, "规则")
        c.detail = {"handler": t.handler, "patterns": list(t.patterns)}
        await c.session.delete(t)
