"""Admins: ``qq`` superusers (reviews, admin commands) and ``email`` dashboard users."""

from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel, model_validator
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from yggdrasil.core.audit import Conflict, audited_write, get_or_404
from yggdrasil.core.config import APP_CONFIG
from yggdrasil.core.db.models import Admin
from yggdrasil.core.db.session import get_session

AdminKind = Literal["qq", "email"]


class AdminOut(BaseModel):
    kind: AdminKind
    value: str
    note: str
    created_at: datetime | None
    bootstrap: bool  # from environment variables; not removable here


class AdminIn(BaseModel):
    kind: AdminKind
    value: str
    note: str = ""

    @model_validator(mode="after")
    def _normalize(self) -> Self:
        self.value = self.value.strip()
        if self.kind == "qq" and not self.value.isdigit():
            raise ValueError("QQ 号必须是数字")
        if self.kind == "email":
            self.value = self.value.lower()
            if "@" not in self.value:
                raise ValueError("邮箱格式不对")
        return self


def _out(a: Admin) -> AdminOut:
    return AdminOut(kind=a.kind, value=a.value, note=a.note, created_at=a.created_at, bootstrap=False)  # pyright: ignore[reportArgumentType]


async def list_admins() -> list[AdminOut]:
    async with get_session() as s:
        rows = (await s.scalars(select(Admin).order_by(Admin.kind, Admin.created_at))).all()
    out = [_out(a) for a in rows]
    seen = {(a.kind, a.value) for a in out}
    out += [
        AdminOut(kind="qq", value=str(q), note="YGG_SUPERUSERS", created_at=None, bootstrap=True)
        for q in APP_CONFIG.bootstrap_superusers
        if ("qq", str(q)) not in seen
    ]
    out += [
        AdminOut(kind="email", value=e.lower(), note="YGG_ADMIN_EMAILS", created_at=None, bootstrap=True)
        for e in APP_CONFIG.bootstrap_admin_emails
        if ("email", e.lower()) not in seen
    ]
    return out


async def add_admin(body: AdminIn, actor: str, *, ignore_existing: bool = False) -> AdminOut:
    try:
        async with audited_write(actor, "admin", "add", f"{body.kind}:{body.value}", reload=True) as c:
            existing = await c.session.get(Admin, (body.kind, body.value))
            if existing is not None:
                if ignore_existing:
                    return _out(existing)
                raise Conflict("已经是管理员")
            a = Admin(kind=body.kind, value=body.value, note=body.note)
            c.session.add(a)
    except IntegrityError as e:
        raise Conflict("已经是管理员") from e
    return _out(a)


async def remove_admin(kind: AdminKind, value: str, actor: str) -> None:
    value = value.strip().lower() if kind == "email" else value.strip()
    if kind == "email" and value == actor:
        raise Conflict("不能移除自己")
    async with audited_write(actor, "admin", "remove", f"{kind}:{value}", reload=True) as c:
        await c.session.delete(await get_or_404(c.session, Admin, (kind, value), "管理员"))
