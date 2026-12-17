"""Bans: members the bot does not answer for a while (``runtime.Snapshot.banned``, checked in ``bot.plugin``)."""

from datetime import UTC, datetime, timedelta

from pydantic import BaseModel, Field
from sqlalchemy import and_, delete, func, or_, select

from yggdrasil import runtime
from yggdrasil.audit import Conflict, audited_write, not_found
from yggdrasil.db.models import Ban
from yggdrasil.db.session import get_session

_MAX_MINUTES = 10 * 366 * 24 * 60


class BanIn(BaseModel):
    user_id: int = Field(gt=0, description="被封禁的 QQ 号")
    group_id: int | None = Field(default=None, description="只在这个群封禁；不填是所有群和私聊")
    minutes: int = Field(gt=0, le=_MAX_MINUTES, description="从现在起封禁多少分钟")
    reason: str = ""


class BanOut(BaseModel):
    id: int
    user_id: int
    group_id: int | None  # None: every group and private chats
    until: datetime
    reason: str
    created_by: str
    created_at: datetime


def _out(ban: Ban) -> BanOut:
    return BanOut(
        id=ban.id,
        user_id=ban.user_id,
        group_id=ban.group_id,
        until=ban.until,
        reason=ban.reason,
        created_by=ban.created_by,
        created_at=ban.created_at,
    )


async def list_bans() -> list[BanOut]:
    """The bans in force, the one that ends last first."""
    async with get_session() as s:
        rows = await s.scalars(select(Ban).where(Ban.until > func.now()).order_by(Ban.until.desc(), Ban.id))
        return [_out(ban) for ban in rows]


async def create_ban(body: BanIn, actor: str) -> BanOut:
    """Ban a member from now on for ``minutes``. A ban he already has in the same scope is replaced."""
    snap = runtime.snapshot()
    if body.user_id in snap.superusers:
        raise Conflict("超级管理员不能被封禁")
    if body.group_id is not None and body.group_id not in snap.groups:
        raise not_found("群")
    async with audited_write(actor, "ban", "create", body.user_id, reload=True) as c:
        same = and_(Ban.user_id == body.user_id, Ban.group_id.is_not_distinct_from(body.group_id))
        await c.session.execute(delete(Ban).where(or_(same, Ban.until <= func.now())))  # and the ones that ran out
        ban = Ban(
            user_id=body.user_id,
            group_id=body.group_id,
            until=datetime.now(UTC) + timedelta(minutes=body.minutes),
            reason=body.reason.strip(),
            created_by=actor,
        )
        c.session.add(ban)
        await c.session.flush()
        await c.session.refresh(ban)
        c.detail = body.model_dump()
    return _out(ban)


async def delete_ban(ban_id: int, actor: str) -> None:
    """Lift a ban before it runs out."""
    async with audited_write(actor, "ban", "delete", ban_id, reload=True) as c:
        ban = await c.session.get(Ban, ban_id)
        if ban is None:
            raise not_found("封禁")
        c.detail = {"user_id": ban.user_id, "group_id": ban.group_id}
        await c.session.delete(ban)
