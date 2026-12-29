"""Who may make the bot act: decided in code from the message, never by the model."""

from collections.abc import Collection
from datetime import UTC, datetime, timedelta
from typing import Literal

from sqlalchemy import select

from yggdrasil.core.db.models import Invocation
from yggdrasil.core.db.session import get_session
from yggdrasil.qq.model import Incoming

Role = Literal["member", "admin", "owner", "superuser"]
# OneBot message ids are 32-bit hashes that repeat; only trust recent matches.
_RECENT = timedelta(days=7)


def speaker_role(incoming: Incoming, superusers: Collection[int]) -> Role:
    if incoming.user_id in superusers:
        return "superuser"
    if incoming.group_id is not None and incoming.sender.role in ("owner", "admin"):
        return incoming.sender.role
    return "member"


async def bot_message_asker(group_id: int, qq_message_id: int) -> int | None:
    """User whose request produced this bot message, if it was a recent answer."""
    async with get_session() as s:
        return await s.scalar(
            select(Invocation.user_id)
            .where(
                Invocation.group_id == group_id,
                Invocation.reply_qq_message_id == qq_message_id,
                Invocation.created_at > datetime.now(UTC) - _RECENT,
            )
            .order_by(Invocation.created_at.desc())
            .limit(1)
        )


async def may_recall(role: Role, user_id: int, group_id: int, qq_message_id: int) -> bool:
    """Group owner/admins and superusers may recall any bot message; others only answers they asked for."""
    if role != "member":
        return True
    return await bot_message_asker(group_id, qq_message_id) == user_id
