"""What a group has spent of its daily token budget (Redis)."""

from datetime import datetime
from zoneinfo import ZoneInfo

from yggdrasil.core.kv import redis_client
from yggdrasil.core.settings import RateLimitSettings

_TZ = ZoneInfo("Asia/Shanghai")


def today() -> str:
    return datetime.now(_TZ).strftime("%Y%m%d")


def _key(group_id: int) -> str:
    return f"ygg:tok:g:{group_id}:{today()}"


async def exhausted(group_id: int | None, cfg: RateLimitSettings) -> bool:
    """Whether the group has used up today's token budget."""
    if group_id is None or cfg.group_daily_tokens <= 0:
        return False
    used = await redis_client().get(_key(group_id))
    return bool(used) and int(used) >= cfg.group_daily_tokens


async def add(group_id: int | None, tokens: int) -> None:
    if group_id is None or tokens <= 0:
        return
    key = _key(group_id)
    pipe = redis_client().pipeline()
    pipe.incrby(key, tokens)
    pipe.expire(key, 2 * 86400, nx=True)
    await pipe.execute()
