"""Monthly request limits of the search providers, counted in Redis."""

from datetime import UTC, datetime, timedelta

from yggdrasil.core.kv import redis_client
from yggdrasil.core.runtime import SearchProviderInfo


def _usage_key(provider_id: int) -> str:
    return f"ygg:search:usage:{provider_id}:{datetime.now(UTC):%Y-%m}"


async def reserve_quota(p: SearchProviderInfo) -> bool:
    """Count one request against this month's limit; False (and nothing counted) when it is used up.

    Free tiers reset on the first of the month, so the counter is per UTC calendar month.
    Failed requests still count: a slight overcount keeps us inside the free tier.
    """
    key = _usage_key(p.id)
    r = redis_client()
    if p.monthly_limit is not None and int(await r.get(key) or 0) >= p.monthly_limit:
        return False
    if await r.incr(key) == 1:
        await r.expire(key, int(timedelta(days=40).total_seconds()))
    return True


async def monthly_usage(provider_id: int) -> int:
    return int(await redis_client().get(_usage_key(provider_id)) or 0)
