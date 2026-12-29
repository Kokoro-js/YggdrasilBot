"""Tokens of the tool bridge: what code in a workspace may ask of the bot (``yggdrasil.runs.agent.bridge``).

Each background job, and each chat run whose code uses the bridge (as ``run-<invocation id>``), gets one random token.
Code inside the workspace can read it, so the real controls are the grant: the tool scope (which bot tools it may call,
for whom, how many times) and expiry. Redis keeps only the token's sha256 (``ygg:relay:token:<sha256>`` → grant JSON,
expiring with the grant), the job's current token (``ygg:relay:job:<job id>`` → sha256, for revocation) and its call
count (``ygg:relay:calls:<job id>``, shared by every replica).
"""

import hashlib
import math
import secrets
import time
from dataclasses import dataclass

from pydantic import TypeAdapter

from yggdrasil.core.config import APP_CONFIG
from yggdrasil.core.kv import redis_client

_PREFIX = "ygg:relay"


@dataclass(frozen=True, slots=True)
class ToolScope:
    """What a token may do: call ``tools`` and fetch media, ``limit`` times in all, on behalf of ``user_id`` in the
    grant's group (``invocation_id``: the chat run that asked)."""

    tools: tuple[str, ...]
    user_id: int
    invocation_id: str | None
    limit: int


@dataclass(frozen=True, slots=True)
class Grant:
    group_id: int
    job_id: str  # the background job, or ``run-<invocation id>`` for a chat run's token
    expires_at: float  # epoch seconds
    scope: ToolScope


_GRANT = TypeAdapter(Grant)


def token_key(digest: str) -> str:
    return f"{_PREFIX}:token:{digest}"


def _job_key(job_id: str) -> str:
    return f"{_PREFIX}:job:{job_id}"


def _calls_key(job_id: str) -> str:
    return f"{_PREFIX}:calls:{job_id}"


def digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


_serving = False


def set_serving(up: bool) -> None:
    global _serving
    _serving = up


def bridge_url() -> str | None:
    """Base URL (no ``/v1``) workspaces reach the bridge at; None when it is not configured or this process isn't
    serving it (not started, or the port couldn't be bound)."""
    return APP_CONFIG.bridge_url.rstrip("/") if _serving and APP_CONFIG.bridge_url else None


async def issue_token(*, group_id: int, job_id: str, ttl_s: int, scope: ToolScope) -> str:
    """A fresh token for ``job_id``; a token the job already had stops working. Its calls keep counting."""
    token = secrets.token_urlsafe(32)
    key = digest(token)
    grant = Grant(group_id, job_id, time.time() + ttl_s, scope)
    redis = redis_client()
    old = await redis.get(_job_key(job_id))
    async with redis.pipeline(transaction=True) as pipe:
        if old:
            pipe.delete(token_key(str(old)))
        pipe.set(token_key(key), _GRANT.dump_json(grant), ex=ttl_s)
        pipe.set(_job_key(job_id), key, ex=ttl_s)
        await pipe.execute()
    return token


async def revoke_token(job_id: str) -> None:
    redis = redis_client()
    key = await redis.getdel(_job_key(job_id))
    await redis.delete(_calls_key(job_id), *([token_key(str(key))] if key else []))


async def authenticate(token: str) -> Grant | None:
    """The live grant behind ``token``; None when unknown, revoked or expired."""
    raw = await redis_client().get(token_key(digest(token)))
    if not raw:
        return None
    grant = _GRANT.validate_json(raw)
    return grant if grant.expires_at > time.time() else None


async def count_call(grant: Grant) -> bool:
    """Count one call of ``grant``'s job; False when that is past its scope's limit."""
    key = _calls_key(grant.job_id)
    async with redis_client().pipeline(transaction=True) as pipe:
        pipe.incr(key)
        pipe.expireat(key, math.ceil(grant.expires_at) + 60)
        calls, _ = await pipe.execute()
    return int(calls) <= grant.scope.limit
