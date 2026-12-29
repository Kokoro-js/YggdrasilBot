"""What the bot and a superuser said to each other in private, kept for a while.

A group's messages are stored (``chat``) and a run reads the chat around its request from there; a private chat had
no record at all, so a run in one saw its request and nothing before it: a superuser's 「无效」 under the feedback
notice the bot had just sent him was a request about nothing (2026-12-13). Only superusers' chats are kept: nobody
else is answered in private.
"""

import json
import time
from dataclasses import dataclass

from yggdrasil.core.kv import redis_client
from yggdrasil.core.log import LOGGER
from yggdrasil.core.runtime import snapshot

KEEP = 30  # messages per chat
KEEP_S = 7 * 86400
TEXT_MAX_CHARS = 2000


@dataclass(frozen=True, slots=True)
class Line:
    at: float  # unix time
    is_self: bool  # the bot said it
    text: str
    message_id: int | None


def _key(user_id: int) -> str:
    return f"ygg:dm:{user_id}"


async def keep(user_id: int, text: str, *, is_self: bool, message_id: int | None = None) -> None:
    """Add a message of the private chat with ``user_id``; ``is_self``: the bot sent it. Nothing for anyone but a
    superuser. A failure is logged, never raised: the message itself got through."""
    text = text.strip()
    if not text or user_id not in snapshot().superusers:
        return
    line = {"at": time.time(), "self": is_self, "text": text[:TEXT_MAX_CHARS], "id": message_id}
    key = _key(user_id)
    try:
        r = redis_client()
        await r.lpush(key, json.dumps(line, ensure_ascii=False))  # pyright: ignore[reportGeneralTypeIssues]
        await r.ltrim(key, 0, KEEP - 1)  # pyright: ignore[reportGeneralTypeIssues]
        await r.expire(key, KEEP_S)
    except Exception as e:
        LOGGER.warning("keeping a private message of {} failed: {}", user_id, e)


async def recent(user_id: int, *, before: int | None = None) -> list[Line]:
    """The kept messages of the private chat with ``user_id``, oldest first, without message ``before`` (the one a
    run is answering: it reads that one itself)."""
    rows = await redis_client().lrange(_key(user_id), 0, KEEP - 1)  # pyright: ignore[reportGeneralTypeIssues]
    lines = [Line(d["at"], d["self"], d["text"], d["id"]) for d in map(json.loads, reversed(rows))]
    return [line for line in lines if before is None or line.message_id != before]
