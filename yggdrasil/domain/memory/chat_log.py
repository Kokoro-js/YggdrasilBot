"""A group's stored chat as a file, for workspace code to count and chart (``media("chat?...")``, ``agent.bridge``).

Postgres filters and writes the CSV itself (``COPY``); it is compressed and sent on as it arrives, so the bot holds a
few chunks however much is asked for. 30 days of the biggest group (80,000 messages) take 0.3 s (prod, 2026-12-23)."""

import asyncio
import contextlib
import zlib
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from urllib.parse import parse_qsl

from yggdrasil.core.db.session import get_session
from yggdrasil.domain.chat.writer import WRITER
from yggdrasil.domain.memory.common import LOCAL_TZ

NAME = "chat.csv.gz"
DEFAULT_DAYS = 30
_GZIP = 31  # zlib's wbits for a gzip container
_CHUNKS = 16  # compressed chunks waiting for a slow reader; beyond that Postgres waits too

# ``said``: only what was typed. ``plain_text`` has mentions as names, which may hold spaces, so they cannot be cut out
# of it afterwards.
_QUERY = """
SELECT m.id, m.qq_message_id AS qq_id, m.reply_to_qq_id AS reply_to,
       to_char(m.sent_at AT TIME ZONE 'Asia/Shanghai', 'YYYY-MM-DD HH24:MI:SS') AS time,
       m.user_id, m.sender_name AS name, m.is_self::int AS is_bot, m.plain_text AS text,
       (SELECT string_agg(x.s->'data'->>'text', ' ' ORDER BY x.n)
        FROM jsonb_array_elements(m.segments) WITH ORDINALITY AS x(s, n)
        WHERE x.s->>'type' = 'text') AS said
FROM messages m
WHERE m.group_id = $1 AND NOT m.recalled
  AND m.sent_at >= $2 AND ($3::timestamptz IS NULL OR m.sent_at < $3)
  AND ($4::bigint[] IS NULL OR m.user_id = ANY ($4))
  AND NOT EXISTS (
    SELECT 1 FROM user_profiles p WHERE p.group_id = m.group_id AND p.user_id = m.user_id AND p.opted_out
  )
ORDER BY m.sent_at, m.id
"""


@dataclass(frozen=True, slots=True)
class Selection:
    """Which messages: sent from ``since`` until before ``until`` (None: now), by ``users`` (None: anyone)."""

    since: datetime
    until: datetime | None = None
    users: tuple[int, ...] | None = None


def parse(query: str) -> Selection:
    """The selection a query string (``days=7&user=123,456``, ``since=2026-12-01&until=2026-12-08``) asks for; raises
    ``ValueError`` for anything else. Times without an offset are Beijing time."""
    args = dict(parse_qsl(query, keep_blank_values=True, strict_parsing=True)) if query else {}
    days, since, until, user = (args.pop(name, None) for name in ("days", "since", "until", "user"))
    if args:
        raise ValueError(f"没有这个条件：{'、'.join(args)}")
    if days is not None and since is not None:
        raise ValueError("days 和 since 只能给一个")
    end = _time(until) if until is not None else None
    if since is not None:
        start = _time(since)
    else:
        span = float(days) if days is not None else DEFAULT_DAYS
        if not span > 0:
            raise ValueError("days 要大于 0")
        try:
            start = (end or datetime.now(LOCAL_TZ)) - timedelta(days=span)
        except OverflowError as e:
            raise ValueError("days 太大") from e
    if end is not None and start >= end:
        raise ValueError("since 要早于 until")
    return Selection(start, end, tuple(int(u) for u in user.split(",")) if user is not None else None)


def _time(value: str) -> datetime:
    at = datetime.fromisoformat(value)
    return at if at.tzinfo is not None else at.replace(tzinfo=LOCAL_TZ)


async def export(group_id: int, selection: Selection) -> AsyncIterator[bytes]:
    """The selected messages as gzipped CSV, oldest first, without recalled ones and those of members who asked not to
    be recorded. Closing the iterator early ends the query."""
    chunks: asyncio.Queue[bytes] = asyncio.Queue(_CHUNKS)
    copying = asyncio.create_task(_copy(group_id, selection, chunks))
    copying.add_done_callback(lambda _: chunks.shutdown())
    try:
        with contextlib.suppress(asyncio.QueueShutDown):
            while True:
                yield await chunks.get()
        await copying  # raises what ended the query early
    finally:
        copying.cancel()


async def _copy(group_id: int, selection: Selection, chunks: asyncio.Queue[bytes]) -> None:
    await WRITER.settle()
    gz = zlib.compressobj(1, wbits=_GZIP)

    async def write(data: bytes) -> None:
        if out := gz.compress(data):
            await chunks.put(out)

    users = list(selection.users) if selection.users is not None else None
    async with get_session() as session:
        connection = (await (await session.connection()).get_raw_connection()).driver_connection
        assert connection is not None
        await connection.copy_from_query(
            _QUERY, group_id, selection.since, selection.until, users, output=write, format="csv", header=True
        )
    await chunks.put(gz.flush())
