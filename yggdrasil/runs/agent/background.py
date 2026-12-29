"""From when on a group's chat goes with a request.

A run is given the recent chat and the open topics with the request (``agent.context.build_context``). One message in
there can make the provider's content filter refuse every request until 40 newer ones have pushed it out, however long
that takes. So a member can cut the chat off (``cut``, the ``/clear`` command), and a request that replies to a
refused one, or to the notice that it was refused, goes without any of it (``refused_request``). Searching the history
still finds everything.
"""

from datetime import UTC, datetime

from yggdrasil.core.kv import redis_client

_REFUSED_S = 7 * 86400  # as long as a QQ message id is looked up in the history


def _cut_key(group_id: int) -> str:
    return f"ygg:chat:since:{group_id}"


def _refused_key(group_id: int, message_id: int) -> str:
    return f"ygg:chat:refused:{group_id}:{message_id}"


async def cut(group_id: int, at: int) -> None:
    """What the group said before ``at`` (unix seconds) no longer goes with its requests."""
    await redis_client().set(_cut_key(group_id), at)


async def since(group_id: int) -> datetime | None:
    """When the group's chat was last cut off, if ever."""
    at = await redis_client().get(_cut_key(group_id))
    return datetime.fromtimestamp(int(at), UTC) if at is not None else None


async def refused(group_id: int, request_id: int, notice_id: int | None) -> None:
    """Remember that the provider refused request ``request_id``, which the bot's message ``notice_id`` told."""
    for message_id in filter(None, (request_id, notice_id)):
        await redis_client().set(_refused_key(group_id, message_id), request_id, ex=_REFUSED_S)


async def refused_request(group_id: int, message_id: int) -> int | None:
    """The refused request that ``message_id`` is, or tells of."""
    request_id = await redis_client().get(_refused_key(group_id, message_id))
    return int(request_id) if request_id is not None else None
