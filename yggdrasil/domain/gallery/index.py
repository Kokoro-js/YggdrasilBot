"""The worker's half: a vector for every picture there is a copy of, and the cache kept under its limit."""

import asyncio
from collections.abc import Sequence
from typing import Any

from openai import APIStatusError
from sqlalchemy import text, update

from yggdrasil.core.db.base import EMBED_DIM
from yggdrasil.core.db.models import ChatImage
from yggdrasil.core.db.session import get_session
from yggdrasil.core.log import LOGGER
from yggdrasil.domain.gallery import TASK
from yggdrasil.domain.gallery.pictures import Unreadable, for_embedding
from yggdrasil.llm import registry

_BATCH = 16  # about 7 s a request
_MAX_BATCHES = 60  # a run; the next one goes on
_REJECTED = frozenset({400, 413, 415, 422})  # the model's word on the input, not on the service

_WITHOUT_VECTOR = text("""
SELECT i.id, coalesce(sb.data, b.data) AS data
FROM chat_images i
LEFT JOIN chat_image_blobs b ON b.image_id = i.id
LEFT JOIN stickers s ON s.kind = 'image' AND s.ref = i.sha1
LEFT JOIN sticker_blobs sb ON sb.sticker_id = s.id
WHERE i.embed_model <> :model AND (b.image_id IS NOT NULL OR sb.sticker_id IS NOT NULL)
ORDER BY i.last_seen DESC
LIMIT :limit
""")

_EVICT = text("""
WITH kept AS (
  SELECT b.image_id, sum(b.size) OVER (ORDER BY i.last_seen DESC, i.id DESC) AS total
  FROM chat_image_blobs b JOIN chat_images i ON i.id = b.image_id
), gone AS (
  DELETE FROM chat_image_blobs WHERE image_id IN (SELECT image_id FROM kept WHERE total > :limit) RETURNING image_id
)
UPDATE chat_images SET status = 'evicted' WHERE id IN (SELECT image_id FROM gone)
""")


async def embed(inputs: Sequence[str | bytes]) -> list[list[float]]:
    """Vectors of texts and JPEGs in one space, cut to what the column holds. The model is trained for that (Matryoshka
    prefixes: 300 stickers searched by description, top hit right for 97 % at 2048 and at 1024 dimensions), and the
    cosine distance does not need them normalized again."""
    vectors = await registry.embed_mixed(TASK, inputs)
    if short := next((len(v) for v in vectors if len(v) < EMBED_DIM), None):
        raise RuntimeError(f"the {TASK} model returns {short} dimensions, the schema holds {EMBED_DIM}")
    return [v[:EMBED_DIM] for v in vectors]


async def _vectors(pictures: Sequence[bytes]) -> list[list[float] | None]:
    """A vector for each picture; None for one the model rejects. Raises when the service itself fails."""
    try:
        return list(await embed(pictures))
    except APIStatusError as e:
        if e.status_code not in _REJECTED:
            raise
        if len(pictures) == 1:
            LOGGER.warning("a chat picture was rejected by the embedding model: {}", e.message[:200])
            return [None]
    return [v for picture in pictures for v in await _vectors([picture])]


async def _embed_batch(model: str) -> int:
    async with get_session() as session:
        rows = (await session.execute(_WITHOUT_VECTOR, {"model": model, "limit": _BATCH})).all()
    readable: dict[int, bytes] = {}
    for row in rows:
        try:
            readable[row.id] = await asyncio.to_thread(for_embedding, row.data)
        except Unreadable:
            LOGGER.warning("chat picture {} cannot be decoded", row.id)
    vectors: dict[int, Any] = {}
    if readable:
        vectors = dict(zip(readable, await _vectors(list(readable.values())), strict=True))
    if rows:
        done = [{"id": r.id, "embed_model": model, "embedding": vectors.get(r.id)} for r in rows]
        async with get_session() as session:
            await session.execute(update(ChatImage), done)
    return len(rows)


async def embed_pending() -> int:
    """Embed the pictures without a vector of the route's model, newest first; how many it went through."""
    model = registry.route(TASK).model
    total = 0
    for _ in range(_MAX_BATCHES):
        done = await _embed_batch(model)
        total += done
        if done < _BATCH:
            break
    return total


async def evict(max_bytes: int) -> int:
    """Drop the cached copies of the pictures not seen for longest, down to ``max_bytes``; how many. Their vectors
    and messages stay."""
    async with get_session() as session:
        result = await session.execute(_EVICT, {"limit": max_bytes})
        return result.rowcount  # pyright: ignore[reportAttributeAccessIssue]
