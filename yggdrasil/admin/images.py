"""The pictures members sent: search by content, the picture itself, and how far the index is."""

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Literal

import httpx
from fastapi import APIRouter, Query, Response
from openai import OpenAIError
from pydantic import BaseModel
from sqlalchemy import func, select

from yggdrasil.admin.common import Page, not_found, unavailable
from yggdrasil.db.models import ChatImage, ChatImageBlob
from yggdrasil.db.session import get_session
from yggdrasil.gallery import search
from yggdrasil.llm.registry import TaskNotConfigured
from yggdrasil.media import IMAGE_MAX_DOWNLOAD, media_bytes, media_type
from yggdrasil.media.cache import cached
from yggdrasil.media.handles import Handle
from yggdrasil.qq import client
from yggdrasil.tools.errors import ToolError

router = APIRouter(prefix="/images", tags=["images"])

type ImageStatus = Literal["pending", "cached", "evicted", "failed", "sticker"]
_NO_ROUTE = "没有配置「图片向量」路由，不能按内容搜图"


class ImageSentOut(BaseModel):
    message_id: int
    group_id: int
    user_id: int
    sender_name: str
    sent_at: datetime
    text: str


class ImageOut(BaseModel):
    id: int
    status: ImageStatus
    width: int | None
    height: int | None
    frames: int | None
    times: int  # messages in the filtered scope that carried it
    first_sent: datetime
    similarity: float | None  # None when listed by time
    sent: list[ImageSentOut]  # newest first, the latest few


class ImageStats(BaseModel):
    total: int
    indexed: int  # have a vector
    pending: int  # waiting for the download
    failed: int
    cached: int
    cached_bytes: int


async def query_vector(q: str) -> list[float]:
    """The vector to search pictures with; 503 with a reason when the model cannot give one."""
    try:
        return await search.query_vector(q)
    except TaskNotConfigured as e:
        raise unavailable(_NO_ROUTE) from e
    except ToolError as e:
        raise unavailable(str(e)) from e
    except OpenAIError as e:
        raise unavailable(f"图片向量模型出错：{type(e).__name__}") from e


@router.get("")
async def search_images(
    q: str | None = Query(None, description="what the picture shows; without it (and like) the newest come first"),
    like: int | None = Query(None, description="id of a picture to find similar ones of"),
    group_id: int | None = None,
    user_id: int | None = None,
    kind: Literal["photo", "sticker"] | None = None,
    days: int | None = Query(None, ge=1),
    limit: int = Query(60, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> Page[ImageOut]:
    vector = None
    if like is not None:
        try:
            vector = await search.vector_of(like)
        except TaskNotConfigured as e:
            raise unavailable(_NO_ROUTE) from e
        if vector is None:
            raise not_found("这张图的向量")
    elif q and q.strip():
        vector = await query_vector(q.strip())
    scope = search.Scope(
        group_id=group_id,
        user_id=user_id,
        sticker=None if kind is None else kind == "sticker",
        since=datetime.now(UTC) - timedelta(days=days) if days else None,
    )
    found, total = await search.find(scope, vector, limit=limit, offset=offset)
    items = [
        ImageOut(
            id=p.id,
            status=p.status,  # pyright: ignore[reportArgumentType]
            width=p.width,
            height=p.height,
            frames=p.frames,
            times=p.times,
            first_sent=p.first_sent,
            similarity=p.similarity,
            sent=[
                ImageSentOut(
                    message_id=s.message_id,
                    group_id=s.group_id,
                    user_id=s.user_id,
                    sender_name=s.sender_name,
                    sent_at=s.sent_at,
                    text=s.text,
                )
                for s in p.sent
            ],
        )
        for p in found
    ]
    return Page[ImageOut](items=items, total=total)


@router.get("/stats")
async def image_stats() -> ImageStats:
    async with get_session() as s:
        row = (
            await s.execute(
                select(
                    func.count(),
                    func.count(ChatImage.embedding),
                    func.count().filter(ChatImage.status == "pending"),
                    func.count().filter(ChatImage.status == "failed"),
                )
            )
        ).one()
        cache = (await s.execute(select(func.count(), func.coalesce(func.sum(ChatImageBlob.size), 0)))).one()
    return ImageStats(
        total=row[0], indexed=row[1], pending=row[2], failed=row[3], cached=cache[0], cached_bytes=int(cache[1])
    )


@router.get("/{image_id}/image", response_class=Response, responses={200: {"content": {"image/*": {}}}})
async def chat_image(image_id: int) -> Response:
    """The picture: our copy, else through a fresh QQ link for as long as QQ has it."""
    async with get_session() as s:
        row = (
            await s.execute(select(ChatImage.sha1, ChatImage.ref, ChatImage.url).where(ChatImage.id == image_id))
        ).first()
    if row is None:
        raise not_found("图片")
    data = await cached(row.sha1)
    if data is None and (qq := client.connected()) is not None:
        handle = Handle("img", "image", {"ref": row.ref, "url": row.url})
        try:
            async with asyncio.timeout(20):
                data, _ = await media_bytes(qq, None, 0, handle, IMAGE_MAX_DOWNLOAD)
        except (ToolError, httpx.HTTPError, TimeoutError):
            data = None
    if data is None:
        raise not_found("图片（缓存里没有，QQ 上也可能删了）")
    # Named by its content: it never changes.
    return Response(data, media_type=media_type(data), headers={"Cache-Control": "private, max-age=86400"})
