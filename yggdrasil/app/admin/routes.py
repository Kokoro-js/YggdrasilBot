"""Task → model routes and embedding spaces."""

from datetime import datetime

from fastapi import APIRouter
from pydantic import BaseModel, Field
from sqlalchemy import select, text

from yggdrasil.app.admin.auth import Actor
from yggdrasil.app.admin.common import Ok
from yggdrasil.app.worker.tasks import reembed_space
from yggdrasil.core.audit import Unavailable, audited_write, get_or_404
from yggdrasil.core.db.base import EMBED_DIM
from yggdrasil.core.db.models import EmbedSpace, Provider
from yggdrasil.core.db.session import get_session
from yggdrasil.core.schema import NEEDS_CONFIRM
from yggdrasil.domain.memory.vectors import EMBED_SPACE_LOCK_KEY
from yggdrasil.domain.stores import routes as routes_store
from yggdrasil.domain.stores.routes import RouteIn, RouteLimits, RouteOut, TaskRouteRow

__all__ = ["RouteIn", "RouteLimits", "RouteOut", "TaskRouteRow", "router"]

router = APIRouter(tags=["routes"])


@router.get("/routes")
async def list_routes() -> list[TaskRouteRow]:
    return await routes_store.list_routes()


@router.put("/routes/{task}")
async def upsert_route(task: str, body: RouteIn, actor: Actor) -> TaskRouteRow:
    return await routes_store.upsert_route(task, body, actor)


@router.delete("/routes/{task}", openapi_extra=NEEDS_CONFIRM)
async def delete_route(task: str, actor: Actor) -> Ok:
    await routes_store.delete_route(task, actor)
    return Ok()


class EmbedSpaceOut(BaseModel):
    id: int
    provider_id: int
    provider_name: str | None
    model: str
    dim: int
    active: bool
    status: str
    created_at: datetime
    updated_at: datetime


class EmbedSpaceIn(BaseModel):
    provider_id: int
    model: str = Field(min_length=1)


def _space_out(e: EmbedSpace, provider_name: str | None) -> EmbedSpaceOut:
    return EmbedSpaceOut(
        id=e.id,
        provider_id=e.provider_id,
        provider_name=provider_name,
        model=e.model,
        dim=e.dim,
        active=e.active,
        status=e.status,
        created_at=e.created_at,
        updated_at=e.updated_at,
    )


@router.get("/embed-spaces")
async def list_embed_spaces() -> list[EmbedSpaceOut]:
    async with get_session() as s:
        rows = (
            await s.execute(
                select(EmbedSpace, Provider.name)
                .join(Provider, Provider.id == EmbedSpace.provider_id, isouter=True)
                .order_by(EmbedSpace.id.desc())
            )
        ).all()
    return [_space_out(e, name) for e, name in rows]


async def _kick_reembed(space_id: int) -> None:
    try:
        await reembed_space.kiq(space_id)
    except Exception as e:
        raise Unavailable(f"重嵌入任务入队失败: {e}") from e


@router.post("/embed-spaces", openapi_extra=NEEDS_CONFIRM)
async def create_embed_space(body: EmbedSpaceIn, actor: Actor) -> EmbedSpaceOut:
    """Create a (not yet active) space and enqueue re-embedding of all memory into it."""
    async with audited_write(actor, "embed_space", "create") as c:
        provider = await get_or_404(c.session, Provider, body.provider_id, f"provider {body.provider_id} ")
        e = EmbedSpace(provider_id=body.provider_id, model=body.model.strip(), dim=EMBED_DIM, active=False)
        c.session.add(e)
        await c.session.flush()
        c.entity_id, c.detail = str(e.id), {"provider_id": e.provider_id, "model": e.model}
    await _kick_reembed(e.id)
    return _space_out(e, provider.name)


@router.post("/embed-spaces/{space_id}/reembed", openapi_extra=NEEDS_CONFIRM)
async def reembed_embed_space(space_id: int, actor: Actor) -> Ok:
    """Re-enqueue re-embedding (e.g. after the worker was down when the space was created)."""
    async with audited_write(actor, "embed_space", "reembed", space_id) as c:
        await get_or_404(c.session, EmbedSpace, space_id, "向量空间")
    await _kick_reembed(space_id)
    return Ok()


@router.delete("/embed-spaces/{space_id}")
async def delete_embed_space(space_id: int, actor: Actor) -> Ok:
    """Delete an embedding space and cascade-delete its vectors (memories themselves are kept)."""
    async with audited_write(actor, "embed_space", "delete", space_id, reload=True) as c:
        await c.session.execute(text("SELECT pg_advisory_xact_lock(hashtext(:k))"), {"k": EMBED_SPACE_LOCK_KEY})
        e = await get_or_404(c.session, EmbedSpace, space_id, "向量空间")
        c.detail = {"provider_id": e.provider_id, "model": e.model, "active": e.active, "status": e.status}
        await c.session.delete(e)
        await c.session.flush()
    return Ok()
