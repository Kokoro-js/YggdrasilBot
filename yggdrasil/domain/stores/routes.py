"""Task → model routes (pure config store; embed-space reembed jobs stay in ``yggdrasil.app.admin.routes``)."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import select

from yggdrasil.core.audit import Invalid, audited_write, get_or_404, not_found
from yggdrasil.core.db.models import Provider, TaskRoute
from yggdrasil.core.db.session import get_session
from yggdrasil.core.schema import ModelCaps
from yggdrasil.llm.catalog import MANUAL_PREFIX, UPSTREAM_PREFIX
from yggdrasil.llm.tasks import TASKS

_NEED_LABELS = {"vision": "看图", "tools": "工具调用", "reasoning": "思考", "image_output": "出图"}
_THINKING_LEVELS = {"minimal", "low", "medium", "high", "xhigh"}


class RouteLimits(BaseModel):
    request_limit: int | None = Field(default=None, ge=1)
    tool_calls_limit: int | None = Field(default=None, ge=0)
    total_tokens_limit: int | None = Field(default=None, ge=1)


class RouteIn(BaseModel):
    provider_id: int
    model: str = Field(min_length=1)
    params: dict[str, Any] = Field(default_factory=dict, description="temperature, max_tokens, top_p, extra_body …")
    fallback_provider_id: int | None = None
    fallback_model: str | None = None
    limits: RouteLimits = RouteLimits()


class RouteOut(RouteIn):
    updated_at: datetime


class TaskRouteRow(BaseModel):
    task: str
    label: str
    route: RouteOut | None


def _row(task: str, r: TaskRoute | None) -> TaskRouteRow:
    route = None if r is None else RouteOut.model_validate(r, from_attributes=True)
    return TaskRouteRow(task=task, label=TASKS[task].label, route=route)


def _check_task(task: str) -> None:
    if task not in TASKS:
        raise not_found(f"任务 {task} ")


def _thinking_needs(params: dict[str, Any]) -> tuple[str, ...]:
    """``params.thinking`` (a level; unset = model default) asks for a reasoning model.

    No "off": Claude 5 rejects ``thinking.type=disabled`` and pydantic-ai sends nothing for
    ``false``, so it would silently mean "default".
    """
    level = params.get("thinking")
    if level is None:
        return ()
    if level in _THINKING_LEVELS:
        return ("reasoning",)
    raise Invalid("thinking 只能是 minimal / low / medium / high / xhigh，不设置表示由模型决定")


def _missing_caps(task: str, p: Provider, model: str, extra: tuple[str, ...] = ()) -> str | None:
    """Why ``model`` can't serve ``task`` per its known capabilities; None if fine or unknown."""
    raw = (p.model_caps or {}).get(model)
    if raw is None:
        return None
    caps = ModelCaps.model_validate(raw)
    missing = [_NEED_LABELS[n] for n in (*TASKS[task].needs, *extra) if not getattr(caps, n)]
    if not missing:
        return None
    if caps.catalog_id.startswith(MANUAL_PREFIX):
        source = "手动填写"
    elif caps.catalog_id.startswith(UPSTREAM_PREFIX):
        source = "上游 /models"
    else:
        source = f"models.dev: {caps.catalog_id}"
    return f"{p.name}/{model}（{source}）不支持{'、'.join(missing)}，不能用于 {task}"


async def list_routes() -> list[TaskRouteRow]:
    async with get_session() as s:
        rows = {r.task: r for r in (await s.scalars(select(TaskRoute))).all()}
    return [_row(t, rows.get(t)) for t in TASKS]


async def get_route(task: str) -> RouteOut | None:
    async with get_session() as s:
        r = await s.get(TaskRoute, task)
        return None if r is None else RouteOut.model_validate(r, from_attributes=True)


async def upsert_route(task: str, body: RouteIn, actor: str) -> TaskRouteRow:
    _check_task(task)
    fallback_model = (body.fallback_model or "").strip() or None
    fallback_provider_id = body.fallback_provider_id if fallback_model else None
    thinking = _thinking_needs(body.params)
    if (
        task in ("image", "image_precise")
        and (api := body.params.get("api")) is not None
        and api not in ("auto", "openrouter", "openai", "gemini")
    ):
        raise Invalid(f"{task} 路由的 api 参数只能是 auto / openrouter / openai / gemini")
    if (
        task == "sticker_pick"
        and (api := body.params.get("api")) is not None
        and api not in ("auto", "openrouter", "openai", "google")
    ):
        raise Invalid(f"{task} 路由的 api 参数只能是 auto / openrouter / openai / google")
    async with audited_write(actor, "route", "upsert", task, reload=True) as c:
        for pid, model in {(body.provider_id, body.model.strip()), (fallback_provider_id, fallback_model)}:
            if pid is None or model is None:
                continue
            p = await get_or_404(c.session, Provider, pid, f"provider {pid} ")
            if why := _missing_caps(task, p, model, thinking):
                raise Invalid(why)
        r = await c.session.get(TaskRoute, task)
        if r is None:
            r = TaskRoute(task=task)
            c.session.add(r)
        r.provider_id = body.provider_id
        r.model = body.model.strip()
        r.params = body.params
        r.fallback_provider_id = fallback_provider_id
        r.fallback_model = fallback_model
        r.limits = body.limits.model_dump(exclude_none=True)
        c.detail = {"provider_id": r.provider_id, "model": r.model, "fallback_model": fallback_model}
    return _row(task, r)


async def delete_route(task: str, actor: str) -> None:
    _check_task(task)
    async with audited_write(actor, "route", "delete", task, reload=True) as c:
        await c.session.delete(await get_or_404(c.session, TaskRoute, task, f"任务 {task} 的路由"))
