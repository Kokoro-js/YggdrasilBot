"""The management tools: of the ops agent, and of a superuser's chat run that loads them (``agent.skills.ops``). Only
superusers ever get them: checked before the agent is built, and again by every call.

Writes go through the dashboard's own handlers, so validation, the ``config_audit`` row (actor
``qq:<uid>``) and the hot reload are identical to the dashboard. Each undoable write pushes the
previous state onto a per-user Redis stack that ``undo_last_change`` pops.

A call that must not run on the model's word alone is held instead (``_hold``): the superuser sees what was asked for
and it runs once a later message of theirs confirms it (``confirm_pending``). In an ops run those are the dashboard
routes marked ``admin.common.NEEDS_CONFIRM``, and so in a superuser's private chat run; in a group's chat run
(``OpsState.ask_first``), where nobody typed ``ops``, every call that changes something.
"""

import asyncio
import inspect
import json
import re
import time
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from typing import Any, Literal, get_type_hints

from fastapi import HTTPException
from pydantic import BaseModel, TypeAdapter
from pydantic_ai import RunContext, Tool
from pydantic_core import to_jsonable_python
from sqlalchemy import func, select

from yggdrasil import events
from yggdrasil.agent.deps import Deps, OpsState, QuotedMessage
from yggdrasil.agent.tools import tools_for
from yggdrasil.audit import DomainError, audited_write
from yggdrasil.backfill import request_backfill
from yggdrasil.core.log import LOGGER
from yggdrasil.core.metrics import TOOL_CALLS, TOOL_DURATION
from yggdrasil.db.models import (
    BotEvent,
    CommandTrigger,
    ConfigAudit,
    Group,
    Invocation,
    Provider,
    ReviewItem,
    TaskRoute,
)
from yggdrasil.db.session import get_session
from yggdrasil.kv import redis_client
from yggdrasil.moderation import review as review_mod
from yggdrasil.ops import panel
from yggdrasil.people import label, names_in_groups, self_label
from yggdrasil.qq.model import Protocol, QQError
from yggdrasil.runtime import snapshot
from yggdrasil.schema import BotReply
from yggdrasil.settings import Settings, effective_settings
from yggdrasil.stores import bans as bans_store
from yggdrasil.stores import groups as groups_store
from yggdrasil.stores import routes as routes_store
from yggdrasil.stores import settings as settings_store
from yggdrasil.stores import triggers as triggers_store
from yggdrasil.tools.errors import ToolError

_UNDO_KEEP = 20
_UNDO_TTL_S = 7 * 86400


def _ops(deps: Deps) -> OpsState:
    """Return ``deps.ops``, creating a default ``OpsState`` when absent."""
    if deps.ops is None:
        deps.ops = OpsState()
    return deps.ops


@dataclass
class OpsDeps(Deps):
    """Compatibility helper that constructs a ``Deps`` with ``OpsState`` pre-attached."""

    quoted: QuotedMessage | None = None
    held: str | None = None
    ask_first: bool = False
    waiting: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.ops is None:
            self.ops = OpsState(quoted=self.quoted, held=self.held, ask_first=self.ask_first, waiting=self.waiting)


# True while ``confirm_pending`` runs what the superuser confirmed. Per task, so a call the model makes beside
# ``confirm_pending`` in the same response is still held.
_CONFIRMED: ContextVar[bool] = ContextVar("ops_confirmed", default=False)
_HOLDING = asyncio.Lock()


def _ask_first(ctx: RunContext[Deps]) -> bool:
    """Whether a call that changes something has to wait for the superuser's confirmation."""
    return _ops(ctx.deps).ask_first and not _CONFIRMED.get()


async def _hold(ctx: RunContext[Deps], tool: str, args: dict[str, Any], what: str) -> str:
    """Write the call down instead of running it. A run's held calls wait together and replace what waited before."""
    state = _ops(ctx.deps)
    async with _HOLDING:
        state.waiting.append({"tool": tool, "args": to_jsonable_python(args)})
        await panel.hold(ctx.deps.user_id, json.dumps(state.waiting, ensure_ascii=False))
    if ctx.deps.task == "ops":
        say, how = "用 mode=reply ", "发「ops 确认」"
    elif ctx.deps.group_id is None:
        say, how = "在回答里", "回复「确认」"
    else:
        say, how = "在回答里", "回复你这条回答说「确认」（或者 @ 你说「确认」）"
    return (
        f"[待确认] {what} 还没有执行：这个操作要管理员本人确认。{say}告诉管理员具体要做什么、会影响什么，"
        f"请他在 {panel.HOLD_S // 60} 分钟内{how}。不要再调一次，也不要换别的办法去做。"
    )


async def _labeler(
    ctx: RunContext[Deps], pairs: list[tuple[int | None, int | None]]
) -> Callable[[int | None, int | None], str | int | None]:
    """``名字(QQ)`` for users in listed rows (one alias lookup); the bot itself as ``{bot_name}(你)``."""
    names = await names_in_groups(pairs)
    self_id = ctx.deps.qq.self_id
    me = self_label(snapshot().settings(None).persona.name)

    def who(group_id: int | None, user_id: int | None) -> str | int | None:
        if not user_id:
            return user_id
        if user_id == self_id:
            return me
        return label(names.get((group_id, user_id)) if group_id else None, user_id)

    return who


def _op[**P](
    name: str, *, write: bool = False, hold_self: bool = False
) -> Callable[[Callable[P, Awaitable[str]]], Callable[P, Awaitable[str]]]:
    def deco(fn: Callable[P, Awaitable[str]]) -> Callable[P, Awaitable[str]]:
        @wraps(fn)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> str:
            ctx = args[0]
            assert isinstance(ctx, RunContext)
            ctx.deps.tool_counts[name] += 1
            started, outcome = time.perf_counter(), "ok"
            try:
                if ctx.deps.user_id not in snapshot().superusers:
                    raise ToolError("只有超级管理员能用管理工具")
                if write and not hold_self and _ask_first(ctx):
                    asked = inspect.signature(fn).bind(*args, **kwargs).arguments
                    return await _hold(ctx, name, dict(list(asked.items())[1:]), name)
                result = await fn(*args, **kwargs)
                if write and not result.startswith("[待确认]"):
                    ctx.deps.actions.append(result)
                return result
            except DomainError as e:
                outcome = "error"
                ctx.deps.notes.failed(ctx.tool_call_id)
                return f"[失败] {_detail(e.detail)}"
            except review_mod.ReviewError as e:
                outcome = "error"
                ctx.deps.notes.failed(ctx.tool_call_id)
                return f"[失败] {e}"
            except HTTPException as e:
                outcome = "error"
                ctx.deps.notes.failed(ctx.tool_call_id)
                return f"[失败] {_detail(e.detail)}"
            except ToolError as e:
                outcome = "error"
                ctx.deps.notes.failed(ctx.tool_call_id)
                return f"[失败] {e}"
            except QQError as e:
                outcome = "error"
                ctx.deps.notes.failed(ctx.tool_call_id)
                return f"[失败] QQ：{str(e)[:300]}"
            except Exception as e:
                outcome = "error"
                ctx.deps.notes.failed(ctx.tool_call_id)
                LOGGER.opt(exception=e).warning("ops tool {} failed", name)
                return f"[失败] {type(e).__name__}: {str(e)[:300]}"
            finally:
                elapsed = time.perf_counter() - started
                ctx.deps.tool_seconds[name] += elapsed
                TOOL_CALLS.add(1, {"tool": f"ops.{name}", "outcome": outcome})
                TOOL_DURATION.record(elapsed, {"tool": f"ops.{name}"})

        return wrapper

    return deco


def _detail(detail: Any) -> str:
    """FastAPI error detail (string or validation list) as one line."""
    if isinstance(detail, list):
        return "；".join(f"{'.'.join(str(x) for x in d.get('loc', [])[1:])}: {d.get('msg')}" for d in detail)
    return str(detail)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _clip(text: str) -> str:
    if len(text) > _MAX_CHARS:
        return text[:_MAX_CHARS] + f"…（已截断，共 {len(text)} 字符；需要的话换更精确的接口或参数）"
    return text


# --- undo stack ----------------------------------------------------------------


def _undo_key(user_id: int) -> str:
    return f"ygg:ops:undo:{user_id}"


async def _push_undo(deps: Deps, label: str, step: dict[str, Any]) -> None:
    r = redis_client()
    key = _undo_key(deps.user_id)
    await r.lpush(key, _json({"label": label, **step}))
    await r.ltrim(key, 0, _UNDO_KEEP - 1)
    await r.expire(key, _UNDO_TTL_S)


def merge_patch(doc: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """RFC 7386-style: nested dicts merge, ``None`` removes the key (back to the inherited value)."""
    out = dict(doc)
    for key, value in patch.items():
        if value is None:
            out.pop(key, None)
        elif isinstance(value, dict) and isinstance(out.get(key), dict):
            merged = merge_patch(out[key], value)
            if merged:
                out[key] = merged
            else:
                out.pop(key)
        else:
            out[key] = value
    return out


# --- read ----------------------------------------------------------------------


@_op("status")
async def status(ctx: RunContext[Deps]) -> str:
    """当前配置版本、启用的群、已配置的路由、待审核数量。"""
    snap = snapshot()
    async with get_session() as s:
        pending = await s.scalar(select(func.count()).select_from(ReviewItem).where(ReviewItem.status == "pending"))
    groups = [f"{g.name}({g.group_id})" for g in snap.groups.values() if g.enabled]
    return _json(
        {
            "config_version": snap.version,
            "enabled_groups": groups,
            "routes": sorted(snap.routes),
            "pending_reviews": pending,
        }
    )


@_op("get_settings")
async def get_settings(ctx: RunContext[Deps], group_id: int | None = None, section: str | None = None) -> str:
    """查看设置。group_id 为空看全局；section 指定一节（persona、interaction、moderation、ratelimit、context、
    tools、memory、privacy）时额外返回这一节的生效值。stored 是手动改过的部分，没写的项用默认值或全局值。"""
    base = await settings_store.global_doc()
    stored = base
    if group_id is not None:
        async with get_session() as s:
            g = await s.get(Group, group_id)
            if g is None:
                raise ToolError(f"群 {group_id} 不在列表里")
            stored = dict(g.settings)
    out: dict[str, Any] = {"scope": f"group {group_id}" if group_id is not None else "global", "stored": stored}
    if section:
        effective = effective_settings(base, stored if group_id is not None else None)
        if section not in Settings.model_fields:
            raise ToolError(f"没有 {section} 这一节，可选：{', '.join(Settings.model_fields)}")
        out["effective"] = {section: getattr(effective, section).model_dump(mode="json")}
    return _json(out)


@_op("settings_reference")
async def settings_reference(ctx: RunContext[Deps], section: str) -> str:
    """某一节设置有哪些字段：类型、默认值、说明。改设置前先查字段名。"""
    info = Settings.model_fields.get(section)
    model = info.annotation if info else None
    if not (isinstance(model, type) and issubclass(model, BaseModel)):
        raise ToolError(f"没有 {section} 这一节，可选：{', '.join(Settings.model_fields)}")
    defaults = model().model_dump(mode="json")
    return _json(
        {
            name: {
                "type": str(f.annotation).replace("typing.", ""),
                "default": defaults.get(name),
                "desc": f.description,
            }
            for name, f in model.model_fields.items()
        }
    )


@_op("list_groups")
async def list_groups(ctx: RunContext[Deps]) -> str:
    """所有已知的群：群号、名称、是否启用、有没有单群设置覆盖。"""
    groups = await groups_store.list_groups()
    return _json(
        [{"group_id": g.group_id, "name": g.name, "enabled": g.enabled, "overrides": g.settings} for g in groups]
    )


@_op("list_routes")
async def list_routes(ctx: RunContext[Deps]) -> str:
    """每个任务用的 provider、模型和兜底模型，以及可用的 provider 和它们的模型列表。"""
    snap = snapshot()
    names = {p.id: p.name for p in snap.providers.values()}
    routes = {
        t: {
            "provider": names.get(r.provider_id),
            "model": r.model,
            "fallback": f"{names.get(r.fallback_provider_id or 0)}/{r.fallback_model}" if r.fallback_model else None,
        }
        for t, r in snap.routes.items()
    }
    providers = {p.name: list(p.models) for p in snap.providers.values() if p.enabled}
    return _json({"routes": routes, "providers": providers})


@_op("list_triggers")
async def list_triggers(ctx: RunContext[Deps]) -> str:
    """所有触发规则（id、handler、范围、匹配方式、关键词、优先级、是否启用）。"""
    rows = await triggers_store.list_triggers()
    return _json(
        [
            t.model_dump(
                include={
                    "id",
                    "handler",
                    "scope",
                    "group_id",
                    "match_type",
                    "patterns",
                    "priority",
                    "enabled",
                    "allowed_roles",
                    "note",
                }
            )
            for t in rows
        ]
    )


@_op("list_reviews")
async def list_reviews(
    ctx: RunContext[Deps], status: Literal["pending", "approved", "rejected", "expired"] = "pending"
) -> str:
    """审核队列（默认只看待审核）：R 号、群、请求、候选回复开头、审核结果。"""
    rows, _total = await review_mod.list_reviews(status=status, limit=20, offset=0)
    return _json(
        [
            {
                "id": f"R{r.id}",
                "group_id": r.group_id,
                "request": r.request_text[:200],
                "reply": " ".join(s.content for s in BotReply.model_validate(r.reply).sections)[:200],
                "verdict": {k: r.verdict.get(k) for k in ("verdict", "score", "categories") if k in r.verdict},
            }
            for r in rows
        ]
    )


@_op("recent_invocations")
async def recent_invocations(ctx: RunContext[Deps], limit: int = 10) -> str:
    """最近的调用记录：时间、群、触发人、handler、状态、耗时、错误。"""
    async with get_session() as s:
        rows = (
            await s.scalars(select(Invocation).order_by(Invocation.created_at.desc()).limit(min(max(limit, 1), 30)))
        ).all()
    who = await _labeler(ctx, [(i.group_id, i.user_id) for i in rows])
    return _json(
        [
            {
                "at": i.created_at.astimezone().strftime("%m-%d %H:%M"),
                "group": i.group_id,
                "user": who(i.group_id, i.user_id),
                "handler": i.handler,
                "status": i.status,
                "ms": i.duration_ms,
                "error": (i.error or "")[:200] or None,
            }
            for i in rows
        ]
    )


# --- write ---------------------------------------------------------------------


@_op("update_settings", write=True)
async def update_settings(ctx: RunContext[Deps], patch: dict[str, Any], group_id: int | None = None) -> str:
    """修改设置。patch 是按节嵌套的部分设置，例如 {"moderation": {"default_rule": {"threshold": 0.9}}}；
    值写 null 表示删掉这项手动设置（恢复默认，或单群恢复成全局值）。group_id 为空改全局，否则只改这个群。"""
    if group_id is None:
        before = await settings_store.global_doc()
        after = merge_patch(before, patch)
        await settings_store.put_global_settings(after, ctx.deps.actor)
    else:
        async with get_session() as s:
            g = await s.get(Group, group_id)
            if g is None:
                raise ToolError(f"群 {group_id} 不在列表里")
            before = dict(g.settings)
        after = merge_patch(before, patch)
        await settings_store.put_group_settings(group_id, after, ctx.deps.actor)
    scope = "全局" if group_id is None else f"群 {group_id} "
    await _push_undo(ctx.deps, f"{scope}设置", {"kind": "settings", "group_id": group_id, "doc": before})
    return f"已修改{scope}设置：{_json(patch)}"


@_op("set_group", write=True)
async def set_group(ctx: RunContext[Deps], group_id: int, enabled: bool | None = None, name: str | None = None) -> str:
    """启用或停用一个群（不在列表里的会新建），或者改群名。只改传入的项。只知道群名时，
    先用 qq_api 查 bot 加入的群列表找到群号；新建时把群名一起传进来。"""
    async with get_session() as s:
        g = await s.get(Group, group_id)
        prev = {"name": g.name, "enabled": g.enabled} if g else None
    if prev is None and enabled is None:
        raise ToolError(f"群 {group_id} 不在列表里，要新增请同时指定 enabled")
    body = groups_store.GroupIn(
        name=name if name is not None else (prev or {}).get("name", ""),
        enabled=enabled if enabled is not None else bool(prev and prev["enabled"]),
        settings=None,
    )
    out = await groups_store.upsert_group(group_id, body, ctx.deps.actor)
    await _push_undo(ctx.deps, f"群 {group_id}", {"kind": "group", "group_id": group_id, "prev": prev})
    return f"群 {out.group_id}（{out.name}）：{'启用' if out.enabled else '停用'}"


@_op("backfill_group", write=True)
async def backfill_group(ctx: RunContext[Deps], group_id: int) -> str:
    """回填一个群的历史消息（后台进行，数量由 memory.backfill_messages 决定）。不能撤销。"""
    if not await groups_store.group_exists(group_id):
        raise ToolError(f"群 {group_id} 不存在")
    if not request_backfill(group_id):
        raise ToolError("这个群的回填正在进行中")
    async with audited_write(ctx.deps.actor, "group", "backfill", group_id, reload=False):
        pass
    return f"已开始回填群 {group_id}"


@_op("decide_review", write=True, hold_self=True)
async def decide_review(
    ctx: RunContext[Deps],
    action: Literal["approve", "reject", "edit"],
    review_id: int | None = None,
    text: str | None = None,
) -> str:
    """处理审核：approve 通过并发送原回复，reject 拒绝，edit 把 text 作为回复发出。review_id 不写时，
    用被回复的审核通知里的 R 号；还没有就取唯一一条待审核。不能撤销。"""
    quoted = _ops(ctx.deps).quoted
    if review_id is None and quoted and (m := re.search(r"R(\d+)", quoted.text)):
        review_id = int(m.group(1))
    if review_id is None:
        rows, total = await review_mod.list_reviews(status="pending", limit=5, offset=0)
        if total != 1:
            raise ToolError(f"待审核有 {total} 条，请说明是哪一条（R 号）")
        review_id = rows[0].id
    # M9: resolve the concrete R-id before holding so confirmation always acts on that exact review.
    if _ask_first(ctx):
        return await _hold(
            ctx,
            "decide_review",
            {"action": action, "review_id": review_id, "text": text},
            f"decide_review R{review_id}",
        )
    out = await review_mod.decide(review_id, action, ctx.deps.actor, edited_text=text if action == "edit" else None)
    return f"R{out.id} → {out.status}"


class TriggerSpec(triggers_store.TriggerIn):
    """Same fields and checks as the dashboard's trigger form."""


@_op("save_trigger", write=True)
async def save_trigger(ctx: RunContext[Deps], trigger: TriggerSpec, trigger_id: int | None = None) -> str:
    """新增（trigger_id 为空）或修改一条触发规则。修改时要传完整的规则，先用 list_triggers 看原值。"""
    prev = None
    if trigger_id is not None:
        async with get_session() as s:
            row = await s.get(CommandTrigger, trigger_id)
            if row is None:
                raise ToolError(f"规则 {trigger_id} 不存在")
            prev = triggers_store.TriggerIn.model_validate(row, from_attributes=True).model_dump()
        out = await triggers_store.update_trigger(trigger_id, trigger, ctx.deps.actor)
    else:
        out = await triggers_store.create_trigger(trigger, ctx.deps.actor)
    await _push_undo(ctx.deps, f"触发规则 {out.id}", {"kind": "trigger", "id": out.id, "prev": prev})
    return f"规则 {out.id} 已保存"


@_op("delete_trigger", write=True)
async def delete_trigger(ctx: RunContext[Deps], trigger_id: int) -> str:
    """删除一条触发规则。"""
    async with get_session() as s:
        row = await s.get(CommandTrigger, trigger_id)
        if row is None:
            raise ToolError(f"规则 {trigger_id} 不存在")
        prev = triggers_store.TriggerIn.model_validate(row, from_attributes=True).model_dump()
    await triggers_store.delete_trigger(trigger_id, ctx.deps.actor)
    await _push_undo(ctx.deps, f"删除规则 {trigger_id}", {"kind": "trigger", "id": None, "prev": prev})
    return f"规则 {trigger_id} 已删除"


async def _provider_id(name: str) -> int:
    async with get_session() as s:
        pid = await s.scalar(select(Provider.id).where(Provider.name == name))
    if pid is None:
        raise ToolError(f"没有叫 {name} 的 provider")
    return pid


@_op("set_route", write=True)
async def set_route(
    ctx: RunContext[Deps],
    task: str,
    provider: str,
    model: str,
    fallback_provider: str | None = None,
    fallback_model: str | None = None,
) -> str:
    """更换某个任务的模型（provider 用名称）。不写兜底就去掉兜底；参数和限制保持不变。会按模型能力校验。"""
    async with get_session() as s:
        row = await s.get(TaskRoute, task)
        prev = (
            routes_store.RouteIn(
                provider_id=row.provider_id,
                model=row.model,
                params=dict(row.params),
                fallback_provider_id=row.fallback_provider_id,
                fallback_model=row.fallback_model,
                limits=routes_store.RouteLimits(**row.limits),
            ).model_dump()
            if row
            else None
        )
    body = routes_store.RouteIn(
        provider_id=await _provider_id(provider),
        model=model,
        params=(prev or {}).get("params", {}),
        fallback_provider_id=await _provider_id(fallback_provider) if fallback_provider and fallback_model else None,
        fallback_model=fallback_model if fallback_provider else None,
        limits=routes_store.RouteLimits(**(prev or {}).get("limits", {})),
    )
    await routes_store.upsert_route(task, body, ctx.deps.actor)
    await _push_undo(ctx.deps, f"路由 {task}", {"kind": "route", "task": task, "prev": prev})
    return f"{task} → {provider}/{model}"


@_op("undo_last_change", write=True, hold_self=True)
async def undo_last_change(ctx: RunContext[Deps], expected_label: str | None = None) -> str:
    """撤销你最近一次通过对话做的配置修改（设置、群、触发规则、路由）。连续调用会继续往前撤。审核和回填不能撤销。"""
    key = _undo_key(ctx.deps.user_id)
    # M10: peek before applying so a failed undo never discards the entry.
    raw = await redis_client().lindex(key, 0)  # pyright: ignore[reportGeneralTypeIssues]
    if raw is None:
        raise ToolError("没有可以撤销的修改")
    step = json.loads(str(raw))
    label = str(step["label"])
    # M9: pin the concrete step label before holding so confirmation cannot undo a different newer change.
    if _ask_first(ctx):
        return await _hold(ctx, "undo_last_change", {"expected_label": label}, f"撤销：{label}")
    if expected_label is not None and label != expected_label:
        raise ToolError(f"最近一次可撤销的修改已变成「{label}」（不是「{expected_label}」），为避免撤错未执行")
    actor, kind = ctx.deps.actor, step["kind"]
    if kind == "settings":
        if step["group_id"] is None:
            await settings_store.put_global_settings(step["doc"], actor)
        else:
            await settings_store.put_group_settings(step["group_id"], step["doc"], actor)
    elif kind == "group":
        if step["prev"] is None:
            await groups_store.delete_group(step["group_id"], actor)
        else:
            await groups_store.upsert_group(step["group_id"], groups_store.GroupIn(**step["prev"]), actor)
    elif kind == "trigger":
        if step["prev"] is None:
            await triggers_store.delete_trigger(step["id"], actor)
        elif step["id"] is None:
            await triggers_store.create_trigger(triggers_store.TriggerIn(**step["prev"]), actor)
        else:
            await triggers_store.update_trigger(step["id"], triggers_store.TriggerIn(**step["prev"]), actor)
    elif kind == "route":
        if step["prev"] is None:
            await routes_store.delete_route(step["task"], actor)
        else:
            await routes_store.upsert_route(step["task"], routes_store.RouteIn(**step["prev"]), actor)
    await redis_client().lrem(key, 1, str(raw))  # pyright: ignore[reportGeneralTypeIssues]
    return f"已撤销：{label}"


@_op("recall_message", write=True)
async def recall_message(ctx: RunContext[Deps]) -> str:
    """撤回被回复的那条 bot 消息。"""
    q = _ops(ctx.deps).quoted
    if q is None or not q.is_self or ctx.deps.group_id is None:
        raise ToolError("没有回复 bot 在群里发的消息")
    await ctx.deps.qq.recall(group_id=ctx.deps.group_id, user_id=ctx.deps.user_id, message_id=q.qq_message_id)
    return "已撤回"


@_op("list_events")
async def list_events(
    ctx: RunContext[Deps],
    kind: str | None = None,
    status: Literal["pending", "approved", "rejected", "expired", "failed"] | None = None,
    group_id: int | None = None,
    limit: int = 20,
) -> str:
    """bot 记录的事件（E 号）：加群邀请 request.group.invite、入群申请 request.group.add、好友申请 request.friend、
    bot 被踢/被禁言/管理员变动、成员进退群和禁言、掉线。kind 按前缀筛选（如 "request."），status 只对申请有意义。"""
    async with get_session() as s:
        q = select(BotEvent).order_by(BotEvent.at.desc()).limit(min(max(limit, 1), 50))
        if kind:
            q = q.where(BotEvent.kind.startswith(kind))
        if status:
            q = q.where(BotEvent.status == status)
        if group_id is not None:
            q = q.where(BotEvent.group_id == group_id)
        rows = (await s.scalars(q)).all()
    who = await _labeler(ctx, [(e.group_id, u) for e in rows for u in (e.user_id, e.operator_id)])
    return _json(
        [
            {
                "id": f"E{e.id}",
                "at": e.at.astimezone().strftime("%m-%d %H:%M"),
                "kind": e.kind,
                "group": e.group_id,
                "user": who(e.group_id, e.user_id),
                "operator": who(e.group_id, e.operator_id),
                "status": e.status,
                "comment": e.data.get("comment") or None,
            }
            for e in rows
        ]
    )


@_op("decide_request", write=True, hold_self=True)
async def decide_request(
    ctx: RunContext[Deps], approve: bool, event_id: int | None = None, reason: str | None = None
) -> str:
    """同意或拒绝一条待处理的申请（加群邀请、入群申请、好友申请）。event_id 不写时，用被回复的通知里的 E 号；
    还没有就取唯一一条待处理申请。同意加群邀请后要启用该群，再调 set_group。不能撤销。"""
    quoted = _ops(ctx.deps).quoted
    if event_id is None and quoted and (m := re.search(r"E(\d+)", quoted.text)):
        event_id = int(m.group(1))
    if event_id is None:
        async with get_session() as s:
            pending = (
                await s.scalars(select(BotEvent.id).where(BotEvent.status == "pending").order_by(BotEvent.at.desc()))
            ).all()
        if len(pending) != 1:
            raise ToolError(f"待处理的申请有 {len(pending)} 条，请说明是哪一条（E 号）")
        event_id = pending[0]
    # M9: resolve the concrete E-id before holding so confirmation always acts on that exact request.
    if _ask_first(ctx):
        return await _hold(
            ctx,
            "decide_request",
            {"approve": approve, "event_id": event_id, "reason": reason},
            f"decide_request E{event_id}",
        )
    try:
        row = await events.decide_request(event_id, approve, ctx.deps.actor, reason)
    except events.EventError as e:
        raise ToolError(str(e)) from e
    return f"E{row.id}（{row.kind}）→ {row.status}"


# Never callable through qq_api, whatever ops.qq_write_actions says: leaving groups, account, friends, join requests
# (requests go through decide_request, which records the decision), the protocol endpoint itself.
_QQ_NEVER: dict[Protocol, frozenset[str]] = {
    "onebot": frozenset(
        {
            "set_group_leave",
            "delete_friend",
            "set_friend_add_request",
            "set_group_add_request",
            "set_qq_profile",
            "set_qq_avatar",
            "set_self_longnick",
            "set_online_status",
            "set_diy_online_status",
            "set_restart",
            "clean_cache",
            "bot_exit",
        }
    ),
    "milky": frozenset(
        {
            "quit_group",
            "delete_friend",
            "accept_friend_request",
            "reject_friend_request",
            "accept_group_request",
            "reject_group_request",
            "accept_group_invitation",
            "reject_group_invitation",
            "set_avatar",
            "set_nickname",
            "set_bio",
            "get_cookies",
            "get_csrf_token",
        }
    ),
}
# Getters that hand out login secrets (either protocol).
_QQ_SECRET = re.compile(r"cookie|csrf|credential|clientkey|rkey|token|password", re.IGNORECASE)
_MAX_CHARS = 8000  # of one answer of the QQ endpoint or the dashboard's API


def qq_gate(protocol: Protocol, action: str, write_allowed: list[str]) -> bool:
    """Whether ``action`` of ``protocol`` is a write (True) or a read (False); ToolError when it may not be called."""
    if action in _QQ_NEVER[protocol]:
        raise ToolError(f"{action} 不允许通过对话调用")
    bare = action.lstrip("_.")
    if bare.startswith("get_"):
        if _QQ_SECRET.search(bare):
            raise ToolError(f"{action} 会返回登录凭据，不允许调用")
        return False
    if action not in write_allowed:
        raise ToolError(f"{action} 不在允许的写接口里（设置 ops.qq_write_actions）")
    return True


@_op("qq_api")
async def qq_api(ctx: RunContext[Deps], action: str, params: dict[str, Any] | None = None) -> str:
    """直接调用当前连接的 QQ 协议接口（协议、接口名和参数写法见系统提示），例如查群列表、群信息、群成员、消息、
    群历史、精华消息。get_ 开头的只读接口都能调；会改东西的接口只能调设置 ops.qq_write_actions 里列出的
    （默认：撤回、禁言、全员禁言、踢人、改群名片、设/删精华、发群公告、发消息），这类调用会记入审计且不能撤销。"""
    action = action.strip()
    qq = ctx.deps.qq
    write = qq_gate(qq.protocol, action, snapshot().settings(None).ops.qq_write_actions)
    params = params or {}
    if write and _ask_first(ctx):
        return await _hold(ctx, "qq_api", {"action": action, "params": params}, action)
    result = await qq.call(action, params)
    if write:
        async with get_session() as s:
            s.add(ConfigAudit(actor=ctx.deps.actor, entity="qq", entity_id=action, action="call", detail=params))
        ctx.deps.actions.append(f"已调用 {action}")
    return _clip(_json(result))


@_op("ban_user", write=True)
async def ban_user(
    ctx: RunContext[Deps], user_id: int, minutes: int, group_id: int | None = None, reason: str = ""
) -> str:
    """封禁一个人：到期之前他触发 bot（指令、@、回复 bot）都不会被理会，只会被贴一个表情；他的消息照常记录。这是
    bot 自己不理他，和 QQ 群禁言（qq_api）不是一回事。minutes 是从现在起封多少分钟（一小时 60，一天 1440）；group_id
    不填是所有群和私聊，填了只在那个群。同一个人同一范围再封一次会覆盖原来的时间。超级管理员不能被封。"""
    ban = await bans_store.create_ban(
        bans_store.BanIn(user_id=user_id, group_id=group_id, minutes=minutes, reason=reason), ctx.deps.actor
    )
    scope = "所有群和私聊" if ban.group_id is None else f"群 {ban.group_id}"
    return f"已封禁 {user_id}（{scope}），到 {ban.until.astimezone():%m-%d %H:%M} 为止"


@_op("unban_user", write=True)
async def unban_user(ctx: RunContext[Deps], user_id: int, group_id: int | None = None) -> str:
    """解除一个人的封禁。group_id 不填：他的封禁全部解除；填了只解除那个群的。"""
    lifted = [
        ban
        for ban in await bans_store.list_bans()
        if ban.user_id == user_id and (group_id is None or ban.group_id == group_id)
    ]
    if not lifted:
        raise ToolError(f"{user_id} 现在没有被封禁")
    for ban in lifted:
        await bans_store.delete_ban(ban.id, ctx.deps.actor)
    return f"已解除 {user_id} 的封禁（{len(lifted)} 条）"


@_op("api_reference")
async def api_reference(ctx: RunContext[Deps], area: str) -> str:
    """控制台某个功能区有哪些接口：调用写法（call）、参数（params）、请求体的字段（body）；名字带 ? 的可以不填，
    confirm 为 true 的要管理员确认后才执行。功能区的名字见系统提示。"""
    found = panel.reference(area.strip().strip("/"))
    if not found:
        raise ToolError(f"没有 {area} 这个功能区，可选：{'、'.join(panel.areas())}")
    return _json(found)


@_op("api_call")
async def api_call(
    ctx: RunContext[Deps],
    method: str,
    path: str,
    query: dict[str, Any] | None = None,
    body: dict[str, Any] | None = None,
) -> str:
    """调用控制台的一个接口，效果和在控制台上操作一样；修改会记入审计，但不能用 undo_last_change 撤销。method 和
    path 照 api_reference 给的 call 写，路径里的 {参数} 换成值；query 是查询参数，body 是请求体。要确认的接口不会
    马上执行：返回以 [待确认] 开头时，按它说的做。"""
    call = panel.parse(method, path, query, body)
    marked = panel.needs_confirm(call)
    if not _CONFIRMED.get() and (marked or (_ops(ctx.deps).ask_first and call.method != "GET")):
        return await _hold(ctx, "api_call", call.model_dump(exclude_none=True), str(call))
    text = _clip(await panel.send(call, ctx.deps.actor))
    if call.method != "GET":
        ctx.deps.actions.append(f"已调用 {call}")
    return text


@_op("confirm_pending")
async def confirm_pending(ctx: RunContext[Deps]) -> str:
    """执行「待确认的操作」里的全部操作。只在管理员这条消息是在确认它时调用；他说取消、或者在说别的事，就不要调。"""
    held = _ops(ctx.deps).held
    if held is None:
        raise ToolError("没有等待确认的操作")
    await panel.release(ctx.deps.user_id, held)
    done: list[str] = []
    token = _CONFIRMED.set(True)
    try:
        for item in json.loads(held):
            fn = _HOLDABLE[item["tool"]]
            hints = get_type_hints(fn)
            args = {key: TypeAdapter(hints[key]).validate_python(value) for key, value in item["args"].items()}
            done.append(f"{item['tool']}：{await fn(ctx, **args)}")
    finally:
        _CONFIRMED.reset(token)
    return "已确认，执行结果：\n" + "\n".join(done)


_READ: tuple[Callable[..., Awaitable[str]], ...] = (
    status,
    get_settings,
    settings_reference,
    list_groups,
    list_routes,
    list_triggers,
    list_reviews,
    recent_invocations,
    qq_api,
    list_events,
    api_reference,
)
_WRITE: tuple[Callable[..., Awaitable[str]], ...] = (
    update_settings,
    set_group,
    backfill_group,
    decide_review,
    save_trigger,
    delete_trigger,
    set_route,
    undo_last_change,
    decide_request,
    api_call,
    ban_user,
    unban_user,
)
_HOLDABLE: dict[str, Callable[..., Awaitable[str]]] = {fn.__name__: fn for fn in (qq_api, *_WRITE)}


# What reads the rich content of the instruction and the quoted message by its handle, as in a chat run.
_READERS = ["view_image", "expand_forward", "read_file", "read_url"]


def ops_tools(deps: Deps) -> list[Tool[Deps]]:
    state = _ops(deps)
    tools: list[Tool[Deps]] = [Tool(fn, takes_ctx=True) for fn in (*_READ, *_WRITE)]
    tools += tools_for(_READERS)
    if state.quoted is not None and state.quoted.is_self and deps.group_id is not None:
        tools.append(Tool(recall_message, takes_ctx=True))
    if state.held is not None:
        tools.append(Tool(confirm_pending, takes_ctx=True))
    return tools


def chat_tools() -> list[Tool[Deps]]:
    """The tools a superuser's chat run loads (``ops.skill``). It reads attachments and recalls its messages
    with the chat tools; ``confirm_pending`` is always there, and does nothing unless the run began with calls held."""
    return [Tool(fn, takes_ctx=True) for fn in (*_READ, *_WRITE, confirm_pending)]
