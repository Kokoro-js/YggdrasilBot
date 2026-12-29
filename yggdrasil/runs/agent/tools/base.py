"""What every agent tool module shares: the ``chat_tool`` decorator (failures are returned as text so the model
can adapt) with the per-call ``accounting`` and the ``error_text`` behind it, what a tool needs of its run (the group,
the workspace), ref resolution, the vision sub-agent and name lookup."""

import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import wraps
from typing import Any

from pydantic_ai import RunContext, ToolReturn
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.capabilities.abstract import ValidatedToolArgs
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.workspaces import WorkspaceError

from yggdrasil.core.audit import DomainError
from yggdrasil.core.errors import ToolError
from yggdrasil.core.log import LOGGER
from yggdrasil.core.metrics import TOOL_CALLS, TOOL_DURATION
from yggdrasil.core.prompts import render
from yggdrasil.domain.chat.history import message_segments
from yggdrasil.domain.chat.people import People, resolve
from yggdrasil.domain.media import ModelImage
from yggdrasil.domain.transcript.side import side_call
from yggdrasil.llm.registry import TaskNotConfigured, chat_model
from yggdrasil.qq.model import QQError
from yggdrasil.qq.normalize import normalize
from yggdrasil.runs.agent.deps import Deps, Handle
from yggdrasil.sandbox import SandboxError, Session

type ToolResult = str | ToolReturn


@asynccontextmanager
async def accounting(deps: Deps, name: str, metric: str | None = None) -> AsyncIterator[None]:
    """One call of tool ``name``: its count, its wall time and the tool metrics (as ``metric``, by default the name).
    The call failed when the body raises; the exception goes on, for the caller to turn into text or not."""
    deps.spend.calls[name] += 1
    started = time.perf_counter()
    outcome = "ok"
    try:
        yield
    except Exception:
        outcome = "error"
        raise
    finally:
        elapsed = time.perf_counter() - started
        deps.spend.seconds[name] += elapsed
        TOOL_CALLS.add(1, {"tool": metric or name, "outcome": outcome})
        TOOL_DURATION.record(elapsed, {"tool": metric or name})


def error_text(error: Exception, tool: str) -> str:
    """What the model reads about ``error``, raised in ``tool``. One that no tool is known to raise is logged."""
    if isinstance(error, ToolError | SandboxError | DomainError | TaskNotConfigured):  # says what to tell
        return str(error)
    if isinstance(error, WorkspaceError):
        return f"工作区出错：{error}"
    if isinstance(error, QQError):
        return f"QQ：{str(error)[:300]}"
    LOGGER.opt(exception=error).warning("tool {} failed", tool)
    return f"{type(error).__name__}: {str(error)[:300]}"


def _failure(deps: Deps, call_id: str | None, name: str, error: Exception, prefix: str | None = None) -> str:
    """What the model reads in place of the result of a call of tool ``name`` that raised. The call is marked failed
    in the record, and the run goes on."""
    deps.notes.failed(call_id)
    if prefix is None:
        prefix = "[工具不可用]" if isinstance(error, TaskNotConfigured) else "[工具错误]"
    return f"{prefix} {error_text(error, name)}"


def chat_tool[**P, R: ToolResult](
    name: str, *, metric: str | None = None, prefix: str | None = None
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Awaitable[R | str]]]:
    """``metric``: the tool's name in the metrics when it is not ``name``; ``prefix``: what a failure starts with,
    when the model was told of another one."""

    def deco(fn: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R | str]]:
        @wraps(fn)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R | str:
            ctx = args[0]
            assert isinstance(ctx, RunContext)
            try:
                async with accounting(ctx.deps, name, metric):
                    return await fn(*args, **kwargs)
            except Exception as e:
                return _failure(ctx.deps, ctx.tool_call_id, name, e, prefix)

        return wrapper

    return deco


@dataclass
class ToolFailures(AbstractCapability[Deps]):
    """No tool call that raises ends the run: the model reads the failure and goes on, as ``chat_tool`` has it for
    the bot's own tools. This covers the rest: tools not written with ``chat_tool``, and the harness file tools,
    which report a workspace error themselves only once the working directory is known (prod, 2026-12-22:
    ``ws_read_file`` before ``open_workspace`` ended the run with the very message that told the model what to do).

    pydantic-ai keeps its own signals (``ModelRetry``, ``ToolFailed``, deferred calls) away from this hook. A call
    recovered here has left the tool's wrappers as a success: the harness tools' metrics count it as ``ok``."""

    async def on_tool_execute_error(
        self,
        ctx: RunContext[Deps],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        error: Exception,
    ) -> Any:
        return _failure(ctx.deps, call.tool_call_id, call.tool_name, error)


def group_of(ctx: RunContext[Deps], refusal: str = "只能在群聊里用") -> int:
    """The group the run is in; in a private chat the call fails with ``refusal``."""
    if ctx.deps.group_id is None:
        raise ToolError(refusal)
    return ctx.deps.group_id


def session_of(ctx: RunContext[Deps], refusal: str = "这次没有可用的工作区") -> Session:
    """The run's workspace session; without one the call fails with ``refusal``."""
    if ctx.deps.sandbox is None:
        raise ToolError(refusal)
    return ctx.deps.sandbox


_KIND_LABELS = {"image": "图片", "file": "文件", "forward": "合并转发", "card": "卡片", "url": "链接"}
_MESSAGE_REF = re.compile(r"#(\d+)(?:/(\d+))?")


async def resolve_ref(ctx: RunContext[Deps], ref: str, *kinds: str) -> Handle:
    """What a tool argument points at: a handle (img#1, fwd#2, ...), or ``#<message id>[/<k>]`` from this group's
    chat history, meaning the k-th attachment of the wanted kinds in that message (registered as a handle).

    Every tool that takes rich content resolves it here, so one ref form works everywhere.
    """
    ref = ref.strip()
    wanted = "或".join(_KIND_LABELS[k] for k in kinds)
    if (h := ctx.deps.handles.get(ref)) is not None:
        if h.kind not in kinds:
            raise ToolError(f"{ref} 是{_KIND_LABELS.get(h.kind, h.kind)}，不是{wanted}")
        return h
    m = _MESSAGE_REF.fullmatch(ref)
    if m is None:
        known = ", ".join(k for k, v in ctx.deps.handles.items.items() if v.kind in kinds) or "无"
        raise ToolError(
            f"找不到 {ref}。这次能用的{wanted}句柄：{known}；聊天记录里的内容用消息编号 #N（第 k 个用 #N/k）"
        )
    group_id = group_of(ctx, "私聊里没有群聊记录，只能用句柄")
    msg_id, k = int(m.group(1)), int(m.group(2) or 1)
    segments = (await message_segments(group_id, [msg_id])).get(msg_id)
    if segments is None:
        raise ToolError(f"本群聊天记录里没有消息 #{msg_id}（或者已撤回）")
    norm = normalize(segments)
    found = [(a.kind, a.data) for a in norm.attachments if a.kind in kinds]
    if "url" in kinds:
        found += [("url", {"url": url}) for url in norm.urls]
    if not found:
        raise ToolError(f"消息 #{msg_id} 里没有{wanted}")
    if not 1 <= k <= len(found):
        raise ToolError(f"消息 #{msg_id} 里只有 {len(found)} 个{wanted}")
    kind, data = found[k - 1]
    key = ctx.deps.handles.add(kind, data)
    assert key is not None  # every kind in _KIND_LABELS has a handle prefix
    return ctx.deps.handles.items[key]


async def vision(ctx: RunContext[Deps], images: list[ModelImage], question: str) -> str:
    """What the vision route says about ``images``, for a tool whose own model cannot see them. The call is part of
    the run's record, on the tool call that made it."""
    resolved = chat_model("vision")
    content: list[Any] = [question or "描述这张图片，并完整转写其中的文字。"]
    for img in images:
        content += [img.note, img.content] if img.note else [img.content]
    result = await side_call(
        resolved, "vision", content, ctx.deps.notes, ctx.tool_call_id, instructions=render("vision_system")
    )
    ctx.deps.spend.models.append((resolved.label, result.usage.input_tokens, result.usage.output_tokens))
    return result.output


async def people_for(ctx: RunContext[Deps], user_ids: Iterable[int] = (), texts: Iterable[str] = ()) -> People:
    """One batched name lookup for everything a tool result shows (``名字(QQ)``, the bot as ``名字(你)``)."""
    return await resolve(
        ctx.deps.group_id,
        user_ids,
        bot_name=ctx.deps.settings.persona.name,
        self_id=ctx.deps.self_id or None,
        texts=texts,
    )
