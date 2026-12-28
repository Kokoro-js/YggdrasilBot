"""What every agent tool module shares: the ``chat_tool`` decorator (failures are returned as text so the model
can adapt) and the per-call ``accounting`` behind it, ref resolution, the vision sub-agent and name lookup."""

import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import wraps
from typing import Any

from pydantic_ai import Agent, RunContext, ToolReturn
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.capabilities.abstract import ValidatedToolArgs
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.tools import ToolDefinition

from yggdrasil.agent.deps import Deps, Handle
from yggdrasil.core.log import LOGGER
from yggdrasil.core.metrics import TOOL_CALLS, TOOL_DURATION
from yggdrasil.ingest.normalize import normalize
from yggdrasil.llm.registry import TaskNotConfigured, chat_model
from yggdrasil.llm.streaming import drain_events
from yggdrasil.media import ModelImage
from yggdrasil.people import People, resolve
from yggdrasil.prompts import render
from yggdrasil.sandbox.errors import SandboxError
from yggdrasil.tools.errors import ToolError
from yggdrasil.transcript.capture import TranscriptRecorder

type ToolResult = str | ToolReturn


@asynccontextmanager
async def accounting(deps: Deps, name: str) -> AsyncIterator[None]:
    """One call of tool ``name``: its count, its wall time and the tool metrics. The call failed when the body
    raises; the exception goes on, for the caller to turn into text or not."""
    deps.tool_counts[name] += 1
    started = time.perf_counter()
    outcome = "ok"
    try:
        yield
    except Exception:
        outcome = "error"
        raise
    finally:
        elapsed = time.perf_counter() - started
        deps.tool_seconds[name] += elapsed
        TOOL_CALLS.add(1, {"tool": name, "outcome": outcome})
        TOOL_DURATION.record(elapsed, {"tool": name})


def _failure(deps: Deps, call_id: str | None, name: str, error: Exception) -> str:
    """What the model reads in place of the result of a call of tool ``name`` that raised. The call is marked failed
    in the record, and the run goes on."""
    deps.notes.failed(call_id)
    if isinstance(error, ToolError | SandboxError):  # written for the model
        return f"[工具错误] {error}"
    if isinstance(error, TaskNotConfigured):
        return f"[工具不可用] {error}"
    LOGGER.opt(exception=error).warning("tool {} failed", name)
    return f"[工具错误] {type(error).__name__}: {str(error)[:200]}"


def chat_tool[**P](name: str) -> Callable[[Callable[P, Awaitable[ToolResult]]], Callable[P, Awaitable[ToolResult]]]:
    def deco(fn: Callable[P, Awaitable[ToolResult]]) -> Callable[P, Awaitable[ToolResult]]:
        @wraps(fn)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> ToolResult:
            ctx = args[0]
            assert isinstance(ctx, RunContext)
            try:
                async with accounting(ctx.deps, name):
                    return await fn(*args, **kwargs)
            except Exception as e:
                return _failure(ctx.deps, ctx.tool_call_id, name, e)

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


_KIND_LABELS = {"image": "图片", "file": "文件", "forward": "合并转发", "card": "卡片", "url": "链接"}
_MESSAGE_REF = re.compile(r"#(\d+)(?:/(\d+))?")


async def resolve_ref(ctx: RunContext[Deps], ref: str, *kinds: str) -> Handle:
    """What a tool argument points at: a handle (img#1, fwd#2, ...), or ``#<message id>[/<k>]`` from this group's
    chat history, meaning the k-th attachment of the wanted kinds in that message (registered as a handle).

    Every tool that takes rich content resolves it here, so one ref form works everywhere.
    """
    from yggdrasil.memory.search import message_segments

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
    if ctx.deps.group_id is None:
        raise ToolError("私聊里没有群聊记录，只能用句柄")
    msg_id, k = int(m.group(1)), int(m.group(2) or 1)
    segments = (await message_segments(ctx.deps.group_id, [msg_id])).get(msg_id)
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
    recorder = TranscriptRecorder()
    ctx.deps.notes.sub(ctx.tool_call_id, "vision", recorder)
    agent = Agent(resolved.model, instructions=render("vision_system"), name="vision", capabilities=[recorder])
    content: list[Any] = [question or "描述这张图片，并完整转写其中的文字。"]
    for img in images:
        content += [img.note, img.content] if img.note else [img.content]
    result = await agent.run(content, model_settings=resolved.settings, event_stream_handler=drain_events)
    usage = result.usage
    ctx.deps.vision_tokens.append((resolved.label, usage.input_tokens or 0, usage.output_tokens or 0))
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
