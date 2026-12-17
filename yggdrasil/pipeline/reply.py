"""Shared ``BotReply`` helpers composed by chat/tldr (``pipeline.invoke``) and job reports (``pipeline.report``).

Replaces the old ``ReportInvocator(Invocator)`` inheritance hierarchy with plain functions over :class:`RunExecutor`.
"""

import contextlib
import time
from collections.abc import Awaitable, Callable, Mapping

from opentelemetry import trace
from pydantic_ai import Agent, ModelRetry, PromptedOutput, RunContext, Tool
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage
from pydantic_ai.usage import UsageLimits

from yggdrasil.agent.budget import ToolBudget
from yggdrasil.agent.deps import Deps, Handles
from yggdrasil.agent.repair import ReplyRepair
from yggdrasil.agent.tools.images import check_reply_images, reply_images
from yggdrasil.core.log import LOGGER
from yggdrasil.delivery.forward import send_forward, strip_markdown
from yggdrasil.delivery.send import MessageDropped, send_plain, send_text
from yggdrasil.execution.record import Meta
from yggdrasil.execution.runner import RunExecutor, RunOutcome
from yggdrasil.llm.errors import refusal
from yggdrasil.llm.registry import ResolvedModel
from yggdrasil.moderation.review import create_review
from yggdrasil.pipeline import ack as ack_mod
from yggdrasil.pipeline.prompt import nonce_note
from yggdrasil.qq.client import QQ
from yggdrasil.qq.state import identity, should_quote
from yggdrasil.schema import BotReply, reply_format
from yggdrasil.settings import Settings
from yggdrasil.transcript.capture import TranscriptRecorder


def budget_for(settings: Settings, *, has_sandbox: bool, route_limits: Mapping[str, int] | None = None) -> ToolBudget:
    """Soft tool budget for a reply run; explicit per-route limits override settings defaults (M24)."""
    cfg = settings.tools
    requests = cfg.sandbox_request_limit if has_sandbox else cfg.request_limit
    tool_calls = cfg.sandbox_tool_calls_limit if has_sandbox else cfg.tool_calls_limit
    if route_limits:
        if (r := route_limits.get("request_limit")) is not None:
            requests = r
        if (t := route_limits.get("tool_calls_limit")) is not None:
            tool_calls = t
    return ToolBudget(requests=requests, tool_calls=tool_calls)


def usage_limits_for(budget: ToolBudget, route_limits: Mapping[str, int] | None = None) -> UsageLimits:
    """Hard ``UsageLimits`` matching ``budget`` plus optional per-route ``total_tokens_limit`` (M24)."""
    total = route_limits.get("total_tokens_limit") if route_limits else None
    return UsageLimits(request_limit=budget.requests, total_tokens_limit=total)


def check_plain(record_handler: str, recorder: TranscriptRecorder, ctx: RunContext[Deps], reply: BotReply) -> BotReply:
    """``mode=plain`` is for short chat/followup answers only (not tldr, not a job report). One over its limits goes
    out as a forward instead of back to the model."""
    if reply.mode != "plain":
        return reply
    if record_handler not in ("chat", "followup"):
        raise ModelRetry("这里不能用 mode=plain，用 forward")
    attached = len(ctx.deps.images)
    if not reply.full_text().strip() and not attached and not any(s.images for s in reply.sections):
        raise ModelRetry("mode=plain 要有一句话或一张图；不想回复就用 silent")
    if excess := reply.plain_excess(attached):
        recorder.remarks.append((time.time(), f"mode=plain 的{excess}：改用合并转发发出"))
        return reply.model_copy(update={"mode": "forward"})
    return reply


def build_reply_agent(
    resolved_model: ResolvedModel,
    *,
    handler: str,
    record_handler: str,
    budget: ToolBudget,
    recorder: TranscriptRecorder,
    tools: list[Tool[Deps]],
    capabilities: list[AbstractCapability[Deps]],
    instructions: str,
    nonce: str = "",
) -> Agent[Deps, BotReply]:
    """Build a ``BotReply`` agent with transcript recording, soft tool budget, reply repair, and output validators."""
    # Static rules and group context come first, then reply_format() (static), and the per-request boundary
    # nonce last so cross-request prompt caches hit up to the very end of the system prompt.
    prompted = resolved_model.prompted
    inst_parts = [instructions]
    if prompted:
        inst_parts.append(reply_format())
    if nonce:
        inst_parts.append(nonce_note(nonce))
    agent = Agent(
        resolved_model.model,
        output_type=PromptedOutput(BotReply, template=False) if prompted else BotReply,
        deps_type=Deps,
        instructions=inst_parts if len(inst_parts) > 1 else instructions,
        tools=tools,
        # The recorder sees every call, the budget's skipped ones too; the skipped ones reach no other wrapper.
        capabilities=[recorder, budget, ReplyRepair(), *capabilities],
        name=handler,
        retries=2,
    )

    # Async validators avoid hopping to a worker thread via anyio.to_thread.run_sync (which races with looptime).
    async def _validate_images(ctx: RunContext[Deps], reply: BotReply) -> BotReply:
        return check_reply_images(ctx, reply)

    async def _validate_plain(ctx: RunContext[Deps], reply: BotReply) -> BotReply:
        return check_plain(record_handler, recorder, ctx, reply)

    agent.output_validator(_validate_images)
    agent.output_validator(_validate_plain)
    return agent


async def send_reply_text(
    qq: QQ,
    *,
    group_id: int | None,
    user_id: int,
    trigger_message_id: int,
    settings: Settings,
    text: str,
    allow_quote: bool = True,
) -> None:
    ident = await identity(qq)
    quote = allow_quote and should_quote(group_id, trigger_message_id, settings.interaction.quote_reply)
    await send_text(
        qq,
        group_id=group_id,
        user_id=user_id,
        reply_to=trigger_message_id if quote else None,
        text=text,
        self_id=ident.self_id,
        nickname=ident.nickname,
    )


async def notify_refusal(
    qq: QQ,
    *,
    group_id: int | None,
    user_id: int,
    trigger_message_id: int,
    settings: Settings,
    exc: Exception,
) -> bool:
    """Explain a provider content-filter refusal in chat when configured; returns whether a notice was sent."""
    told = refusal(exc)
    if told is None or not settings.interaction.refusal_notice:
        return False
    text = "模型拒绝了这个请求" + (f"（{told.category}）" if told.category else "")
    if told.explanation:
        text += f"：{told.explanation[:500]}"
    try:
        await send_reply_text(
            qq,
            group_id=group_id,
            user_id=user_id,
            trigger_message_id=trigger_message_id,
            settings=settings,
            text=text,
        )
    except Exception:
        LOGGER.exception("refusal notice failed")
        return False
    return True


async def signal(executor: RunExecutor, emoji: str, words: str) -> None:
    """What came of a run that sends no answer: the reaction ``emoji`` on the request in a group; in a private chat,
    where QQ has no reactions and the run ended in nothing the asker could see, ``words``. Never raises: the outcome
    is recorded either way."""
    if executor.group_id is not None:
        await executor.status_react(emoji)
        return
    try:
        await send_reply_text(
            executor.qq,
            group_id=None,
            user_id=executor.user_id,
            trigger_message_id=executor.trigger_message_id,
            settings=executor.settings,
            text=words[:1500],
        )
    except Exception:
        LOGGER.exception("telling the outcome in the private chat failed")


async def deliver_reply(
    qq: QQ,
    *,
    group_id: int | None,
    user_id: int,
    trigger_message_id: int,
    settings: Settings,
    meta: Meta,
    recorder: TranscriptRecorder,
    deps: Deps | None,
    reply: BotReply,
    mention_user_id: int | None = None,
) -> int | None:
    """Send ``reply`` as plain text/images or a merged forward; returns the sent QQ message id."""
    cfg = settings.interaction
    ident = await identity(qq)
    images = await reply_images(deps, reply) if deps is not None else {}
    named = dict.fromkeys(k.strip() for s in reply.sections for k in s.images)
    if deps is not None and (lost := [k for k in named if k not in images]):
        what = f"回复引用的 {'、'.join(lost)} 没有发出：取不到，或没过图片审核（原因在日志里）"
        recorder.remarks.append((time.time(), what))
    if reply.mode == "plain":
        text = strip_markdown(reply.full_text())
        pictures = [images[k][0] for s in reply.sections for k in s.images if k in images]
        pictures += [p for p, _ in (deps.images if deps is not None else ())]
        if not text and not pictures:
            LOGGER.warning("plain answer has nothing left to send")
            return None
        quote = should_quote(group_id, trigger_message_id, cfg.quote_reply)
        return await send_plain(
            qq,
            group_id=group_id,
            user_id=user_id,
            reply_to=trigger_message_id if quote else None,
            text=text,
            images=pictures,
            self_id=ident.self_id,
            nickname=ident.nickname,
            mention_user_id=mention_user_id,
        )
    meta_text = meta.render(list(cfg.metadata_fields)) if cfg.metadata_node else None
    return await send_forward(
        qq,
        group_id=group_id,
        user_id=user_id,
        reply=reply,
        meta_text=meta_text,
        cfg=cfg,
        self_id=ident.self_id,
        nickname=ident.nickname,
        images=images,
        attached=deps.images if deps is not None else (),
    )


async def conclude_reply(
    executor: RunExecutor,
    *,
    mod_text: str,
    outcome: RunOutcome[BotReply],
    deps: Deps,
    deliver: Callable[[BotReply], Awaitable[None]],
    get_reply_id: Callable[[], int | None],
    keep_session: Callable[[list[ModelMessage], Handles], Awaitable[None]] | None = None,
) -> str:
    """Handle post-agent moderation, silence/done, delivery, review creation, and final row recording."""
    if outcome.kind == "recalled":
        return "cancelled"
    if outcome.kind == "blocked_input":
        return "blocked_input"
    assert outcome.result is not None
    reply = outcome.result.output
    v_in = outcome.input_verdict
    settings = executor.settings

    if reply.mode == "done" and deps.actions:
        await signal(executor, settings.interaction.action_emoji, "；".join(deps.actions))
        await executor.finish("done", None, reply=reply.model_dump())
        return "done"
    if reply.mode not in ("forward", "plain"):
        reason = (reply.silent_reason or "").strip()[:200]
        LOGGER.info("{} stays silent: {}", executor.handler, reason or "(no reason)")
        trace.get_current_span().set_attribute("ygg.silent_reason", reason)
        await signal(executor, settings.interaction.silent_emoji, f"（不回应：{reason or '没有要回的内容'}）")
        await executor.finish("silent", None, reply=reply.model_dump())
        return "silent"

    v_out = await executor.ports.moderate("output", mod_text, reply.full_text(), group_id=executor.group_id)
    await executor.save_verdict(v_out)
    checked = [f"输入 {v_in.verdict}"] if v_in.verdict != "Skipped" else []
    if v_out.verdict != "Skipped":
        checked.append(f"输出 {v_out.verdict}({v_out.score:.2f})")
    executor.meta.moderation = " · ".join(checked)
    verdicts = {"input_verdict": v_in.as_dict(), "output_verdict": v_out.as_dict(), "reply": reply.model_dump()}
    if executor.watch.recalled:
        return await executor.recalled(**verdicts)

    if v_out.action == "pass":
        if keep_session is not None:
            await keep_session(outcome.result.all_messages(), deps.handles)
        try:
            await deliver(reply)
        except MessageDropped:
            await executor.status_react(settings.interaction.review_emoji)
            await executor.finish("dropped", None, **verdicts)
            return "dropped"
        await executor.finish("ok", None, reply_qq_message_id=get_reply_id(), **verdicts)
        return "ok"

    if v_out.action == "review" and executor.group_id is not None:
        await create_review(
            executor.qq,
            invocation_id=executor.invocation_id,
            group_id=executor.group_id,
            user_id=executor.user_id,
            trigger_qq_message_id=executor.trigger_message_id,
            request_text=mod_text,
            reply=reply,
            verdict=v_out,
            expire_minutes=settings.moderation.review_expire_minutes,
        )
        if settings.moderation.notify_group_on_review:
            with contextlib.suppress(Exception):
                notice = await ack_mod.review_notice(mod_text, settings, executor.notes)
                if notice:
                    await send_reply_text(
                        executor.qq,
                        group_id=executor.group_id,
                        user_id=executor.user_id,
                        trigger_message_id=executor.trigger_message_id,
                        settings=settings,
                        text=notice,
                    )
        await executor.status_react(settings.interaction.review_emoji)
        await executor.finish("review", None, **verdicts)
        return "review"

    await signal(executor, settings.interaction.review_emoji, f"回复没有通过输出审核（{v_out.verdict}），没有发出。")
    await executor.finish("rejected", None, **verdicts)
    return "rejected"
