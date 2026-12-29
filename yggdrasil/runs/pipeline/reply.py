"""A run that answers with a ``BotReply`` (chat / tldr in ``pipeline.invoke``, job reports in ``pipeline.report``):
the agent, output moderation, delivery and what is recorded of it."""

import contextlib
import time
from collections.abc import Awaitable, Callable
from functools import partial

from opentelemetry import trace
from pydantic_ai import Agent, ModelRetry, PromptedOutput, RunContext, Tool
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, UserContent

from yggdrasil.core.log import LOGGER
from yggdrasil.core.schema import BotReply, reply_format
from yggdrasil.domain.delivery.forward import send_forward, strip_markdown
from yggdrasil.domain.delivery.send import MessageDropped, send_plain
from yggdrasil.domain.moderation.guard import Verdict
from yggdrasil.domain.moderation.review import create_review
from yggdrasil.llm.errors import refusal
from yggdrasil.llm.registry import ResolvedModel
from yggdrasil.qq.state import should_quote
from yggdrasil.runs.agent import background, bridge
from yggdrasil.runs.agent.budget import ToolBudget, budget_for
from yggdrasil.runs.agent.deps import Deps, Handles
from yggdrasil.runs.agent.repair import ReplyRepair
from yggdrasil.runs.agent.tools.base import ToolFailures
from yggdrasil.runs.agent.tools.images import check_reply_images, reply_images
from yggdrasil.runs.execution.runner import RunExecutor, RunSpec
from yggdrasil.runs.pipeline import ack as ack_mod
from yggdrasil.runs.pipeline.prompt import nonce_note


async def check_plain(executor: RunExecutor, ctx: RunContext[Deps], reply: BotReply) -> BotReply:
    """``mode=plain`` is for short chat/followup answers only (not tldr, not a job report). One over its limits goes
    out as a forward instead of back to the model."""
    if reply.mode != "plain":
        return reply
    if executor.record_handler not in ("chat", "followup"):
        raise ModelRetry("这里不能用 mode=plain，用 forward")
    if not reply.full_text().strip() and not any(s.images for s in reply.sections):
        raise ModelRetry("mode=plain 要有一句话或一张图；不想回复就用 silent")
    if excess := reply.plain_excess():
        executor.recorder.remarks.append((time.time(), f"mode=plain 的{excess}：改用合并转发发出"))
        return reply.model_copy(update={"mode": "forward"})
    return reply


def build_reply_agent(
    executor: RunExecutor,
    model: ResolvedModel,
    *,
    budget: ToolBudget,
    tools: list[Tool[Deps]],
    capabilities: list[AbstractCapability[Deps]],
    instructions: str,
    nonce: str = "",
) -> Agent[Deps, BotReply]:
    """Build a ``BotReply`` agent with transcript recording, soft tool budget, reply repair, and output validators."""
    # Static rules and group context come first, then reply_format() (static), and the per-request boundary
    # nonce last so cross-request prompt caches hit up to the very end of the system prompt.
    prompted = model.prompted
    inst_parts = [instructions]
    if prompted:
        inst_parts.append(reply_format())
    if nonce:
        inst_parts.append(nonce_note(nonce))
    agent = Agent(
        model.model,
        output_type=PromptedOutput(BotReply, template=False) if prompted else BotReply,
        deps_type=Deps,
        instructions=inst_parts if len(inst_parts) > 1 else instructions,
        tools=tools,
        # The recorder sees every call, the budget's skipped ones too; the skipped ones reach no other wrapper.
        capabilities=[executor.recorder, budget, ToolFailures(), ReplyRepair(), *capabilities],
        name=executor.handler,
        retries=2,
    )

    # Both are async although they await nothing: pydantic-ai runs a sync one in a worker thread, which races with
    # looptime.
    agent.output_validator(check_reply_images)
    agent.output_validator(partial(check_plain, executor))
    return agent


async def run_reply(
    executor: RunExecutor,
    *,
    model: ResolvedModel,
    tools: list[Tool[Deps]],
    capabilities: list[AbstractCapability[Deps]],
    instructions: str,
    prompt: str | list[UserContent],
    deps: Deps,
    mod_text: str,
    filter_text: str = "",
    history: list[ModelMessage] | None = None,
    nonce: str = "",
    announce: Callable[[], Awaitable[None]] | None = None,
    announce_forward_only: bool = False,
    mention_user_id: int | None = None,
    keep_session: Callable[[list[ModelMessage], Handles], Awaitable[None]] | None = None,
) -> str:
    """Ask ``model`` and see its answer through: moderated, delivered (or not), recorded. Returns the run's status.

    ``mod_text`` is the request as moderation reads it, ``filter_text`` as the input filter does (empty: not
    filtered). An answer that goes out is first kept with ``keep_session``, then preceded by what ``announce`` sends."""
    cfg, sandboxed = executor.settings.tools, deps.sandbox is not None
    budget = budget_for(
        model,
        requests=cfg.sandbox_request_limit if sandboxed else cfg.request_limit,
        tool_calls=cfg.sandbox_tool_calls_limit if sandboxed else cfg.tool_calls_limit,
    )
    spec = RunSpec(
        agent=build_reply_agent(
            executor,
            model,
            budget=budget,
            tools=tools,
            capabilities=capabilities,
            instructions=instructions,
            nonce=nonce,
        ),
        prompt=prompt,
        deps=deps,
        model=model,
        limits=model.usage_limits(budget.requests),
        mod_text=mod_text,
        filter_text=filter_text,
        history=history,
        workspace=deps.sandbox.backend if deps.sandbox is not None else None,
        on_end=partial(bridge.close_run, deps),  # the code of its workspace calls no more tools
    )
    outcome = await executor.execute(spec)
    if outcome.result is None:
        return outcome.status
    reply = outcome.result.output
    if reply.mode not in ("forward", "plain"):
        return await _say_nothing(executor, deps, reply)

    v_out = await _check_output(executor, mod_text, reply, outcome.input_verdict)
    verdicts = {
        "input_verdict": outcome.input_verdict.as_dict(),
        "output_verdict": v_out.as_dict(),
        "reply": reply.model_dump(),
    }
    if executor.watch.stopped:
        return await executor.stopped(**verdicts)
    if v_out.action == "pass":
        if keep_session is not None:
            await keep_session(outcome.result.all_messages(), deps.handles)
        try:
            if announce is not None and (not announce_forward_only or reply.mode == "forward"):
                await announce()
            sent = await deliver_reply(executor, deps, reply, mention_user_id=mention_user_id)
        except MessageDropped:
            await executor.status_react(executor.settings.interaction.review_emoji)
            return await executor.finish("dropped", None, **verdicts)
        return await executor.finish("ok", None, reply_qq_message_id=sent, **verdicts)
    if v_out.action == "review" and executor.group_id is not None:
        await _hold_for_review(executor, executor.group_id, mod_text, reply, v_out)
        return await executor.finish("review", None, **verdicts)
    await executor.signal(
        executor.settings.interaction.review_emoji, f"回复没有通过输出审核（{v_out.verdict}），没有发出。"
    )
    return await executor.finish("rejected", None, **verdicts)


async def notify_refusal(executor: RunExecutor, exc: Exception) -> bool:
    """Explain a provider content-filter refusal in chat when configured; returns whether a notice was sent. A reply
    to the request or the notice is then answered without the group's chat (``agent.background``)."""
    told = refusal(exc)
    if told is None:
        return False
    notice: int | None = None
    if executor.settings.interaction.refusal_notice:
        text = "模型拒绝了这个请求" + (f"（{told.category}）" if told.category else "")
        if told.explanation:
            text += f"：{told.explanation[:500]}"
        try:
            notice = await executor.say(text)
        except Exception:
            LOGGER.exception("refusal notice failed")
    if executor.group_id is not None:
        await background.refused(executor.group_id, executor.trigger_message_id, notice)
    return notice is not None


async def _say_nothing(executor: RunExecutor, deps: Deps, reply: BotReply) -> str:
    """The model did what was asked (``done``) or chose not to answer: a reaction, no message."""
    cfg = executor.settings.interaction
    if reply.mode == "done" and deps.actions:
        await executor.signal(cfg.action_emoji, "；".join(deps.actions))
        return await executor.finish("done", None, reply=reply.model_dump())
    reason = (reply.silent_reason or "").strip()[:200]
    LOGGER.info("{} stays silent: {}", executor.handler, reason or "(no reason)")
    trace.get_current_span().set_attribute("ygg.silent_reason", reason)
    await executor.signal(cfg.silent_emoji, f"（不回应：{reason or '没有要回的内容'}）")
    return await executor.finish("silent", None, reply=reply.model_dump())


async def _check_output(executor: RunExecutor, mod_text: str, reply: BotReply, v_in: Verdict) -> Verdict:
    """Output moderation; the answer's metadata names both verdicts."""
    policy = executor.settings.moderation
    v_out = await executor.ports.moderate("output", mod_text, reply.full_text(), policy=policy)
    await executor.save_verdict(v_out)
    checked = [f"输入 {v_in.verdict}"] if v_in.verdict != "Skipped" else []
    if v_out.verdict != "Skipped":
        checked.append(f"输出 {v_out.verdict}({v_out.score:.2f})")
    executor.meta.moderation = " · ".join(checked)
    return v_out


async def _hold_for_review(
    executor: RunExecutor, group_id: int, mod_text: str, reply: BotReply, verdict: Verdict
) -> None:
    cfg = executor.settings
    await create_review(
        executor.qq,
        invocation_id=executor.invocation_id,
        group_id=group_id,
        user_id=executor.user_id,
        trigger_qq_message_id=executor.trigger_message_id,
        request_text=mod_text,
        reply=reply,
        verdict=verdict,
        expire_minutes=cfg.moderation.review_expire_minutes,
    )
    if cfg.moderation.notify_group_on_review:
        with contextlib.suppress(Exception):
            if notice := await ack_mod.review_notice(mod_text, cfg, executor.notes):
                await executor.say(notice)
    await executor.status_react(cfg.interaction.review_emoji)


async def deliver_reply(
    executor: RunExecutor, deps: Deps, reply: BotReply, *, mention_user_id: int | None = None
) -> int | None:
    """Send ``reply`` as plain text/images or a merged forward; returns the sent QQ message id."""
    cfg = executor.settings.interaction
    qq, group_id, user_id = executor.qq, executor.group_id, executor.user_id
    executor.meta.total_s = executor.elapsed()
    images = await reply_images(deps, reply)
    named = dict.fromkeys(k.strip() for s in reply.sections for k in s.images)
    if lost := [k for k in named if k not in images]:
        what = f"回复引用的 {'、'.join(lost)} 没有发出：取不到，或没过图片审核（原因在日志里）"
        executor.recorder.remarks.append((time.time(), what))
    if reply.mode == "plain":
        text = strip_markdown(reply.full_text())
        pictures = [images[k][0] for s in reply.sections for k in s.images if k in images]
        if not text and not pictures:
            LOGGER.warning("plain answer has nothing left to send")
            return None
        quote = should_quote(group_id, executor.trigger_message_id, cfg.quote_reply)
        return await send_plain(
            qq,
            group_id=group_id,
            user_id=user_id,
            reply_to=executor.trigger_message_id if quote else None,
            text=text,
            images=pictures,
            mention_user_id=mention_user_id,
        )
    return await send_forward(
        qq,
        group_id=group_id,
        user_id=user_id,
        reply=reply,
        meta_text=executor.meta.render(list(cfg.metadata_fields)) if cfg.metadata_node else None,
        cfg=cfg,
        images=images,
    )
