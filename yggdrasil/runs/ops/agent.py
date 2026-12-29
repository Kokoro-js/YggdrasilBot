"""The ops agent: a superuser's natural-language admin instruction, carried out with ops tools.

Composes :class:`RunExecutor` directly (live ``running`` row, recall cancellation, soft :class:`ToolBudget` so hitting
the tool budget degrades into an answer rather than crashing after writes, and partial-action error reporting).
"""

from typing import Literal, cast

from pydantic_ai import Agent

from yggdrasil.core.log import LOGGER
from yggdrasil.core.prompts import render
from yggdrasil.core.runtime import snapshot
from yggdrasil.core.schema import OpsReply
from yggdrasil.core.settings import InteractionSettings
from yggdrasil.domain.delivery.send import send_text
from yggdrasil.domain.transcript.schema import QQContextDisplay
from yggdrasil.llm.errors import describe
from yggdrasil.llm.registry import TaskNotConfigured
from yggdrasil.qq.client import QQ
from yggdrasil.qq.model import Incoming
from yggdrasil.qq.normalize import normalize
from yggdrasil.qq.state import identity
from yggdrasil.runs.agent.budget import budget_for
from yggdrasil.runs.agent.context import (
    HELD_BLOCK,
    PRIVATE_BLOCK,
    Blocks,
    BuiltContext,
    inline_images,
    people_of,
    private_chat,
    quoted_attrs,
    quoted_message,
    trigger_message,
)
from yggdrasil.runs.agent.deps import Deps, Handles, OpsState, QuotedMessage
from yggdrasil.runs.agent.tools.base import ToolFailures
from yggdrasil.runs.execution import recalls
from yggdrasil.runs.execution.runner import RunExecutor, RunPorts, RunSpec
from yggdrasil.runs.ops import panel
from yggdrasil.runs.ops.tools import ops_tools

Outcome = Literal["done", "reply", "failed", "cancelled"]


async def _read(incoming: Incoming, instruction: str, deps: Deps) -> BuiltContext:
    """Read the trigger + quoted message the way a chat request is read, and in a private chat what was said there
    before; populates ``deps.ops.quoted`` and the console's view of the user turn (``deps.notes.context``)."""
    ops = deps.ops
    assert ops is not None
    trigger, quoted = trigger_message(incoming, deps.self_id), await quoted_message(incoming, deps.self_id)
    shown = [m for m in (quoted, trigger) if m is not None]
    people = await people_of(
        incoming.group_id,
        [u for m in shown for u in normalize(m.segments).mentions] + ([quoted.user_id] if quoted else []),
        bot_name=deps.settings.persona.name,
        self_id=deps.self_id,
        texts=[instruction],
    )
    blocks = Blocks()
    if said := await private_chat(incoming, people, deps.settings.context.max_context_chars):
        blocks.add(PRIVATE_BLOCK, said)
    if quoted is not None:
        text = normalize(quoted.segments, people.mention).text + deps.handles.register(quoted.segments, urls=True)
        ops.quoted = QuotedMessage(quoted.qq_message_id, quoted.is_self, text)
        blocks.add("被引用的消息", text, quoted_attrs(quoted, people))
    if ops.held is not None:
        blocks.add(HELD_BLOCK, ops.held)
    words = people.mentions(instruction).strip() or normalize(trigger.segments, people.mention).text
    blocks.add("指令", (words + deps.handles.register(trigger.segments, urls=True)).strip())
    if deps.notes.full:
        deps.notes.context = QQContextDisplay(
            quoted=quoted.snapshot() if quoted is not None else None, trigger=trigger.snapshot(), blocks=blocks.tags
        )
    return BuiltContext(
        "\n\n".join(blocks.parts),
        quoted or trigger,
        trigger,
        deps.handles,
        instruction,
        nonce=blocks.nonce,
        focus=list(deps.handles.items),
    )


async def run_ops(
    qq: QQ,
    incoming: Incoming,
    instruction: str,
    *,
    ports: RunPorts | None = None,
) -> Outcome:
    """Carry out one superuser instruction; anyone else is ignored."""
    snap = snapshot()
    group_id = incoming.group_id
    if incoming.user_id not in snap.superusers:
        return "failed"
    settings = snap.settings(group_id)
    ports = ports or RunPorts()
    try:
        resolved = ports.model("ops")
    except TaskNotConfigured:
        await _send(qq, incoming, "ops 任务还没有配置模型，先在控制台的模型路由里配置。")
        return "failed"

    ident = await identity(qq)
    held = await panel.held(incoming.user_id) if "确认" in instruction else None
    group = snap.groups.get(group_id) if group_id is not None else None

    with recalls.watch(group_id, incoming.message_id) as watch:
        executor = RunExecutor(
            qq,
            "ops",
            settings,
            group_id,
            user_id=incoming.user_id,
            trigger_message_id=incoming.message_id,
            watch=watch,
            ports=ports,
            billed=False,
        )
        executor.notes.bot = (ident.self_id, settings.persona.name)
        deps = Deps(
            qq,
            group_id,
            incoming.user_id,
            settings,
            Handles(),
            "ops",
            self_id=ident.self_id,
            trigger_message_id=incoming.message_id,
            request_text=instruction,
            notes=executor.notes,
            spend=executor.spend,
            ops=OpsState(held=held),
        )

        async def _body() -> str:
            invocation_id = await executor.start_row(instruction)
            deps.invocation_id = str(invocation_id)
            # Before building the agent: which tools it gets depends on what was read (``deps.ops.quoted``).
            asked = await _read(incoming, instruction, deps)
            budget = budget_for(resolved, requests=10, tool_calls=12)
            agent: Agent[Deps, OpsReply] = Agent(
                resolved.model,
                output_type=OpsReply,
                deps_type=Deps,
                instructions=render(
                    "ops_system",
                    where=f"群「{group.name if group else ''}」（{group_id}）" if group_id is not None else "私聊",
                    in_group=group_id is not None,
                    nonce=asked.nonce,
                    rules=render(
                        "ops_rules",
                        chat=False,
                        in_group=group_id is not None,
                        protocol=qq.protocol,
                        nonce=asked.nonce,
                        api_areas=panel.areas(),
                    ),
                ),
                tools=ops_tools(deps),
                name="ops",
                capabilities=[executor.recorder, budget, ToolFailures()],
                retries=2,
            )
            prompt = await inline_images(
                asked, qq, group_id, incoming.user_id, "ops", settings.context.inline_images, deps.notes
            )
            outcome = await executor.execute(
                RunSpec(
                    agent=agent,
                    prompt=prompt,
                    deps=deps,
                    model=resolved,
                    limits=resolved.usage_limits(budget.requests),
                    mod_text=None,
                )
            )
            if outcome.result is None:
                return outcome.status
            reply = outcome.result.output
            result_status = await _deliver(executor, incoming, reply, deps, settings.interaction)
            return await executor.finish(result_status, None, reply=reply.model_dump())

        async def _on_error(exc: Exception) -> None:
            error = describe(exc)[:300]
            # M8: if writes already succeeded before the failure, tell the superuser explicitly.
            done = "；".join(deps.actions)
            if done:
                LOGGER.warning("ops run failed after partial actions: {}", done)
            if group_id is not None:
                await executor.status_react(settings.interaction.failure_emoji)
                if done:
                    await _send(qq, incoming, f"出错了（已完成：{done}）：{error}")
            else:
                suffix = f"\n已完成：{done}" if done else ""
                await _send(qq, incoming, f"出错了：{error}{suffix}")

        status = await executor.run(_body, on_error=_on_error, slow_timer=False)
        return cast(Outcome, status)


async def _deliver(
    executor: RunExecutor, incoming: Incoming, reply: OpsReply, deps: Deps, cfg: InteractionSettings
) -> Literal["done", "reply"]:
    in_group = incoming.group_id is not None
    text = (reply.text or "").strip()
    if not in_group and not text:
        # No reactions in private chats: say what was done instead.
        text = "；".join(deps.actions) if deps.actions else "没有需要做的操作。"
    if text and (reply.mode == "reply" or not in_group):
        await _send(executor.qq, incoming, text)
        return "reply"
    # done (or an empty reply): the reaction is the whole answer
    await executor.status_react(cfg.action_emoji if deps.actions else cfg.silent_emoji)
    return "done"


async def _send(qq: QQ, incoming: Incoming, text: str) -> None:
    group_id = incoming.group_id
    await send_text(
        qq,
        group_id=group_id,
        user_id=incoming.user_id,
        reply_to=incoming.message_id if group_id is not None else None,
        text=text.strip()[:1500],
    )
