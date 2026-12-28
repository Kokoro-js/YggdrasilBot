"""The ops agent: a superuser's natural-language admin instruction, carried out with ops tools.

Composes :class:`RunExecutor` directly (live ``running`` row, recall cancellation, soft :class:`ToolBudget` so hitting
the tool budget degrades into an answer rather than crashing after writes, and partial-action error reporting).
"""

import secrets
from datetime import datetime
from typing import Literal, cast

from pydantic_ai import Agent
from pydantic_ai.usage import UsageLimits

from yggdrasil.agent.budget import ToolBudget
from yggdrasil.agent.context import (
    PRIVATE_BLOCK,
    BuiltContext,
    private_chat,
    quoted_attrs,
    quoted_message,
    trigger_message,
)
from yggdrasil.agent.deps import Deps, Handles, OpsState, QuotedMessage
from yggdrasil.agent.tools.base import ToolFailures
from yggdrasil.core.log import LOGGER
from yggdrasil.delivery.send import send_text
from yggdrasil.execution import recalls
from yggdrasil.execution.runner import RunExecutor, RunPorts, RunSpec
from yggdrasil.ingest.normalize import normalize
from yggdrasil.llm.errors import describe
from yggdrasil.llm.registry import TaskNotConfigured
from yggdrasil.media import inline_images
from yggdrasil.ops import panel
from yggdrasil.ops.tools import ops_tools
from yggdrasil.people import People, resolve
from yggdrasil.prompts import render
from yggdrasil.qq.client import QQ
from yggdrasil.qq.model import Incoming, Message
from yggdrasil.qq.state import identity
from yggdrasil.runtime import snapshot
from yggdrasil.schema import OpsReply
from yggdrasil.settings import InteractionSettings
from yggdrasil.transcript.schema import QQContextDisplay, QQMessage

Outcome = Literal["done", "reply", "failed", "cancelled"]


async def _read(incoming: Incoming, instruction: str, deps: Deps, nonce: str) -> BuiltContext:
    """Read the trigger + quoted message the way a chat request is read, and in a private chat what was said there
    before; populates ``deps.ops.quoted`` and the console's view of the user turn (``deps.notes.context``)."""
    ops = deps.ops
    assert ops is not None
    bot_name = deps.settings.persona.name
    trigger, quoted = trigger_message(incoming, deps.self_id), await quoted_message(incoming, deps.self_id)
    shown = [m for m in (quoted, trigger) if m is not None]
    wanted = [u for m in shown for u in normalize(m.segments).mentions] + ([quoted.user_id] if quoted else [])
    try:
        people = await resolve(
            incoming.group_id,
            wanted,
            bot_name=bot_name,
            self_id=deps.self_id,
            texts=[instruction],
        )
    except Exception:
        LOGGER.exception("name lookup failed")
        people = People(bot_name, self_ids=frozenset({deps.self_id}))
    about = ""
    if quoted is not None:
        about = quoted_attrs(quoted, people)
        text = normalize(quoted.segments, people.mention).text + deps.handles.register(quoted.segments, urls=True)
        ops.quoted = QuotedMessage(quoted.qq_message_id, quoted.is_self, text)
    words = people.mentions(instruction).strip() or normalize(trigger.segments, people.mention).text
    asked = words + deps.handles.register(trigger.segments, urls=True)
    said = await private_chat(incoming, people, deps.settings.context.max_context_chars)
    if deps.notes.full:
        deps.notes.context = _display(incoming, private=bool(said))
    return BuiltContext(
        _prompt(asked, ops.quoted, about, ops.held, nonce, said),
        quoted or trigger,
        trigger,
        deps.handles,
        instruction,
        nonce=nonce,
        focus=list(deps.handles.items),
    )


def _display(incoming: Incoming, *, private: bool) -> QQContextDisplay:
    """The trigger and quoted messages, as the console shows the user turn; ``private``: the prompt has the private
    chat before them."""

    def snapshot_of(m: Message) -> QQMessage:
        return QQMessage(
            qq_message_id=m.message_id,
            user_id=m.sender.user_id,
            sender_name=m.sender.name.strip(),
            sent_at=datetime.fromtimestamp(m.time).astimezone(),
            segments=m.segments,
        )

    quoted = snapshot_of(incoming.reply) if incoming.reply is not None else None
    blocks = [PRIVATE_BLOCK] if private else []
    blocks += ["被引用的消息", "指令"] if quoted else ["指令"]
    return QQContextDisplay(trigger=snapshot_of(incoming), quoted=quoted, blocks=blocks)


def _prompt(
    instruction: str,
    quoted: QuotedMessage | None,
    about: str,
    held: str | None,
    nonce: str,
    said: str,
    *,
    now: str = "",
) -> str:
    def block(tag: str, body: str, attrs: str = "") -> str:
        return f"<{tag}-{nonce}{attrs}>\n{body.replace(nonce, '*' * len(nonce))}\n</{tag}-{nonce}>"

    parts = []
    if said:
        parts.append(block(PRIVATE_BLOCK, said))
    if quoted is not None:
        parts.append(block("被引用的消息", quoted.text, about))
    if held is not None:
        parts.append(block("待确认的操作", held))
    parts.append(block("指令", instruction.strip()))
    current_time = now or datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %A")
    parts.append(f"现在是 {current_time}（北京时间），以这个时间为准。")
    return "\n\n".join(parts)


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
        resolved = ports.model("ops", default_limits=UsageLimits(request_limit=10, tool_calls_limit=12))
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
            ops=OpsState(held=held),
        )

        async def _body() -> str:
            invocation_id = await executor.start_row(instruction)
            deps.invocation_id = str(invocation_id)
            nonce = secrets.token_hex(3)
            # Before building the agent: which tools it gets depends on what was read (``deps.ops.quoted``).
            asked = await _read(incoming, instruction, deps, nonce)
            # M8: soft ToolBudget instead of a hard tool_calls_limit so the model reports what it already did.
            req_limit = resolved.limits.request_limit or 10
            call_limit = resolved.limits.tool_calls_limit or 12
            budget = ToolBudget(requests=req_limit, tool_calls=call_limit)
            agent: Agent[Deps, OpsReply] = Agent(
                resolved.model,
                output_type=OpsReply,
                deps_type=Deps,
                instructions=render(
                    "ops_system",
                    where=f"群「{group.name if group else ''}」（{group_id}）" if group_id is not None else "私聊",
                    in_group=group_id is not None,
                    nonce=nonce,
                    rules=render(
                        "ops_rules",
                        chat=False,
                        in_group=group_id is not None,
                        protocol=qq.protocol,
                        nonce=nonce,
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
                    limits=UsageLimits(
                        request_limit=budget.requests, total_tokens_limit=resolved.limits.total_tokens_limit
                    ),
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
    ident = await identity(qq)
    group_id = incoming.group_id
    await send_text(
        qq,
        group_id=group_id,
        user_id=incoming.user_id,
        reply_to=incoming.message_id if group_id is not None else None,
        text=text.strip()[:1500],
        self_id=ident.self_id,
        nickname=ident.nickname,
    )
