"""Synthetic chat invocation for due ``mode="followup"`` scheduled tasks.

Mirrors ``yggdrasil.pipeline.report``: composes :class:`RunExecutor` and :mod:`yggdrasil.pipeline.reply`,
runs with read-only tools (no ``schedule``, ``ops``, ``sandbox``, or ``action_tools``), and delivers
either ``mode=plain`` (with group ``@mention``) or ``mode=forward`` (with a short ``@mention`` lead-in).
"""

import secrets
from uuid import UUID

from pydantic_ai import Agent, Tool
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, UserContent

from yggdrasil.agent.deps import Deps, Handles
from yggdrasil.agent.skills import draw
from yggdrasil.agent.tools import tool_names, tools_for
from yggdrasil.core.log import LOGGER
from yggdrasil.execution.record import Meta
from yggdrasil.execution.runner import RunExecutor, RunPorts, RunSpec
from yggdrasil.llm.registry import ResolvedModel, TaskNotConfigured, chat_model
from yggdrasil.people import member_label
from yggdrasil.pipeline import invoke, ratelimit
from yggdrasil.pipeline import reply as reply_flow
from yggdrasil.pipeline.prompt import instructions, now_text
from yggdrasil.qq.client import QQ
from yggdrasil.qq.state import identity
from yggdrasil.runtime import snapshot
from yggdrasil.schedule import store
from yggdrasil.schedule.runner import poke, send_task_text, should_quote_trigger
from yggdrasil.schedule.store import TaskRecord, format_bj
from yggdrasil.schema import BotReply
from yggdrasil.settings import Settings
from yggdrasil.transcript.capture import TranscriptRecorder
from yggdrasil.transcript.notes import TraceNotes

# Group-only tools excluded when a followup runs in a superuser's private chat (group_id is None).
_GROUP_ONLY_TOOLS = frozenset(
    {"search_history", "get_messages_around", "recent_chat", "lookup_glossary", "get_profile"}
)


async def run_followup(qq: QQ, task: TaskRecord, *, ports: RunPorts | None = None) -> str:
    """Execute a due ``mode="followup"`` scheduled task and update its status in Postgres."""
    snap = snapshot()
    settings = snap.settings(task.group_id)
    is_super = task.user_id in snap.superusers
    if (
        task.group_id is not None
        and not is_super
        and await ratelimit.tokens_exhausted(task.group_id, settings.ratelimit)
    ):
        notice = f"定时跟进「{task.title}」（{task.label}）已到时间，但本群今日用量已达上限，暂不自动查询。"
        try:
            await send_task_text(qq, task=task, text=notice, mention=True)
        except Exception as exc:
            LOGGER.warning("scheduled followup {} budget notice failed: {}", task.label, exc)
        await store.finish_task(task.id, status="done", error="本群今日 token 用量已达上限")
        return "done"

    async with ratelimit.slot(task.group_id, task.user_id, settings.ratelimit) as granted:
        if not granted:
            status = await store.defer_task(
                task.id, fire_at=task.fire_at, attempts=task.attempts, burn_attempt=False, reason="请求队列繁忙"
            )
            poke()
            return status
        inv = FollowupInvocator(qq, task, settings, ports=ports)
        outcome = await inv.run()
        inv_id = inv.invocation_id
        if outcome in ("ok", "done", "silent", "review", "rejected", "blocked_input"):
            await store.finish_task(task.id, status="done", fired_invocation_id=inv_id)
            return "done"
        if outcome == "dropped":
            await store.finish_task(task.id, status="failed", fired_invocation_id=inv_id, error="消息被 QQ 拦截")
            return "failed"
        status = await store.defer_task(
            task.id,
            fire_at=task.fire_at,
            attempts=task.attempts,
            burn_attempt=True,
            reason=f"跟进执行结果：{outcome}",
        )
        poke()
        return status


class FollowupInvocator:
    """Synthetic chat invocation for a due ``mode="followup"`` scheduled task.

    Excludes ``schedule`` (no recursive timers), ``ops``, ``sandbox``, and ``action_tools``.
    """

    def __init__(self, qq: QQ, task: TaskRecord, settings: Settings, *, ports: RunPorts | None = None) -> None:
        self.qq = qq
        self.task = task
        self.settings = settings
        self.group_id = task.group_id
        self.user_id = task.user_id
        self.trigger_message_id = should_quote_trigger(task) or 0
        self.reply_qq_message_id: int | None = None
        self.deps: Deps | None = None
        self.exec = RunExecutor(
            qq,
            "chat",
            settings,
            task.group_id,
            user_id=task.user_id,
            trigger_message_id=self.trigger_message_id,
            record_handler="followup",
            ports=ports or invoke.default_ports(react_enabled=False),
        )

    @property
    def invocation_id(self) -> UUID | None:
        return self.exec.invocation_id

    @property
    def meta(self) -> Meta:
        return self.exec.meta

    @property
    def recorder(self) -> TranscriptRecorder:
        return self.exec.recorder

    @property
    def notes(self) -> TraceNotes:
        return self.exec.notes

    async def run(self) -> str:
        async def _on_error(exc: Exception) -> None:
            await reply_flow.notify_refusal(
                self.qq,
                group_id=self.group_id,
                user_id=self.user_id,
                trigger_message_id=self.trigger_message_id,
                settings=self.settings,
                exc=exc,
            )

        return await self.exec.run(
            self._run,
            on_error=_on_error,
            react_received=False,
            slow_timer=False,
        )

    async def _run(self) -> str:
        task = self.task
        ident = await identity(self.qq)
        self.notes.bot = (ident.self_id, self.settings.persona.name)
        await self.exec.start_row(f"[定时跟进 {task.label}] {task.title}")
        try:
            resolved_model = chat_model("chat")
        except TaskNotConfigured:
            LOGGER.warning("chat has no model route; scheduled followup {} failed", task.label)
            return "failed"

        deps = Deps(
            self.qq,
            self.group_id,
            self.user_id,
            self.settings,
            Handles(),
            "chat",
            self_id=ident.self_id,
            trigger_message_id=self.trigger_message_id or None,
            invocation_id=str(self.invocation_id) if self.invocation_id is not None else None,
            request_text=f"{task.title}\n{task.prompt}".strip(),
            notes=self.notes,
        )
        tool_list = tool_names(self.settings.tools.enabled, "followup")
        if self.group_id is None:
            tool_list = [name for name in tool_list if name not in _GROUP_ONLY_TOOLS]
        drawing = draw.skill_tools("chat", tool_list)
        upfront = [name for name in tool_list if name not in drawing]
        capabilities: list[AbstractCapability[Deps]] = [draw.capability(drawing)] if drawing else []

        nonce = secrets.token_hex(3)
        requester = await member_label(self.group_id, self.user_id)
        prompt = build_followup_prompt(task, nonce=nonce, requester=requester, now=now_text())
        agent = self._agent(
            resolved_model,
            tools=tools_for(upfront),
            capabilities=capabilities,
            instructions=instructions(
                "chat",
                self.settings,
                self.group_id,
                tools=upfront,
                sandbox=None,
                draw=bool(drawing),
                report=False,
                followup=True,
                nonce=nonce,
            ),
            nonce=nonce,
        )
        mod_text = f"{task.title}\n{task.prompt}"
        return await self._execute(agent, prompt, deps, resolved_model, mod_text)

    def _agent(
        self,
        resolved_model: ResolvedModel,
        *,
        tools: list[Tool[Deps]],
        capabilities: list[AbstractCapability[Deps]],
        instructions: str,
        nonce: str = "",
    ) -> Agent[Deps, BotReply]:
        return reply_flow.build_reply_agent(
            resolved_model,
            handler="chat",
            record_handler="followup",
            budget=reply_flow.budget_for(self.settings, has_sandbox=False, route_limits=resolved_model.route_limits),
            recorder=self.recorder,
            tools=tools,
            capabilities=capabilities,
            instructions=instructions,
            nonce=nonce,
        )

    async def _execute(
        self,
        agent: Agent[Deps, BotReply],
        prompt: str | list[UserContent],
        deps: Deps,
        resolved_model: ResolvedModel,
        mod_text: str,
        *,
        history: list[ModelMessage] | None = None,
    ) -> str:
        budget = reply_flow.budget_for(self.settings, has_sandbox=False, route_limits=resolved_model.route_limits)
        outcome = await self.exec.execute(
            RunSpec(
                agent=agent,
                prompt=prompt,
                deps=deps,
                model=resolved_model,
                limits=reply_flow.usage_limits_for(budget, resolved_model.route_limits),
                mod_text=mod_text,
                history=history,
            )
        )
        self.deps = deps
        return await reply_flow.conclude_reply(
            self.exec,
            mod_text=mod_text,
            outcome=outcome,
            deps=deps,
            deliver=self.deliver,
            get_reply_id=lambda: self.reply_qq_message_id,
        )

    async def deliver(self, reply: BotReply) -> None:
        # Forwards cannot quote or @mention: post a brief @mention lead-in first in groups.
        if self.group_id is not None and reply.mode == "forward":
            await send_task_text(
                self.qq,
                task=self.task,
                text=f"定时跟进「{self.task.title}」（{self.task.label}），结果见下面。",
                mention=True,
            )
        self.meta.total_s = self.exec.elapsed()
        mention_id = self.user_id if (self.group_id is not None and reply.mode == "plain") else None
        self.reply_qq_message_id = await reply_flow.deliver_reply(
            self.qq,
            group_id=self.group_id,
            user_id=self.user_id,
            trigger_message_id=self.trigger_message_id,
            settings=self.settings,
            meta=self.meta,
            recorder=self.recorder,
            deps=self.deps,
            reply=reply,
            mention_user_id=mention_id,
        )


def build_followup_prompt(task: TaskRecord, *, nonce: str, requester: str, now: str = "") -> str:
    """User prompt for a due ``mode="followup"`` task, with nonce-isolated data blocks."""

    def block(tag: str, body: str) -> str:
        name = f"{tag}-{nonce}"
        return f"<{name}>\n{body.replace(nonce, '*' * len(nonce))}\n</{name}>"

    facts = [
        f"编号：{task.label}",
        f"请求者：{requester}",
        f"创建时间：{format_bj(task.created_at)}（北京时间）",
        f"预定触发时间：{format_bj(task.fire_at)}（北京时间）",
        f"标题：{task.title}",
    ]
    parts = [
        block("定时跟进任务", "\n".join(facts)),
        block("任务说明", task.prompt or task.title),
        f"现在是 {now or now_text()}（北京时间），以这个时间为准。",
        "请按上面的任务说明用工具查证当前最新情况并直接回复请求者；"
        "简短结论用 mode=plain，需要附依据或来源时用 mode=forward，不要选 silent。",
    ]
    return "\n\n".join(parts)
