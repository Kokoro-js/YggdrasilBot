"""Synthetic chat invocation for due ``mode="followup"`` scheduled tasks.

Mirrors ``yggdrasil.runs.pipeline.report``: composes :class:`RunExecutor` and :mod:`yggdrasil.runs.pipeline.reply`,
runs with read-only tools (no ``schedule``, ``ops``, ``sandbox``, or ``action_tools``), and delivers
either ``mode=plain`` (with group ``@mention``) or ``mode=forward`` (with a short ``@mention`` lead-in).
"""

import secrets
from uuid import UUID

from pydantic_ai.capabilities import AbstractCapability

from yggdrasil.core.log import LOGGER
from yggdrasil.core.runtime import snapshot
from yggdrasil.core.settings import Settings
from yggdrasil.domain.chat.people import member_label
from yggdrasil.domain.schedule import store
from yggdrasil.domain.schedule.runner import poke, send_task_text, should_quote_trigger
from yggdrasil.domain.schedule.store import TaskRecord, format_bj
from yggdrasil.llm.registry import TaskNotConfigured
from yggdrasil.qq.client import QQ
from yggdrasil.qq.state import identity
from yggdrasil.runs.agent.deps import Deps, Handles
from yggdrasil.runs.agent.skills import draw
from yggdrasil.runs.agent.tools import tool_names, tools_for
from yggdrasil.runs.execution import ratelimit, tokens
from yggdrasil.runs.execution.runner import RunExecutor, RunPorts
from yggdrasil.runs.pipeline.prompt import instructions, now_text
from yggdrasil.runs.pipeline.reply import notify_refusal, run_reply

# Group-only tools excluded when a followup runs in a superuser's private chat (group_id is None).
_GROUP_ONLY_TOOLS = frozenset(
    {"search_history", "get_messages_around", "recent_chat", "search_images", "lookup_glossary", "get_profile"}
)


async def run_followup(qq: QQ, task: TaskRecord, *, ports: RunPorts | None = None) -> str:
    """Execute a due ``mode="followup"`` scheduled task and update its status in Postgres."""
    snap = snapshot()
    settings = snap.settings(task.group_id)
    is_super = task.user_id in snap.superusers
    if task.group_id is not None and not is_super and await tokens.exhausted(task.group_id, settings.ratelimit):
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


async def _no_reaction(*_: object) -> None:
    """Followups post fresh messages and do not re-react to the original trigger message."""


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
        self.exec = RunExecutor(
            qq,
            "chat",
            settings,
            task.group_id,
            user_id=task.user_id,
            trigger_message_id=self.trigger_message_id,
            record_handler="followup",
            ports=ports or RunPorts(react=_no_reaction),
        )

    @property
    def invocation_id(self) -> UUID | None:
        return self.exec.invocation_id

    async def run(self) -> str:
        async def _on_error(exc: Exception) -> None:
            await notify_refusal(self.exec, exc)

        return await self.exec.run(
            self._run,
            on_error=_on_error,
            react_received=False,
            slow_timer=False,
        )

    async def _run(self) -> str:
        task, notes = self.task, self.exec.notes
        ident = await identity(self.qq)
        notes.bot = (ident.self_id, self.settings.persona.name)
        invocation_id = await self.exec.start_row(f"[定时跟进 {task.label}] {task.title}")
        try:
            model = self.exec.ports.model("chat")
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
            invocation_id=str(invocation_id),
            request_text=f"{task.title}\n{task.prompt}".strip(),
            notes=notes,
            spend=self.exec.spend,
        )
        tool_list = tool_names(self.settings.tools.enabled, "followup")
        if self.group_id is None:
            tool_list = [name for name in tool_list if name not in _GROUP_ONLY_TOOLS]
        drawing = draw.skill_tools("chat", tool_list)
        upfront = [name for name in tool_list if name not in drawing]
        capabilities: list[AbstractCapability[Deps]] = [draw.capability(drawing)] if drawing else []

        nonce = secrets.token_hex(3)
        requester = await member_label(self.group_id, self.user_id)
        return await run_reply(
            self.exec,
            model=model,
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
            prompt=build_followup_prompt(task, nonce=nonce, requester=requester, now=now_text()),
            deps=deps,
            mod_text=f"{task.title}\n{task.prompt}",
            nonce=nonce,
            announce=self._announce_forward if self.group_id is not None else None,
            announce_forward_only=True,
            mention_user_id=self.user_id if self.group_id is not None else None,
        )

    async def _announce_forward(self) -> None:
        # Forwards cannot quote or @mention: post a brief @mention lead-in first in groups.
        await send_task_text(
            self.qq,
            task=self.task,
            text=f"定时跟进「{self.task.title}」（{self.task.label}），结果见下面。",
            mention=True,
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
