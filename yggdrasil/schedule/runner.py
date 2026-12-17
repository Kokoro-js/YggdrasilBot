"""Event-driven scheduler loop and execution (``remind`` and ``FollowupInvocator``)."""

import asyncio
import contextlib
import secrets
from datetime import UTC, datetime, timedelta
from uuid import UUID

from pydantic_ai import Agent, Tool
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, UserContent

from yggdrasil.agent.deps import Deps, Handles
from yggdrasil.agent.skills import draw
from yggdrasil.agent.tools import tool_names, tools_for
from yggdrasil.core import inflight
from yggdrasil.core.log import LOGGER
from yggdrasil.delivery.send import MessageDropped, send_text
from yggdrasil.execution.record import Meta
from yggdrasil.execution.runner import RunExecutor, RunPorts, RunSpec
from yggdrasil.llm.registry import ResolvedModel, TaskNotConfigured, chat_model
from yggdrasil.people import member_label
from yggdrasil.pipeline import invoke, ratelimit
from yggdrasil.pipeline import reply as reply_flow
from yggdrasil.pipeline.prompt import instructions, now_text
from yggdrasil.qq import client as qq_client
from yggdrasil.qq.client import QQ
from yggdrasil.qq.model import Dropped, QQError, Unconfirmed
from yggdrasil.qq.state import identity
from yggdrasil.runtime import snapshot
from yggdrasil.schedule import store
from yggdrasil.schedule.store import TaskRecord, format_bj
from yggdrasil.schema import BotReply
from yggdrasil.settings import Settings
from yggdrasil.transcript.capture import TranscriptRecorder
from yggdrasil.transcript.notes import TraceNotes

_MAX_SLEEP_S = 60.0
_MAX_CONCURRENT = 4
_QUOTE_MAX_AGE = timedelta(hours=24)
# Group-only tools excluded when a followup runs in a superuser's private chat (group_id is None).
_GROUP_ONLY_TOOLS = frozenset(
    {"search_history", "get_messages_around", "recent_chat", "lookup_glossary", "get_profile"}
)

_wakeup: asyncio.Event | None = None
_sem: asyncio.Semaphore | None = None


def poke() -> None:
    """Wake the scheduler loop immediately after a task is created or modified."""
    if _wakeup is not None:
        _wakeup.set()


def _semaphore() -> asyncio.Semaphore:
    global _sem
    if _sem is None:
        _sem = asyncio.Semaphore(_MAX_CONCURRENT)
    return _sem


async def run_forever() -> None:
    """Sleep until the earliest due task (or poke / 60s safety net) and dispatch due tasks via ``inflight.track``."""
    global _wakeup
    _wakeup = asyncio.Event()
    try:
        while True:
            _wakeup.clear()
            try:
                expired = await store.expire_overdue()
                if expired:
                    LOGGER.info("expired {} overdue scheduled task(s)", expired)
                due = await store.claim_due(limit=_MAX_CONCURRENT)
                for task in due:
                    inflight.track(_run_one(task))
                next_at = await store.next_due_at()
            except asyncio.CancelledError:
                raise
            except Exception:
                LOGGER.exception("scheduled task loop tick failed")
                next_at = None
                sleep_s = 10.0
            else:
                if next_at is None:
                    sleep_s = _MAX_SLEEP_S
                else:
                    sleep_s = max(0.0, min((next_at - datetime.now(UTC)).total_seconds(), _MAX_SLEEP_S))
            if sleep_s <= 0:
                await asyncio.sleep(0.2)
                continue
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(_wakeup.wait(), timeout=sleep_s)
    finally:
        _wakeup = None


def _should_quote_trigger(task: TaskRecord, *, now: datetime | None = None) -> int | None:
    """Quote the originating group message only when it is present and recent (< 24h)."""
    if task.group_id is None or not task.trigger_qq_message_id:
        return None
    current = (now or datetime.now(UTC)).astimezone(UTC)
    if current - task.created_at.astimezone(UTC) >= _QUOTE_MAX_AGE:
        return None
    return task.trigger_qq_message_id


async def _send_group_or_dm_text(
    qq: QQ,
    *,
    task: TaskRecord,
    text: str,
    mention: bool,
) -> None:
    """Send a plain text message for ``task``, retrying once without ``reply_to`` if QQ rejects a stale quote."""
    ident = await identity(qq)
    reply_to = _should_quote_trigger(task)
    mention_id = task.user_id if (mention and task.group_id is not None) else None
    try:
        await send_text(
            qq,
            group_id=task.group_id,
            user_id=task.user_id,
            reply_to=reply_to,
            text=text,
            self_id=ident.self_id,
            nickname=ident.nickname,
            mention_user_id=mention_id,
        )
    except (Dropped, MessageDropped, Unconfirmed):
        raise
    except QQError:
        if reply_to is None:
            raise
        LOGGER.info("scheduled task {}: reply_to={} rejected, retrying without quote", task.label, reply_to)
        await send_text(
            qq,
            group_id=task.group_id,
            user_id=task.user_id,
            reply_to=None,
            text=text,
            self_id=ident.self_id,
            nickname=ident.nickname,
            mention_user_id=mention_id,
        )


def _fire_time_cancel_reason(task: TaskRecord) -> str | None:
    """Check whether ``task`` is still allowed to fire under current runtime settings, bans, and roles."""
    snap = snapshot()
    is_super = task.user_id in snap.superusers
    if task.group_id is None:
        if not is_super:
            return "发起人已不是超级管理员，私聊定时任务已取消"
        if not snap.settings().tools.schedule:
            return "定时任务功能已关闭"
        return None
    if not snap.group_enabled(task.group_id):
        return f"群 {task.group_id} 已停用"
    if not snap.settings(task.group_id).tools.schedule:
        return "本群定时任务功能已关闭"
    if not is_super and snap.banned(task.user_id, task.group_id):
        return "发起人已被封禁"
    return None


async def _run_one(task: TaskRecord) -> None:
    """Execute one claimed task under the concurrency semaphore."""
    async with _semaphore():
        try:
            await execute_task(task)
        except Exception:
            LOGGER.exception("unhandled error executing scheduled task {}", task.label)
            await store.finish_task(task.id, status="failed", error="执行时发生未预期错误")


async def execute_task(task: TaskRecord, *, qq: QQ | None = None, ports: RunPorts | None = None) -> str:
    """Run a single claimed ``TaskRecord``; returns its resulting status."""
    if reason := _fire_time_cancel_reason(task):
        LOGGER.info("scheduled task {} cancelled at fire time: {}", task.label, reason)
        await store.finish_task(task.id, status="cancelled", error=reason, cancelled_by="system")
        return "cancelled"

    conn = qq if qq is not None else qq_client.connected()
    if conn is None:
        status = await store.defer_task(
            task.id, fire_at=task.fire_at, attempts=task.attempts, burn_attempt=False, reason="QQ 连接暂不可用"
        )
        poke()
        return status

    if task.mode == "remind":
        return await _run_remind(conn, task)
    return await _run_followup(conn, task, ports=ports)


async def _run_remind(qq: QQ, task: TaskRecord) -> str:
    try:
        await _send_group_or_dm_text(qq, task=task, text=f"定时提醒（{task.label}）：{task.title}", mention=True)
    except Unconfirmed:
        # Never retry Unconfirmed: QQ usually delivered the message despite missing ack.
        LOGGER.warning("scheduled remind {} unconfirmed; marking done to prevent duplicate", task.label)
        await store.finish_task(task.id, status="done", error="QQ 未返回确认回执")
        return "done"
    except (Dropped, MessageDropped) as exc:
        await store.finish_task(task.id, status="failed", error=f"消息被 QQ 拦截：{exc}")
        return "failed"
    except QQError as exc:
        LOGGER.warning("scheduled remind {} send failed: {}", task.label, exc)
        status = await store.defer_task(
            task.id, fire_at=task.fire_at, attempts=task.attempts, burn_attempt=True, reason=str(exc)
        )
        poke()
        return status
    await store.finish_task(task.id, status="done")
    return "done"


async def _run_followup(qq: QQ, task: TaskRecord, *, ports: RunPorts | None = None) -> str:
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
            await _send_group_or_dm_text(qq, task=task, text=notice, mention=True)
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
        self.trigger_message_id = _should_quote_trigger(task) or 0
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
            await _send_group_or_dm_text(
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
