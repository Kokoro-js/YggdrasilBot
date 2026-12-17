"""One triggered run (chat / tldr): plan, moderation, agent via :class:`RunExecutor`, delivery, bookkeeping."""

import contextlib
from datetime import timedelta
from typing import Literal
from uuid import UUID

from pydantic_ai import Agent, Tool
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ModelRequest, SystemPromptPart, UserContent

from yggdrasil.agent.context import build_context, build_followup_context
from yggdrasil.agent.deps import Deps, Handles, OpsState, QuotedMessage
from yggdrasil.agent.permissions import Role, may_recall, speaker_role
from yggdrasil.agent.skills import at_hand, draw, skills_for
from yggdrasil.agent.tools import action_tools, suite_enabled, tools_for
from yggdrasil.agent.tools import sandbox as sandbox_tools
from yggdrasil.core.log import LOGGER
from yggdrasil.core.metrics import INVOCATIONS
from yggdrasil.delivery.send import react
from yggdrasil.execution.runner import RunExecutor, RunPorts, RunSpec
from yggdrasil.llm.errors import describe
from yggdrasil.llm.registry import Pinned, ResolvedModel, TaskNotConfigured, chat_model, pins
from yggdrasil.media import inline_images
from yggdrasil.moderation.guard import moderate
from yggdrasil.ops import skill as ops_skill
from yggdrasil.pipeline import plan, ratelimit, recalls, record, repeats
from yggdrasil.pipeline import reply as reply_flow
from yggdrasil.pipeline import session as sessions
from yggdrasil.pipeline.prompt import instructions, now_text, switch_note, workspace_rules
from yggdrasil.qq.client import QQ
from yggdrasil.qq.model import Incoming
from yggdrasil.qq.state import identity
from yggdrasil.runtime import snapshot
from yggdrasil.sandbox import Session, manager
from yggdrasil.schema import BotReply
from yggdrasil.settings import Settings
from yggdrasil.transcript import store as transcripts
from yggdrasil.transcript.capture import TranscriptRecorder
from yggdrasil.transcript.notes import TraceNotes
from yggdrasil.triggers.index import Resolved

Handler = Literal["chat", "tldr"]
# How long before the answer's conversation was kept its newest seen chat message may have been sent.
_SEEN_SLACK = timedelta(hours=1)


async def run(qq: QQ, incoming: Incoming, resolved: Resolved, handler: Handler, request_text: str) -> None:
    snap = snapshot()
    group_id = incoming.group_id
    settings = snap.settings(group_id)
    role = speaker_role(incoming, snap.superusers)
    superuser = role == "superuser"
    user_id, message_id = incoming.user_id, incoming.message_id
    repeat = None if superuser else repeats.key(incoming, resolved, handler, request_text)
    if repeat is not None and not await repeats.first(repeat, settings.ratelimit.repeat_window_s):
        LOGGER.info("repeated {} request ignored user={} group={}", handler, user_id, group_id)
        INVOCATIONS.add(1, {"handler": handler, "outcome": "repeat"})
        await react(qq, group_id, message_id, settings.interaction.silent_emoji)
        return
    answered = False
    try:
        if reason := await ratelimit.check(group_id, user_id, settings.ratelimit, superuser=superuser):
            LOGGER.info("rate limited ({}) user={} group={}", reason, user_id, group_id)
            INVOCATIONS.add(1, {"handler": handler, "outcome": "ratelimited"})
            await react(qq, group_id, message_id, settings.interaction.ratelimited_emoji)
            return
        with recalls.watch(group_id, message_id) as watch:
            async with ratelimit.slot(group_id, user_id, settings.ratelimit) as granted:
                if not granted:
                    LOGGER.info("request dropped: queue full or timed out user={} group={}", user_id, group_id)
                    INVOCATIONS.add(1, {"handler": handler, "outcome": "busy"})
                    await react(qq, group_id, message_id, settings.interaction.ratelimited_emoji)
                    return
                if watch.recalled:
                    LOGGER.info("{} request recalled while queued user={} group={}", handler, user_id, group_id)
                    INVOCATIONS.add(1, {"handler": handler, "outcome": "cancelled"})
                    return
                inv = Invocator(qq, incoming, resolved, handler, request_text, settings, group_id, role, watch=watch)
                status = await inv.run()
                answered = status not in ("failed", "cancelled")
    finally:
        if repeat is not None and not answered:
            # Nothing came of it (rate limited, queue full, failed, recalled): asking again must work.
            with contextlib.suppress(Exception):
                await repeats.forget(repeat)


def default_ports(*, react_enabled: bool = True) -> RunPorts:
    """Build default :class:`RunPorts` from module bindings so callers (and existing tests) get consistent wiring."""

    async def _no_react(*_a: object, **_k: object) -> None:
        return None

    return RunPorts(
        moderate=moderate,
        react=react if react_enabled else _no_react,
        start_row=record.start_row,
        progress_row=record.progress_row,
        finish_row=record.finish_row,
        save_verdict=record.save_verdict,
        save_transcript=transcripts.save_invocation,
        add_tokens=ratelimit.add_tokens,
    )


class Invocator:
    """Chat / tldr invocation orchestrator composing :class:`RunExecutor` and :mod:`yggdrasil.pipeline.plan`."""

    def __init__(
        self,
        qq: QQ,
        incoming: Incoming,
        resolved: Resolved,
        handler: Handler,
        request_text: str,
        settings: Settings,
        group_id: int | None,
        role: Role = "member",
        *,
        watch: recalls.Watch | None = None,
        ports: RunPorts | None = None,
    ) -> None:
        self.qq = qq
        self.incoming = incoming
        self.resolved = resolved
        self.handler: Handler = handler
        self.request_text = request_text
        self.settings = settings
        self.group_id = group_id
        self.user_id = incoming.user_id
        self.trigger_message_id = incoming.message_id
        self.rule_id = resolved.rule_id
        self.role: Role = role
        self.reply_qq_message_id: int | None = None
        self.deps: Deps | None = None
        self.sandbox: Session | None = None
        self._keep: tuple[sessions.Setup, str] | None = None
        self.exec = RunExecutor(
            qq,
            handler,
            settings,
            group_id,
            user_id=incoming.user_id,
            trigger_message_id=incoming.message_id,
            rule_id=resolved.rule_id,
            watch=watch,
            ports=ports or default_ports(),
        )

    @property
    def invocation_id(self) -> UUID | None:
        return self.exec.invocation_id

    @invocation_id.setter
    def invocation_id(self, value: UUID | None) -> None:
        self.exec.invocation_id = value

    @property
    def meta(self) -> record.Meta:
        return self.exec.meta

    @property
    def recorder(self) -> TranscriptRecorder:
        return self.exec.recorder

    @property
    def notes(self) -> TraceNotes:
        return self.exec.notes

    @property
    def watch(self) -> recalls.Watch:
        return self.exec.watch

    async def run(self) -> str:
        """Run, record and return the status (``failed`` when it raised)."""

        async def _on_error(exc: Exception) -> None:
            if not await reply_flow.notify_refusal(
                self.qq,
                group_id=self.group_id,
                user_id=self.user_id,
                trigger_message_id=self.trigger_message_id,
                settings=self.settings,
                exc=exc,
            ):
                await reply_flow.signal(
                    self.exec, self.settings.interaction.failure_emoji, f"出错了：{describe(exc)[:300]}"
                )

        async def _on_cleanup() -> None:
            if self.sandbox is not None:
                await self.sandbox.close()

        return await self.exec.run(self._run, on_error=_on_error, on_cleanup=_on_cleanup)

    # --- main flow ---------------------------------------------------------
    async def _run(self) -> str:
        ident = await identity(self.qq)
        persona = self.settings.persona.name
        self.notes.bot = (ident.self_id, persona)
        replied_bot_msg = self._replied_bot_message(ident.self_id)
        recall_target = (
            replied_bot_msg
            if replied_bot_msg is not None
            and self.group_id is not None
            and await may_recall(self.role, self.user_id, self.group_id, replied_bot_msg)
            else None
        )
        recall = None if replied_bot_msg is None else recall_target is not None
        session = await self._session(replied_bot_msg)
        s = plan.shape(
            self.handler,
            self.settings,
            self.group_id,
            superuser=self.role == "superuser",
            session=session,
            suite=self._suite_enabled,
            pins=pins,
        )
        held = await ops_skill.held(s.skills, self.user_id, self.request_text or self.incoming.text)
        if s.session is not None and replied_bot_msg is not None and self.group_id is not None:
            ctx = await build_followup_context(
                self.incoming,
                self.settings,
                self_id=ident.self_id,
                bot_name=persona,
                request_text=self.request_text,
                handles=s.session.handles,
                nonce=s.session.nonce,
                answer_qq_id=replied_bot_msg,
                seen_message_id=s.session.seen_message_id,
                since=s.session.created_at - (_SEEN_SLACK if s.session.seen_message_id is not None else timedelta()),
                now=now_text(),
                recall=bool(recall),
                workspace=s.sandbox,
                held=held,
            )
            self.recorder.prior = s.session.messages
            self.recorder.continued_from = str(s.session.invocation_id)
        else:
            ctx = await build_context(
                self.incoming,
                self.resolved,
                self.settings,
                self_id=ident.self_id,
                bot_name=persona,
                request_text=self.request_text,
                now=now_text(),
                workspace=s.sandbox,
                recall=recall,
                held=held,
            )
        await self.exec.start_row(self.request_text or ctx.trigger.text)
        actions = action_tools(self.settings)
        pinned = Pinned(frozenset(s.tools) | {tool.name for tool in actions}, sessions.SWITCH_MARK)
        try:
            resolved_model = chat_model(s.route, pinned=pinned if s.switch else None)
        except TaskNotConfigured:
            LOGGER.warning("task {} has no model route; configure it in the dashboard", s.route)
            await self.exec.status_react(self.settings.interaction.failure_emoji)
            return "failed"

        mod_text = f"{ctx.request_text or ctx.trigger.text}\n{ctx.target.text if ctx.target is not ctx.trigger else ''}"
        managing = ops_skill.ID in s.skills
        quoted = (
            QuotedMessage(ctx.target.qq_message_id, ctx.target.is_self, ctx.target.text)
            if ctx.target is not ctx.trigger
            else None
        )
        deps = Deps(
            self.qq,
            self.group_id,
            self.user_id,
            self.settings,
            ctx.handles,
            s.route,
            recall_target=recall_target,
            answer_message_id=replied_bot_msg,
            self_id=ident.self_id,
            trigger_message_id=self.trigger_message_id,
            invocation_id=str(self.invocation_id) if self.invocation_id is not None else None,
            request_text=ctx.request_text or ctx.trigger.text,
            quoted_text="" if ctx.target is ctx.trigger or ctx.target.is_self else ctx.target.text,
            notes=self.notes,
            # In their private chat every word is the superuser's own and to the bot: calls run as in an ops run.
            ops=OpsState(quoted=quoted, held=held, ask_first=self.group_id is not None) if managing else None,
            speaker_role=self.role,
        )
        if self.notes.full:
            self.notes.context = ctx.display

        tools_cfg = self.settings.tools
        suite = sandbox_tools.Suite()
        if s.sandbox and self.group_id is not None:
            self.sandbox = deps.sandbox = manager().session(
                self.group_id,
                invocation_id=deps.invocation_id,
                cfg=tools_cfg,
            )
            suite = sandbox_tools.suite(exclude=frozenset() if tools_cfg.sandbox_delegate else frozenset({"delegate"}))
            deps.workspace_rules = workspace_rules(tools_cfg, s.tools + s.added + suite.names)
        system = (
            s.session.setup.instructions
            if s.session
            else instructions(
                self.handler,
                self.settings,
                self.group_id,
                tools=s.upfront + suite.names,
                sandbox=tools_cfg if s.sandbox else None,
                draw=bool(s.drawing),
                report=False,
                nonce=ctx.nonce,
            )
        )
        self._keep = (sessions.Setup(s.route, system, s.tools, s.sandbox, s.skills), ctx.nonce)
        skill_tools, skill_texts = at_hand(s.skills) if s.switch else ([], [])
        caps = [] if s.switch else skills_for(s.skills, s.drawing, extra={ops_skill.ID: ops_skill.capability})
        agent = self._agent(
            resolved_model,
            tools=tools_for(s.upfront) + actions + suite.tools + skill_tools,
            capabilities=suite.capabilities + caps,
            instructions=system,
            nonce=ctx.nonce,
        )
        prompt = await inline_images(
            ctx, self.qq, self.group_id, self.user_id, s.route, self.settings.context.inline_images, self.notes
        )
        history = s.session.messages if s.session else None
        if s.session and s.turning:
            note = switch_note(
                self.settings,
                self.group_id,
                tools=s.upfront + suite.names,
                sandbox=tools_cfg if s.sandbox else None,
                skills=skill_texts + ([draw.GENERATE_INSTRUCTIONS] if draw.GENERATE in s.added else []),
                nonce=ctx.nonce,
            )
            history = [*s.session.messages, ModelRequest(parts=[SystemPromptPart(note)])]
        return await self._execute(agent, prompt, deps, resolved_model, mod_text, history=history)

    def _suite_enabled(self, handler: str) -> bool:
        return suite_enabled(
            self.settings,
            handler,
            self.group_id,
            global_settings=snapshot().settings(),
            configured=manager().configured,
        )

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
            handler=self.handler,
            record_handler=self.handler,
            budget=reply_flow.budget_for(
                self.settings, has_sandbox=self.sandbox is not None, route_limits=resolved_model.route_limits
            ),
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
        budget = reply_flow.budget_for(
            self.settings, has_sandbox=self.sandbox is not None, route_limits=resolved_model.route_limits
        )
        outcome = await self.exec.execute(
            RunSpec(
                agent=agent,
                prompt=prompt,
                deps=deps,
                model=resolved_model,
                limits=reply_flow.usage_limits_for(budget, resolved_model.route_limits),
                mod_text=mod_text,
                history=history,
                workspace=self.sandbox.backend if self.sandbox is not None else None,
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
            keep_session=self._keep_session,
        )

    def _replied_bot_message(self, self_id: int) -> int | None:
        r = self.incoming.reply
        if self.handler != "chat" or self.group_id is None or r is None or r.sender.user_id != self_id:
            return None
        return r.message_id

    async def _session(self, answer: int | None) -> sessions.Session | None:
        minutes = self.settings.context.continue_minutes
        if answer is None or self.group_id is None or minutes <= 0 or not self.settings.privacy.capture_llm_content:
            return None
        try:
            found = await sessions.load(self.group_id, answer, timedelta(minutes=minutes))
        except Exception:
            LOGGER.exception("session lookup failed")
            return None
        if found is None:
            return None
        if not plan.continuable(
            found,
            self.handler,
            self.settings,
            self.group_id,
            superuser=self.role == "superuser",
            suite=self._suite_enabled,
            pins=pins,
        ):
            LOGGER.info("invocation {} used tools this run can't have; starting over", found.invocation_id)
            return None
        LOGGER.info("continuing the conversation of invocation {}", found.invocation_id)
        return found

    async def _keep_session(self, messages: list[ModelMessage], handles: Handles) -> None:
        if (
            self._keep is None
            or self.invocation_id is None
            or self.group_id is None
            or not self.settings.privacy.capture_llm_content
        ):
            return
        from yggdrasil.memory.search import find_by_qq_id

        try:
            seen = await find_by_qq_id(self.group_id, self.trigger_message_id)
        except Exception:
            LOGGER.exception("trigger lookup failed")
            seen = None
        setup, nonce = self._keep
        await sessions.save(self.invocation_id, setup, messages, handles, nonce, seen.id if seen else None)

    async def deliver(self, reply: BotReply) -> None:
        self.meta.total_s = self.exec.elapsed()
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
        )
