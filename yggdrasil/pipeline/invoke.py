"""One triggered run (chat / tldr). ``Invocator._run`` goes through it in order: decide what the run is made of,
read the context, set the agent up, then hand over to ``pipeline.reply``."""

import contextlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import Literal
from uuid import UUID

from pydantic_ai import Tool
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ModelRequest, SystemPromptPart

from yggdrasil.agent import background
from yggdrasil.agent.context import BuiltContext, build_context, build_followup_context
from yggdrasil.agent.deps import Deps, Handles, OpsState, QuotedMessage
from yggdrasil.agent.permissions import Role, may_recall, speaker_role
from yggdrasil.agent.skills import at_hand, draw, skills_for
from yggdrasil.agent.tools import action_tools, tools_for
from yggdrasil.agent.tools import sandbox as sandbox_tools
from yggdrasil.core.log import LOGGER
from yggdrasil.core.metrics import INVOCATIONS
from yggdrasil.delivery.send import react
from yggdrasil.execution import recalls
from yggdrasil.execution.runner import RunExecutor, RunPorts
from yggdrasil.ingest.normalize import normalize
from yggdrasil.llm.errors import describe
from yggdrasil.llm.registry import Pinned, TaskNotConfigured, pins
from yggdrasil.media import inline_images
from yggdrasil.memory.search import find_by_qq_id
from yggdrasil.ops import skill as ops_skill
from yggdrasil.pipeline import plan, ratelimit, repeats
from yggdrasil.pipeline import session as sessions
from yggdrasil.pipeline.prompt import instructions, now_text, switch_note, workspace_rules
from yggdrasil.pipeline.reply import notify_refusal, run_reply
from yggdrasil.qq.client import QQ
from yggdrasil.qq.model import Incoming, Message, Sender
from yggdrasil.qq.state import identity
from yggdrasil.runtime import snapshot
from yggdrasil.sandbox import Session, manager
from yggdrasil.settings import Settings
from yggdrasil.triggers.index import Resolved

Handler = Literal["chat", "tldr"]
# How long before the answer's conversation was kept its newest seen chat message may have been sent.
_SEEN_SLACK = timedelta(hours=1)


async def run(qq: QQ, incoming: Incoming, resolved: Resolved, handler: Handler, request_text: str) -> None:
    snap = snapshot()
    group_id = incoming.group_id
    settings = snap.settings(group_id)
    role = speaker_role(incoming, snap.superusers)

    async def start(watch: recalls.Watch) -> str:
        return await Invocator(
            qq, incoming, resolved, handler, request_text, settings, group_id, role, watch=watch
        ).run()

    repeat = repeats.key(incoming, resolved, handler, request_text)
    await admitted(qq, incoming, handler, settings, start, superuser=role == "superuser", repeat=repeat)


async def admitted(
    qq: QQ,
    incoming: Incoming,
    handler: str,
    settings: Settings,
    start: Callable[[recalls.Watch], Awaitable[str]],
    *,
    superuser: bool,
    repeat: str | None,
) -> None:
    """``start`` a run (it returns the run's status) once the limits let it: not a repeat of one just answered
    (``repeat``, a key of ``pipeline.repeats``), within the rate limits, in a free slot, not recalled meanwhile."""
    group_id, user_id, message_id = incoming.group_id, incoming.user_id, incoming.message_id
    if superuser:
        repeat = None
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
                if watch.stopped:
                    LOGGER.info("{} request recalled while queued user={} group={}", handler, user_id, group_id)
                    INVOCATIONS.add(1, {"handler": handler, "outcome": "cancelled"})
                    return
                answered = await start(watch) not in ("failed", "cancelled")
    finally:
        if repeat is not None and not answered:
            # Nothing came of it (rate limited, queue full, failed, recalled): asking again must work.
            with contextlib.suppress(Exception):
                await repeats.forget(repeat)


@dataclass(frozen=True, slots=True)
class _Plan:
    """What a run is, decided before anything is read."""

    bot_id: int
    answer: int | None  # the bot's message this request replies to
    recallable: bool  # the asker may have it recalled
    shape: plan.Shape
    held: str | None  # what waits for this superuser's confirmation, when the request confirms
    since: datetime | None  # the group's chat before this stays out (``agent.background``)


@dataclass(frozen=True, slots=True)
class _Setup:
    """What the agent is set up with."""

    system: str
    tools: list[Tool[Deps]]
    capabilities: list[AbstractCapability[Deps]]
    history: list[ModelMessage] | None
    workspace_rules: str


class Invocator:
    """One chat / tldr run."""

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
        self.role: Role = role
        self._sandbox: Session | None = None  # to close when the run ends
        self.exec = RunExecutor(
            qq,
            handler,
            settings,
            group_id,
            user_id=incoming.user_id,
            trigger_message_id=incoming.message_id,
            rule_id=resolved.rule_id,
            watch=watch,
            ports=ports,
        )

    @property
    def invocation_id(self) -> UUID | None:
        return self.exec.invocation_id

    async def run(self) -> str:
        """Run, record and return the status (``failed`` when it raised)."""

        async def _on_error(exc: Exception) -> None:
            if not await notify_refusal(self.exec, exc):
                await self.exec.signal(self.settings.interaction.failure_emoji, f"出错了：{describe(exc)[:300]}")

        async def _on_cleanup() -> None:
            if self._sandbox is not None:
                await self._sandbox.close()

        return await self.exec.run(self._run, on_error=_on_error, on_cleanup=_on_cleanup)

    async def _run(self) -> str:
        p = await self._plan()
        s, notes = p.shape, self.exec.notes
        notes.bot = (p.bot_id, self.settings.persona.name)
        ctx = await (self._fresh_context(p) if s.session is None else self._followup_context(p, s.session))
        invocation_id = await self.exec.start_row(self.request_text or ctx.trigger.text)
        actions = action_tools(self.settings)
        pinned = Pinned(frozenset(s.tools) | {tool.name for tool in actions}, sessions.SWITCH_MARK)
        try:
            model = self.exec.ports.model(s.route, pinned=pinned if s.switch else None)
        except TaskNotConfigured:
            LOGGER.warning("task {} has no model route; configure it in the dashboard", s.route)
            await self.exec.signal(self.settings.interaction.failure_emoji, "这个功能还没有配置模型，处理不了。")
            return await self.exec.finish("failed", f"任务 {s.route} 没有配置模型路由")

        if s.sandbox and self.group_id is not None:
            self._sandbox = manager().session(self.group_id, invocation_id=str(invocation_id), cfg=self.settings.tools)
        setup = self._setup(s, actions, ctx.nonce)
        deps = self._deps(p, ctx, str(invocation_id), setup.workspace_rules)
        if notes.full:
            notes.context = ctx.display
        kept = sessions.Setup(s.route, setup.system, s.tools, s.sandbox, s.skills)
        reply = self.incoming.reply
        return await run_reply(
            self.exec,
            model=model,
            tools=setup.tools,
            capabilities=setup.capabilities,
            instructions=setup.system,
            prompt=await inline_images(
                ctx, self.qq, self.group_id, self.user_id, s.route, self.settings.context.inline_images, notes
            ),
            deps=deps,
            mod_text=f"{deps.request_text}\n{ctx.target.text if ctx.target is not ctx.trigger else ''}",
            filter_text=f"{deps.request_text}\n{normalize(reply.segments).text if reply is not None else ''}",
            history=setup.history,
            nonce=ctx.nonce,
            keep_session=partial(self._keep_session, invocation_id, kept, ctx.nonce),
        )

    # --- deciding ------------------------------------------------------------
    async def _plan(self) -> _Plan:
        bot_id = (await identity(self.qq)).self_id
        answer = self._replied_bot_message(bot_id)
        since = await background.since(self.group_id) if self.group_id is not None else None
        if (refused := await self._refused_request()) is not None:
            since = datetime.fromtimestamp(self.incoming.time, UTC)
            if self.incoming.reply != refused:
                # The reply is to the notice: what it is about is the request that got no answer.
                self.incoming, answer = replace(self.incoming, reply=refused), None
        recallable = (
            answer is not None
            and self.group_id is not None
            and await may_recall(self.role, self.user_id, self.group_id, answer)
        )
        shape = plan.shape(
            self.handler,
            self.settings,
            self.group_id,
            superuser=self.role == "superuser",
            session=await self._session(answer, since),
            suite=plan.suite_gate(self.settings, self.group_id),
            pins=pins,
        )
        held = await ops_skill.held(shape.skills, self.user_id, self.request_text or self.incoming.text)
        return _Plan(bot_id, answer, recallable, shape, held, since)

    async def _refused_request(self) -> Message | None:
        """The request this one replies to, directly or through the bot's notice, when the provider refused it. The
        replied message itself when the history doesn't have the request (any more)."""
        r = self.incoming.reply
        if self.group_id is None or r is None:
            return None
        request_id = await background.refused_request(self.group_id, r.message_id)
        if request_id is None or request_id == r.message_id:
            return None if request_id is None else r
        m = await find_by_qq_id(self.group_id, request_id)
        if m is None:
            return r
        sender = Sender(m.user_id, m.sender_name)
        return Message(m.qq_message_id, self.group_id, sender, int(m.sent_at.timestamp()), m.segments or [])

    def _replied_bot_message(self, self_id: int) -> int | None:
        r = self.incoming.reply
        if self.handler != "chat" or self.group_id is None or r is None or r.sender.user_id != self_id:
            return None
        return r.message_id

    async def _session(self, answer: int | None, since: datetime | None) -> sessions.Session | None:
        minutes = self.settings.context.continue_minutes
        if answer is None or self.group_id is None or minutes <= 0 or not self.settings.privacy.capture_llm_content:
            return None
        try:
            found = await sessions.load(self.group_id, answer, timedelta(minutes=minutes), since)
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
            suite=plan.suite_gate(self.settings, self.group_id),
            pins=pins,
        ):
            LOGGER.info("invocation {} used tools this run can't have; starting over", found.invocation_id)
            return None
        LOGGER.info("continuing the conversation of invocation {}", found.invocation_id)
        return found

    # --- reading -------------------------------------------------------------
    async def _fresh_context(self, p: _Plan) -> BuiltContext:
        return await build_context(
            self.incoming,
            self.resolved,
            self.settings,
            self_id=p.bot_id,
            bot_name=self.settings.persona.name,
            request_text=self.request_text,
            workspace=p.shape.sandbox,
            recall=None if p.answer is None else p.recallable,
            held=p.held,
            since=p.since,
        )

    async def _followup_context(self, p: _Plan, session: sessions.Session) -> BuiltContext:
        """What the request adds to the conversation of the answer it replies to."""
        assert p.answer is not None  # a session is looked up by the answer
        self.exec.recorder.prior = session.messages
        self.exec.recorder.continued_from = str(session.invocation_id)
        return await build_followup_context(
            self.incoming,
            self.settings,
            self_id=p.bot_id,
            bot_name=self.settings.persona.name,
            request_text=self.request_text,
            handles=session.handles,
            nonce=session.nonce,
            answer_qq_id=p.answer,
            seen_message_id=session.seen_message_id,
            since=session.created_at - (_SEEN_SLACK if session.seen_message_id is not None else timedelta()),
            now=now_text(),
            recall=p.recallable,
            workspace=p.shape.sandbox,
            held=p.held,
        )

    # --- setting up ----------------------------------------------------------
    def _setup(self, s: plan.Shape, actions: list[Tool[Deps]], nonce: str) -> _Setup:
        """The agent's instructions, tools and history. A run that goes on from a session repeats its instructions
        and tools array to the byte, or the provider's cache of the conversation is lost."""
        cfg = self.settings.tools
        suite, rules = sandbox_tools.Suite(), ""
        if self._sandbox is not None:
            suite = sandbox_tools.suite(exclude=frozenset() if cfg.sandbox_delegate else frozenset({"delegate"}))
            rules = workspace_rules(cfg, s.tools + s.added + suite.names)
        names, sandbox = s.upfront + suite.names, cfg if s.sandbox else None
        if s.session is not None:
            system, history = s.session.setup.instructions, s.session.messages
        else:
            system, history = (
                instructions(
                    self.handler,
                    self.settings,
                    self.group_id,
                    tools=names,
                    sandbox=sandbox,
                    draw=bool(s.drawing),
                    report=False,
                    nonce=nonce,
                ),
                None,
            )
        skill_tools, skill_texts = at_hand(s.skills) if s.switch else ([], [])
        if s.session is not None and s.turning:
            note = switch_note(
                self.settings,
                self.group_id,
                tools=names,
                sandbox=sandbox,
                skills=skill_texts + ([draw.GENERATE_INSTRUCTIONS] if draw.GENERATE in s.added else []),
                nonce=nonce,
            )
            history = [*s.session.messages, ModelRequest(parts=[SystemPromptPart(note)])]
        skills = [] if s.switch else skills_for(s.skills, s.drawing, extra={ops_skill.ID: ops_skill.capability})
        return _Setup(
            system=system,
            tools=tools_for(s.upfront) + actions + suite.tools + skill_tools,
            capabilities=suite.capabilities + skills,
            history=history,
            workspace_rules=rules,
        )

    def _deps(self, p: _Plan, ctx: BuiltContext, invocation_id: str, workspace_rules: str) -> Deps:
        about = ctx.target if ctx.target is not ctx.trigger else None  # the message the request is about
        ops = None
        if ops_skill.ID in p.shape.skills:
            quoted = QuotedMessage(about.qq_message_id, about.is_self, about.text) if about is not None else None
            # In their private chat every word is the superuser's own and to the bot: calls run as in an ops run.
            ops = OpsState(quoted=quoted, held=p.held, ask_first=self.group_id is not None)
        return Deps(
            self.qq,
            self.group_id,
            self.user_id,
            self.settings,
            ctx.handles,
            p.shape.route,
            recall_target=p.answer if p.recallable else None,
            answer_message_id=p.answer,
            self_id=p.bot_id,
            trigger_message_id=self.incoming.message_id,
            invocation_id=invocation_id,
            request_text=ctx.request_text or ctx.trigger.text,
            quoted_text=about.text if about is not None and not about.is_self else "",
            notes=self.exec.notes,
            sandbox=self._sandbox,
            workspace_rules=workspace_rules,
            ops=ops,
            speaker_role=self.role,
            chat_since=p.since,
        )

    async def _keep_session(
        self, invocation_id: UUID, setup: sessions.Setup, nonce: str, messages: list[ModelMessage], handles: Handles
    ) -> None:
        """Keep the conversation, so that a reply to this answer goes on from it."""
        if self.group_id is None or not self.settings.privacy.capture_llm_content:
            return
        try:
            seen = await find_by_qq_id(self.group_id, self.incoming.message_id)
        except Exception:
            LOGGER.exception("trigger lookup failed")
            seen = None
        await sessions.save(invocation_id, setup, messages, handles, nonce, seen.id if seen else None)
