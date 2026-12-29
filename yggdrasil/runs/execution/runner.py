"""One agent run, whatever kind it is (chat / tldr, job report, ops): its row, live transcript, reactions, input filter
and moderation, stopping and accounting. What it touches outside comes in as ``RunPorts``; tests pass fakes there."""

import asyncio
import contextlib
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, UserContent
from pydantic_ai.run import AgentRunResult
from pydantic_ai.usage import RunUsage, UsageLimits

from yggdrasil.core.log import LOGGER
from yggdrasil.core.metrics import INVOCATION_ACK_LATENCY, INVOCATION_DURATION, INVOCATIONS
from yggdrasil.core.settings import Settings
from yggdrasil.core.telemetry import TRACER, current_trace_id
from yggdrasil.domain.delivery.notify import notify_admins
from yggdrasil.domain.delivery.send import react, send_reply_text
from yggdrasil.domain.media import keep_context_images
from yggdrasil.domain.moderation.filter import Hit, first_hit
from yggdrasil.domain.moderation.guard import Verdict, moderate
from yggdrasil.domain.transcript import store as transcripts
from yggdrasil.domain.transcript.capture import TranscriptRecorder
from yggdrasil.domain.transcript.notes import TraceNotes
from yggdrasil.llm.errors import describe
from yggdrasil.llm.registry import ResolvedModel, chat_model
from yggdrasil.llm.streaming import RUN_STATS, RunStats, drain_events
from yggdrasil.qq.client import QQ
from yggdrasil.runs.execution import recalls, record, tokens

if TYPE_CHECKING:
    from yggdrasil.sandbox import Session


@dataclass(frozen=True)
class RunPorts:
    """What a run does outside itself, by default the real thing."""

    model: Callable[..., ResolvedModel] = chat_model
    moderate: Callable[..., Awaitable[Verdict]] = moderate
    react: Callable[..., Awaitable[None]] = react
    say: Callable[..., Awaitable[int]] = send_reply_text
    start_row: Callable[..., Awaitable[UUID]] = record.start_row
    progress_row: Callable[..., Awaitable[None]] = record.progress_row
    finish_row: Callable[..., Awaitable[None]] = record.finish_row
    save_verdict: Callable[..., Awaitable[None]] = record.save_verdict
    save_transcript: Callable[..., Awaitable[None]] = transcripts.save_invocation
    keep_images: Callable[..., Awaitable[None]] = keep_context_images
    add_tokens: Callable[[int | None, int], Awaitable[None]] = tokens.add
    notify_admins: Callable[[QQ, str], Awaitable[None]] = notify_admins
    live_interval_s: float = 2.0


@dataclass(slots=True)
class RunSpec[D, R]:
    """Everything needed to run one agent invocation."""

    agent: Agent[D, R]
    prompt: str | list[UserContent]
    deps: D
    model: ResolvedModel
    limits: UsageLimits
    mod_text: str | None = None  # None skips input moderation (e.g. superuser ops)
    filter_text: str = ""  # what the input filter reads: the asker's words and the message they quote; "" skips it
    history: list[ModelMessage] | None = None
    workspace: Any = None  # optional sandbox backend
    on_end: Callable[[], Awaitable[None]] | None = None  # as soon as the agent stopped, however it did


@dataclass(slots=True)
class RunOutcome[R]:
    status: Literal["ok", "cancelled", "blocked_input"]  # recorded already, unless ok
    input_verdict: Verdict
    result: AgentRunResult[R] | None = None  # set when ok


def _cancelling() -> bool:
    """Whether the running task itself is being cancelled."""
    task = asyncio.current_task()
    return task is not None and task.cancelling() > 0


_running: dict[UUID, "RunExecutor"] = {}  # the runs of this process that have an invocation row, until they end


def stop(invocation_id: UUID, why: str, notice: str | None = None) -> bool:
    """Tell the run of ``invocation_id`` to stop, as a recall of its trigger does: what it is doing is cancelled and
    no answer goes out (one already on its way still does); ``notice`` goes to the asker instead. False: no such run
    in this process."""
    executor = _running.get(invocation_id)
    if executor is None:
        return False
    executor.watch.mark(why, notice)
    return True


class RunExecutor:
    """The lifecycle of one run. ``billed``: what it spends counts against the group's daily token budget."""

    def __init__(
        self,
        qq: QQ,
        handler: str,
        settings: Settings,
        group_id: int | None,
        *,
        user_id: int,
        trigger_message_id: int,
        record_handler: str | None = None,
        rule_id: int | None = None,
        watch: recalls.Watch | None = None,
        ports: RunPorts | None = None,
        billed: bool = True,
    ) -> None:
        self.qq = qq
        self.handler = handler
        self.record_handler = record_handler or handler
        self.settings = settings
        self.group_id = group_id
        self.user_id = user_id
        self.trigger_message_id = trigger_message_id
        self.rule_id = rule_id
        self.ports = ports or RunPorts()
        self._billed = billed

        self.started = time.perf_counter()
        self.meta = record.Meta()
        self.invocation_id: UUID | None = None
        self.ack_kind: str | None = None
        self._finished = False
        self.recorder = TranscriptRecorder()
        self.notes = TraceNotes(full=settings.privacy.capture_llm_content)
        self._live = transcripts.LiveWriter(self._write_live, interval=self.ports.live_interval_s)
        self.recorder.on_change = self._live.poke
        self.spend = record.Spend()
        self._spending: tuple[str, RunUsage] | None = None
        self.watch = watch or recalls.Watch()
        self.sandbox: Session | None = None  # the run's workspace session, closed when the run ends
        self._slow: asyncio.Task[None] | None = None

    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    async def run(
        self,
        body: Callable[[], Awaitable[str]],
        *,
        on_error: Callable[[Exception], Awaitable[object]],
        react_received: bool = True,
        slow_timer: bool = True,
    ) -> str:
        """Execute ``body`` inside the standard trace span, reactions, live transcript, metrics and cleanup."""
        attrs = {
            "ygg.handler": self.record_handler,
            "ygg.group_id": self.group_id or 0,
            "ygg.rule_id": self.rule_id or 0,
        }
        with TRACER.start_as_current_span(
            f"ygg.invocation {self.record_handler}", kind=trace.SpanKind.SERVER, attributes=attrs
        ) as span:
            self.meta.trace_id = current_trace_id()
            status, error = "failed", None
            try:
                if react_received and await self.status_react(self.settings.interaction.received_emoji):
                    self.mark_ack("react")
                if slow_timer:
                    self._slow = asyncio.create_task(self._mark_slow())
                status = await body()
            except Exception as e:
                error = describe(e)[:1000]
                LOGGER.exception("invocation {} failed", self.record_handler)
                span.record_exception(e)
                span.set_status(Status(StatusCode.ERROR, error[:200]))
                await on_error(e)
            finally:
                self.stop_slow()
                await self._live.stop()
                span.set_attribute("ygg.status", status)
                self.meta.total_s = self.elapsed()
                INVOCATIONS.add(1, {"handler": self.record_handler, "outcome": status})
                INVOCATION_DURATION.record(self.meta.total_s, {"handler": self.record_handler})
                if self.invocation_id is not None:
                    _running.pop(self.invocation_id, None)
                if not self._finished:
                    await self.finish(status, error)
                if self.sandbox is not None:
                    with contextlib.suppress(Exception):
                        await self.sandbox.close()
                if self.invocation_id is not None and (self.recorder.history or self.recorder.tools):
                    with contextlib.suppress(Exception):
                        await self.ports.keep_images(self.qq, self.group_id, self.user_id, self.notes)
                    await self.ports.save_transcript(self.invocation_id, self.recorder, self.notes, self.group_id)
        return status

    async def execute[D, R](self, spec: RunSpec[D, R]) -> RunOutcome[R]:
        """Run ``spec.agent`` next to optional input moderation, honouring a stop (recall of the trigger, console).
        Nothing is sent to any model when the input filter matches."""
        skipped = Verdict("input", "Skipped", 0.0)
        if self.watch.stopped:
            await self.stopped()
            return RunOutcome("cancelled", skipped)
        if hit := first_hit(self.settings.input_filter, spec.filter_text):
            return RunOutcome("blocked_input", await self._refuse(hit))
        model = spec.model
        run_usage = RunUsage()
        run_stats = RunStats()
        stats_token = RUN_STATS.set(run_stats)
        self._spending = (model.label, run_usage)
        agent_task = asyncio.create_task(
            spec.agent.run(
                spec.prompt,
                message_history=spec.history,
                deps=spec.deps,
                model_settings=model.settings,
                usage_limits=spec.limits,
                usage=run_usage,
                event_stream_handler=drain_events,
                workspace=spec.workspace,
            )
        )
        RUN_STATS.reset(stats_token)

        async def _check_input() -> Verdict:
            if spec.mod_text is None:
                return skipped
            return await self.ports.moderate("input", spec.mod_text, policy=self.settings.moderation)

        input_task = asyncio.create_task(_check_input())
        self.watch.guard(agent_task)
        self.watch.guard(input_task)
        blocked: Verdict | None = None
        v_in = skipped
        result: AgentRunResult[R] | None = None
        try:
            v_in = await input_task
            await self.save_verdict(v_in)
            if v_in.action != "pass" and self.settings.moderation.input_action_on_hit == "drop":
                blocked = v_in
            else:
                result = await agent_task
        except asyncio.CancelledError:
            if not self.watch.stopped or _cancelling():
                raise
        finally:
            for t in (agent_task, input_task):
                if not t.done():
                    t.cancel()
            self.stop_slow()
            self._spending = None
            self.account(model.label, run_usage, run_stats)
            if spec.on_end is not None:
                await spec.on_end()

        if self.watch.stopped:
            await self.stopped()
            return RunOutcome("cancelled", v_in)

        if blocked is not None:
            await self.signal(self.settings.interaction.review_emoji, "这条消息没有通过审核，没有处理。")
            if self.settings.moderation.notify_admins_on_input_block and spec.mod_text is not None:
                cats = ",".join(blocked.categories)
                await self.ports.notify_admins(
                    self.qq, f"输入被拦截（{blocked.verdict} {blocked.score:.2f} {cats}）\n{spec.mod_text[:500]}"
                )
            await self.finish("blocked_input", None, input_verdict=blocked.as_dict())
            return RunOutcome("blocked_input", blocked)

        return RunOutcome("ok", v_in, result)

    async def _refuse(self, hit: Hit) -> Verdict:
        """Tell the asker the input filter refused the request; which pattern did, and where, is for the console."""
        verdict = Verdict("input", "Filtered", 1.0, [hit.pattern], "drop")
        await self.save_verdict(verdict)
        detail = self.settings.input_filter.detail.strip()
        await self._tell("这次请求触发了过滤，拒绝回答" + (f"：{detail}" if detail else "。"))
        where = f"命中的行：{hit.line.strip()[:200]}" if self.settings.privacy.capture_llm_content else None
        await self.finish("blocked_input", where, input_verdict=verdict.as_dict())
        return verdict

    # --- bookkeeping ---------------------------------------------------------
    async def start_row(self, request_text: str) -> UUID:
        self.invocation_id = await self.ports.start_row(
            group_id=self.group_id,
            user_id=self.user_id,
            handler=self.record_handler,
            trigger_message_id=self.trigger_message_id,
            request_text=request_text,
            trace_id=self.meta.trace_id,
        )
        _running[self.invocation_id] = self
        return self.invocation_id

    async def save_verdict(self, v: Verdict) -> None:
        if v.verdict == "Skipped" or self.invocation_id is None:
            return
        await self.ports.save_verdict(self.invocation_id, v)

    async def finish(self, status: str, error: str | None, **extra: object) -> str:
        """Record the outcome, then bill what was spent (best effort: the row must not depend on Redis); returns
        ``status``."""
        self._finished = True
        self.meta.total_s = self.elapsed()
        if self.invocation_id is not None:
            await self.ports.finish_row(self.invocation_id, status, error, self.meta, self.ack_kind, **extra)
        spent = self.meta.tokens_in + self.meta.tokens_out
        if self._billed and spent > 0:
            try:
                await self.ports.add_tokens(self.group_id, spent)
            except Exception:
                LOGGER.warning("token billing failed after finishing invocation {}", self.invocation_id)
        return status

    async def stopped(self, **extra: object) -> str:
        """The run was told to stop before the answer went out (its trigger was recalled, an admin stopped it): no
        answer, and the asker hears of it when there is something to tell."""
        LOGGER.info("{} run of trigger {} stopped: {}", self.handler, self.trigger_message_id, self.watch.stopped)
        if self.watch.notice:
            await self._tell(self.watch.notice)
        return await self.finish("cancelled", self.watch.stopped, **extra)

    def tally(self, meta: record.Meta, model_label: str, usage: RunUsage) -> None:
        """Add what an agent run has spent so far to ``meta``."""
        meta.models.append(model_label)
        meta.tokens_in += usage.input_tokens
        meta.tokens_out += usage.output_tokens
        meta.tokens_cached += usage.cache_read_tokens
        for label, tin, tout in self.spend.models:
            meta.models.append(label)
            meta.tokens_in += tin
            meta.tokens_out += tout
        meta.tools = dict(self.spend.calls)
        meta.tool_seconds = dict(self.spend.seconds)

    def account(self, model_label: str, usage: RunUsage, stats: RunStats) -> None:
        """Record spending on ``meta`` (also for failed or cancelled runs). ``MeteredModel`` records LLM metrics."""
        # M25: prefer the actual serving model label(s) from MeteredModel (reflecting any fallback) when available.
        self.tally(self.meta, model_label, usage)
        if stats.labels:
            self.meta.models = [m for m in self.meta.models if m != model_label]
            self.meta.models = [*stats.labels, *self.meta.models]
        self.meta.slow_tools = frozenset(self.settings.tools.slow_tools)
        self.meta.model_names = stats.models
        self.meta.ttft_s = stats.ttft
        self.meta.tokens_per_s = stats.tokens_per_s

    async def _write_live(self) -> None:
        if self.invocation_id is None:
            return
        await self.ports.save_transcript(self.invocation_id, self.recorder, self.notes, self.group_id, live=True)
        if self._spending is not None:
            meta = replace(self.meta, models=list(self.meta.models))
            self.tally(meta, *self._spending)
            await self.ports.progress_row(self.invocation_id, meta)

    # --- reactions & ack -----------------------------------------------------
    def mark_ack(self, kind: str) -> None:
        self.ack_kind = kind
        if self.meta.ack_s is None:
            self.meta.ack_s = self.elapsed()
            INVOCATION_ACK_LATENCY.record(self.meta.ack_s, {"handler": self.record_handler, "kind": kind})

    async def status_react(self, emoji: str) -> bool:
        if not emoji or self.group_id is None:
            return False
        await self.ports.react(self.qq, self.group_id, self.trigger_message_id, emoji)
        return True

    async def signal(self, emoji: str, words: str) -> None:
        """What came of a run that sends no answer: the reaction ``emoji`` on the request in a group; in a private
        chat, where QQ has no reactions and the run ended in nothing the asker could see, ``words``."""
        if self.group_id is not None:
            await self.status_react(emoji)
        else:
            await self._tell(words[:1500])

    async def say(self, words: str) -> int:
        """A line to the asker, quoting the request where replies do; its QQ message id."""
        return await self.ports.say(
            self.qq,
            group_id=self.group_id,
            user_id=self.user_id,
            trigger_message_id=self.trigger_message_id,
            quote=self.settings.interaction.quote_reply,
            text=words,
        )

    async def _tell(self, words: str) -> None:
        """:meth:`say`, never raising: the outcome is recorded either way."""
        try:
            await self.say(words)
        except Exception:
            LOGGER.exception("telling the asker the outcome failed")

    async def _mark_slow(self) -> None:
        await asyncio.sleep(self.settings.interaction.slow_after_s)
        with contextlib.suppress(Exception):
            await self.status_react(self.settings.interaction.slow_emoji)

    def stop_slow(self) -> None:
        if self._slow is not None:
            self._slow.cancel()
            self._slow = None
