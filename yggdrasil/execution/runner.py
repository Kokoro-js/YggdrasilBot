"""Compositional agent run executor with explicit ports (``RunPorts``).

Every run kind (chat/tldr, job report, ops) composes a :class:`RunExecutor` instead of inheriting a monolithic base
class. Ports default to production implementations and can be injected directly in tests without monkeypatching.
"""

import asyncio
import contextlib
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Any, Literal
from uuid import UUID

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, UserContent
from pydantic_ai.run import AgentRunResult
from pydantic_ai.usage import RunUsage, UsageLimits

from yggdrasil.agent import bridge
from yggdrasil.agent.deps import Deps
from yggdrasil.core.log import LOGGER
from yggdrasil.core.metrics import INVOCATION_ACK_LATENCY, INVOCATION_DURATION, INVOCATIONS
from yggdrasil.core.telemetry import TRACER, current_trace_id
from yggdrasil.delivery.notify import notify_admins
from yggdrasil.delivery.send import react
from yggdrasil.execution import recalls, record
from yggdrasil.llm.errors import describe
from yggdrasil.llm.registry import ResolvedModel
from yggdrasil.llm.streaming import RUN_STATS, RunStats, drain_events
from yggdrasil.media import keep_context_images
from yggdrasil.moderation.guard import Verdict, moderate
from yggdrasil.qq.client import QQ
from yggdrasil.settings import Settings
from yggdrasil.transcript import store as transcripts
from yggdrasil.transcript.capture import TranscriptRecorder
from yggdrasil.transcript.notes import TraceNotes


async def _noop_tokens(_group_id: int | None, _tokens: int) -> None:
    return None


@dataclass(frozen=True)
class RunPorts:
    """Explicit I/O seams for :class:`RunExecutor`. Pass fakes in tests instead of monkeypatching module globals."""

    moderate: Callable[..., Awaitable[Verdict]] = moderate
    react: Callable[..., Awaitable[None]] = react
    start_row: Callable[..., Awaitable[UUID]] = record.start_row
    progress_row: Callable[..., Awaitable[None]] = record.progress_row
    finish_row: Callable[..., Awaitable[None]] = record.finish_row
    save_verdict: Callable[..., Awaitable[None]] = record.save_verdict
    save_transcript: Callable[..., Awaitable[None]] = transcripts.save_invocation
    keep_images: Callable[..., Awaitable[None]] = keep_context_images
    add_tokens: Callable[[int | None, int], Awaitable[None]] = _noop_tokens
    close_bridge: Callable[[Deps], Awaitable[None]] = bridge.close_run
    notify_admins: Callable[[QQ, str], Awaitable[None]] = notify_admins
    live_interval_s: float = 2.0


@dataclass(slots=True)
class RunSpec[R]:
    """Everything needed to run one agent invocation."""

    agent: Agent[Deps, R]
    prompt: str | list[UserContent]
    deps: Deps
    model: ResolvedModel
    limits: UsageLimits
    mod_text: str | None = None  # None skips input moderation (e.g. superuser ops)
    history: list[ModelMessage] | None = None
    workspace: Any = None  # optional sandbox backend


@dataclass(slots=True)
class RunOutcome[R]:
    kind: Literal["ok", "recalled", "blocked_input"]
    input_verdict: Verdict
    result: AgentRunResult[R] | None = None


def _cancelling() -> bool:
    """Whether the running task itself is being cancelled."""
    task = asyncio.current_task()
    return task is not None and task.cancelling() > 0


class RunExecutor:
    """Shared lifecycle machinery composed by chat/tldr, job report, and ops runs."""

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
        on_account: Callable[[str, RunUsage, Deps, RunStats], None] | None = None,
        billable_tokens: Callable[[], int] | None = None,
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
        self._on_account = on_account
        self._billable_tokens = billable_tokens

        self.started = time.perf_counter()
        self.meta = record.Meta()
        self.invocation_id: UUID | None = None
        self.ack_kind: str | None = None
        self._finished = False
        self.recorder = TranscriptRecorder()
        self.notes = TraceNotes(full=settings.privacy.capture_llm_content)
        self._live = transcripts.LiveWriter(self._write_live, interval=self.ports.live_interval_s)
        self.recorder.on_change = self._live.poke
        self._spending: tuple[str, RunUsage, Deps] | None = None
        self.watch = watch or recalls.Watch()
        self._slow: asyncio.Task[None] | None = None

    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    async def run(
        self,
        body: Callable[[], Awaitable[str]],
        *,
        on_error: Callable[[Exception], Awaitable[None]],
        on_cleanup: Callable[[], Awaitable[None]] | None = None,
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
                if not self._finished:
                    await self.finish(status, error)
                if on_cleanup is not None:
                    with contextlib.suppress(Exception):
                        await on_cleanup()
                if self.invocation_id is not None and (self.recorder.history or self.recorder.tools):
                    with contextlib.suppress(Exception):
                        await self.ports.keep_images(self.qq, self.group_id, self.user_id, self.notes)
                    await self.ports.save_transcript(self.invocation_id, self.recorder, self.notes, self.group_id)
        return status

    async def execute[R](self, spec: RunSpec[R]) -> RunOutcome[R]:
        """Run ``spec.agent`` next to optional input moderation, honouring trigger recalls."""
        skipped = Verdict("input", "Skipped", 0.0)
        if self.watch.recalled:
            await self.recalled()
            return RunOutcome("recalled", skipped)
        deps, model = spec.deps, spec.model
        run_usage = RunUsage()
        run_stats = RunStats()
        stats_token = RUN_STATS.set(run_stats)
        self._spending = (model.label, run_usage, deps)
        agent_task = asyncio.create_task(
            spec.agent.run(
                spec.prompt,
                message_history=spec.history,
                deps=deps,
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
            return await self.ports.moderate("input", spec.mod_text, group_id=self.group_id)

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
            if not self.watch.recalled or _cancelling():
                raise
        finally:
            for t in (agent_task, input_task):
                if not t.done():
                    t.cancel()
            self.stop_slow()
            self._spending = None
            self.account(model.label, run_usage, deps, run_stats)
            await self.ports.close_bridge(deps)

        if self.watch.recalled:
            await self.recalled()
            return RunOutcome("recalled", v_in)

        if blocked is not None:
            await self.status_react(self.settings.interaction.review_emoji)
            if self.settings.moderation.notify_admins_on_input_block and spec.mod_text is not None:
                cats = ",".join(blocked.categories)
                await self.ports.notify_admins(
                    self.qq, f"输入被拦截（{blocked.verdict} {blocked.score:.2f} {cats}）\n{spec.mod_text[:500]}"
                )
            await self.finish("blocked_input", None, input_verdict=blocked.as_dict())
            return RunOutcome("blocked_input", blocked)

        return RunOutcome("ok", v_in, result)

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
        return self.invocation_id

    async def save_verdict(self, v: Verdict) -> None:
        if v.verdict == "Skipped" or self.invocation_id is None:
            return
        await self.ports.save_verdict(self.invocation_id, v)

    async def finish(self, status: str, error: str | None, **extra: object) -> None:
        """Persist the invocation outcome first, then record daily token usage best-effort (M3)."""
        self._finished = True
        self.meta.total_s = self.elapsed()
        if self.invocation_id is not None:
            await self.ports.finish_row(self.invocation_id, status, error, self.meta, self.ack_kind, **extra)
        tokens = (
            self._billable_tokens()
            if self._billable_tokens is not None
            else (self.meta.tokens_in + self.meta.tokens_out)
        )
        if tokens > 0:
            try:
                await self.ports.add_tokens(self.group_id, tokens)
            except Exception:
                LOGGER.warning("token billing failed after finishing invocation {}", self.invocation_id)

    async def recalled(self, **extra: object) -> str:
        """The trigger message was recalled before the answer went out: stop, send nothing."""
        LOGGER.info("{} trigger {} recalled; run stopped", self.handler, self.trigger_message_id)
        await self.finish("cancelled", "原消息已撤回", **extra)
        return "cancelled"

    @staticmethod
    def tally(meta: record.Meta, model_label: str, usage: RunUsage, deps: Deps) -> None:
        """Add what an agent run has spent so far to ``meta``."""
        meta.models.append(model_label)
        meta.tokens_in += usage.input_tokens
        meta.tokens_out += usage.output_tokens
        meta.tokens_cached += usage.cache_read_tokens
        for label, tin, tout in deps.vision_tokens:
            meta.models.append(label)
            meta.tokens_in += tin
            meta.tokens_out += tout
        meta.tools = dict(deps.tool_counts)
        meta.tool_seconds = dict(deps.tool_seconds)

    def account(self, model_label: str, usage: RunUsage, deps: Deps, stats: RunStats) -> None:
        """Record spending on ``meta`` (also for failed or cancelled runs). ``MeteredModel`` records LLM metrics."""
        # M25: prefer the actual serving model label(s) from MeteredModel (reflecting any fallback) when available.
        self.tally(self.meta, model_label, usage, deps)
        if stats.labels:
            self.meta.models = [m for m in self.meta.models if m != model_label]
            self.meta.models = [*stats.labels, *self.meta.models]
        self.meta.slow_tools = frozenset(self.settings.tools.slow_tools)
        self.meta.model_names = stats.models
        self.meta.ttft_s = stats.ttft
        self.meta.tokens_per_s = stats.tokens_per_s
        if self._on_account is not None:
            self._on_account(model_label, usage, deps, stats)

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

    async def _mark_slow(self) -> None:
        await asyncio.sleep(self.settings.interaction.slow_after_s)
        with contextlib.suppress(Exception):
            await self.status_react(self.settings.interaction.slow_emoji)

    def stop_slow(self) -> None:
        if self._slow is not None:
            self._slow.cancel()
            self._slow = None
