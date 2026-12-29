"""Streamed model requests: per-request TTFT and generation speed, the limits on a stream that says nothing, and
the shared event handler.

Every ``agent.run`` passes ``event_stream_handler=drain_events`` so pydantic-ai streams each model
request; the time between chunks is what tells first-token latency apart from generation speed.
A caller that wants the numbers for its own run (the reply metadata) sets ``RUN_STATS`` first.
"""

import asyncio
import time
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.messages import (
    AgentStreamEvent,
    ModelMessage,
    ModelResponse,
    ModelResponseStreamEvent,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
)
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage

from yggdrasil.core.log import LOGGER
from yggdrasil.core.metrics import LLM_OUTPUT_SPEED, LLM_REQUESTS, LLM_TOKENS, LLM_TTFT

# A stream that says nothing is cut (owner, 2026-12-09): a request went out, the gateway answered 200, and nothing
# came for minutes while the run sat there; the HTTP read timeout never fires on a stream that keeps its
# connection alive. Before the first event the route's next model takes over; later the request fails.
FIRST_EVENT_S = 30.0  # from sending the request to the first event of the answer (thinking counts)
IDLE_S = 60.0  # between two events of an answer
# So is an answer that does not end (owner, 2026-12-19): one chat request wrote filler for 13 minutes, up to the
# model's 128,000 output tokens, while the asker waited; a stream that keeps talking passes both limits above.
TOTAL_S = 180.0  # from sending the request to the end of its answer
# And an answer that turns into invisible characters ends where it is (owner, 2026-12-21): three chat answers in a
# month were zero-width characters only (10,000 to 88,000 of them) up to the output limit, 134 s at the 16,000-token
# cap. What is left is no valid answer, so the agent asks the model again at once. The longest such run in a normal
# answer that month was 25.
INVISIBLE_RUN = 200
_INVISIBLE = frozenset("\u200b\u200c\u200d\u2060\ufeff")

# Short outputs (a tool call, a one-word reply) end before the speed means anything, and a response a
# proxy delivers in one burst after the first chunk would read as thousands of tokens per second.
_MIN_SPEED_TOKENS = 16
_MIN_SPEED_SECONDS = 0.25


@dataclass(slots=True)
class RequestStat:
    model: str  # display name, no provider
    ttft: float
    generating: float
    tokens: int
    label: str = ""  # provider/model label of the model that actually served this request

    @property
    def measurable(self) -> bool:
        return self.tokens >= _MIN_SPEED_TOKENS and self.generating >= _MIN_SPEED_SECONDS


@dataclass
class RunStats:
    """Streamed requests of one run, sub-agents (vision) included."""

    requests: list[RequestStat] = field(default_factory=list)

    @property
    def models(self) -> list[str]:
        return list(dict.fromkeys(r.model for r in self.requests))

    @property
    def labels(self) -> list[str]:
        return list(dict.fromkeys(r.label for r in self.requests if r.label))

    @property
    def ttft(self) -> float | None:
        return self.requests[0].ttft if self.requests else None

    @property
    def tokens_per_s(self) -> float | None:
        timed = [r for r in self.requests if r.measurable]
        seconds = sum(r.generating for r in timed)
        return sum(r.tokens for r in timed) / seconds if seconds else None


RUN_STATS: ContextVar[RunStats | None] = ContextVar("ygg_run_stats", default=None)


async def drain_events(_ctx: RunContext[Any], events: AsyncIterable[AgentStreamEvent]) -> None:
    async for _ in events:
        pass


def _has_streamed_thinking(response: StreamedResponse) -> bool:
    """Whether the stream emitted visible thinking text/raw CoT (not merely an end-of-reasoning signature)."""
    for part in response.get().parts:
        if isinstance(part, ThinkingPart) and (
            part.content or (part.provider_details and part.provider_details.get("raw_content"))
        ):
            return True
    return False


@dataclass(slots=True)
class InFlight:
    """One model request as its sender follows it (set ``IN_FLIGHT`` around the request): told of every event of
    the answer, able to read the answer as far as it has come, and told why it was ended early."""

    on_event: Callable[[], None]
    response: StreamedResponse | None = None
    cut: str | None = None


IN_FLIGHT: ContextVar[InFlight | None] = ContextVar("ygg_in_flight", default=None)


def _written(event: ModelResponseStreamEvent) -> str:
    """The text or thinking ``event`` adds to the answer."""
    if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart | ThinkingPart):
        return event.part.content
    if isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta | ThinkingPartDelta):
        return event.delta.content_delta or ""
    return ""


def _invisible_run(run: int, text: str) -> int:
    """How many invisible characters in a row the answer ends with once ``text`` follows ``run`` of them; stops
    counting at ``INVISIBLE_RUN``."""
    for ch in text:
        run = run + 1 if ch in _INVISIBLE else 0
        if run >= INVISIBLE_RUN:
            break
    return run


async def _alive(
    first: list[ModelResponseStreamEvent],
    events: AsyncIterator[ModelResponseStreamEvent],
    model: str,
    deadline: float,
    watch: InFlight | None,
) -> AsyncIterator[ModelResponseStreamEvent]:
    """``first`` (the event already taken), then the rest of ``events``, telling ``watch`` of each. Ends the request
    when ``IDLE_S`` pass without one, or at ``deadline`` (loop time) when the answer is still going; ends the answer
    where it is once it runs into ``INVISIBLE_RUN`` invisible characters."""
    loop = asyncio.get_running_loop()
    taken = iter(first)
    invisible = 0
    while True:
        event = next(taken, None)
        if event is None:
            left = deadline - loop.time()
            try:
                if left <= 0:
                    raise TimeoutError
                event = await asyncio.wait_for(anext(events), min(IDLE_S, left))
            except StopAsyncIteration:
                return
            except TimeoutError:
                if left > IDLE_S:
                    raise ModelAPIError(model, f"流式输出中途停了 {IDLE_S:g} 秒，已中断") from None
                raise ModelAPIError(model, f"单次请求 {TOTAL_S:g} 秒还没有写完，已中断") from None
        invisible = _invisible_run(invisible, _written(event))
        if invisible >= INVISIBLE_RUN:
            LOGGER.warning("{}: the answer ran into {} invisible characters, ended there", model, INVISIBLE_RUN)
            if watch is not None:
                watch.cut = f"回答里连续出现 {INVISIBLE_RUN} 个不可见字符，已在这里截断"
            if isinstance(events, AsyncGenerator):
                await events.aclose()
            return
        if watch is not None:
            watch.on_event()
        yield event


def record_usage(task: str, model: str, *, input_tokens: int, output_tokens: int, cached: int = 0) -> None:
    attrs = {"task": task, "model": model}
    LLM_REQUESTS.add(1, attrs)
    LLM_TOKENS.add(input_tokens, {**attrs, "direction": "input"})
    LLM_TOKENS.add(output_tokens, {**attrs, "direction": "output"})
    if cached:
        LLM_TOKENS.add(cached, {**attrs, "direction": "cached"})


class MeteredModel(WrapperModel):
    """Records ``ygg.llm.requests``, ``ygg.llm.tokens``, ``ygg.llm.ttft`` and ``ygg.llm.output_speed`` under the
    actual serving model label (primary or fallback, M25), and cuts a stream that says nothing."""

    def __init__(self, wrapped: Model, *, task: str, label: str, display: str) -> None:
        super().__init__(wrapped)
        self._label = label
        self._attrs = {"task": task, "model": label}
        self._display = display

    def _record_usage(self, usage: RequestUsage) -> None:
        record_usage(
            self._attrs["task"],
            self._label,
            input_tokens=usage.input_tokens or 0,
            output_tokens=usage.output_tokens or 0,
            cached=usage.cache_read_tokens,
        )

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        response = await self.wrapped.request(messages, model_settings, model_request_parameters)
        self._record_usage(response.usage)
        return response

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        started = time.perf_counter()
        deadline = asyncio.get_running_loop().time() + TOTAL_S
        watch = IN_FLIGHT.get()
        async with AsyncExitStack() as stack:
            # The first event is waited for here, before the response is handed on: an error while the stream
            # opens is the only one a FallbackModel answers by trying its next model.
            first: list[ModelResponseStreamEvent] = []
            try:
                async with asyncio.timeout(FIRST_EVENT_S):
                    response = await stack.enter_async_context(
                        self.wrapped.request_stream(messages, model_settings, model_request_parameters, run_context)
                    )
                    events = aiter(response)
                    try:
                        first.append(await anext(events))
                    except StopAsyncIteration:
                        pass
            except TimeoutError:
                raise ModelAPIError(self.model_name, f"{FIRST_EVENT_S:g} 秒内没有开始输出，已中断") from None
            if watch is not None:
                watch.response = response
            # What the agent iterates from here on: the same events, watched for silence, for the deadline and
            # for filler.
            response._event_iterator = _alive(first, events, self.model_name, deadline, watch)  # pyright: ignore[reportPrivateUsage]
            yield response
        # The agent exits this context only after it has consumed the whole stream.
        self._record_usage(response.usage)
        ttft = response.time_to_first_chunk(started)
        if ttft is None:
            return
        usage = response.usage
        tokens = usage.output_tokens or 0
        reasoning = usage.output_reasoning_tokens or usage.details.get("reasoning_tokens", 0)
        if reasoning and not _has_streamed_thinking(response):
            # When reasoning is not streamed (OpenAI Chat Completions, OpenAI Responses without summaries,
            # Gemini OpenAI-compat), thinking latency lands in ttft and generating only spans visible output.
            tokens = max(0, tokens - reasoning)
        stat = RequestStat(self._display, ttft, time.perf_counter() - started - ttft, tokens, label=self._label)
        LLM_TTFT.record(ttft, self._attrs)
        if stat.measurable:
            LLM_OUTPUT_SPEED.record(stat.tokens / stat.generating, self._attrs)
        if (stats := RUN_STATS.get()) is not None:
            stats.requests.append(stat)
