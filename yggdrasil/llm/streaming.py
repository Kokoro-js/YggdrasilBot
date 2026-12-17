"""Streamed model requests: per-request TTFT and generation speed, the limits on a stream that says nothing, and
the shared event handler.

Every ``agent.run`` passes ``event_stream_handler=drain_events`` so pydantic-ai streams each model
request; the time between chunks is what tells first-token latency apart from generation speed.
A caller that wants the numbers for its own run (the reply metadata) sets ``RUN_STATS`` first.
"""

import asyncio
import time
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator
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
    ThinkingPart,
)
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage

from yggdrasil.core.metrics import LLM_OUTPUT_SPEED, LLM_REQUESTS, LLM_TOKENS, LLM_TTFT

# A stream that says nothing is cut (owner, 2026-12-09): a request went out, the gateway answered 200, and nothing
# came for minutes while the run sat there; the HTTP read timeout never fires on a stream that keeps its
# connection alive. Before the first event the route's next model takes over; later the request fails.
FIRST_EVENT_S = 30.0  # from sending the request to the first event of the answer (thinking counts)
IDLE_S = 60.0  # between two events of an answer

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


async def _alive(
    first: list[ModelResponseStreamEvent], events: AsyncIterator[ModelResponseStreamEvent], model: str
) -> AsyncIterator[ModelResponseStreamEvent]:
    """``first`` (the event already taken), then the rest of ``events``; ends the request when ``IDLE_S`` pass
    without one."""
    for event in first:
        yield event
    while True:
        try:
            event = await asyncio.wait_for(anext(events), IDLE_S)
        except StopAsyncIteration:
            return
        except TimeoutError:
            raise ModelAPIError(model, f"流式输出中途停了 {IDLE_S:g} 秒，已中断") from None
        yield event


class MeteredModel(WrapperModel):
    """Records ``ygg.llm.requests``, ``ygg.llm.tokens``, ``ygg.llm.ttft`` and ``ygg.llm.output_speed`` under the
    actual serving model label (primary or fallback, M25), and cuts a stream that says nothing."""

    def __init__(self, wrapped: Model, *, task: str, label: str, display: str) -> None:
        super().__init__(wrapped)
        self._label = label
        self._attrs = {"task": task, "model": label}
        self._display = display

    def _record_usage(self, usage: RequestUsage) -> None:
        LLM_REQUESTS.add(1, self._attrs)
        LLM_TOKENS.add(usage.input_tokens or 0, {**self._attrs, "direction": "input"})
        LLM_TOKENS.add(usage.output_tokens or 0, {**self._attrs, "direction": "output"})
        if usage.cache_read_tokens:
            LLM_TOKENS.add(usage.cache_read_tokens, {**self._attrs, "direction": "cached"})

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
            # What the agent iterates from here on: the same events, watched for silence.
            response._event_iterator = _alive(first, events, self.model_name)  # pyright: ignore[reportPrivateUsage]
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
