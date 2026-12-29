from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponsePart,
    ModelResponseStreamEvent,
    TextPart,
    ThinkingPart,
)
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage

from yggdrasil.core.runtime import ProviderInfo
from yggdrasil.llm.catalog import ModelCaps
from yggdrasil.llm.registry import display_name
from yggdrasil.llm.streaming import RUN_STATS, MeteredModel, RequestStat, RunStats


def _provider(caps: dict[str, ModelCaps]) -> ProviderInfo:
    return ProviderInfo(1, "kami", "https://kami.example/v1", None, {}, True, (), caps=caps)


def test_display_name_shows_catalog_match_without_provider_or_gateway_prefix():
    caps = ModelCaps(catalog_id="anthropic/claude-sonnet-5-5", vision=True, pdf=True, tools=True, reasoning=True)
    p = _provider({"cvp/claude-sonnet-5-5": caps})
    assert display_name(p, "cvp/claude-sonnet-5-5") == "Anthropic/claude-sonnet-5-5"
    assert display_name(p, "cvp/some-unlisted-model") == "some-unlisted-model"


def test_display_name_of_upstream_caps_drops_the_source_marker():
    caps = ModelCaps(catalog_id="upstream:openai/gpt-x", vision=True, pdf=True, tools=True, reasoning=True)
    bare = ModelCaps(catalog_id="upstream:house-model", vision=False, pdf=False, tools=True, reasoning=False)
    p = _provider({"openai/gpt-x": caps, "house-model": bare})
    assert display_name(p, "openai/gpt-x") == "OpenAI/gpt-x"
    assert display_name(p, "house-model") == "house-model"


def test_run_speed_skips_short_and_burst_delivered_requests():
    stats = RunStats(
        [
            RequestStat("m", ttft=0.8, generating=2.0, tokens=300),
            RequestStat("m", ttft=0.5, generating=0.3, tokens=8),  # tool call: too few tokens
            RequestStat("m", ttft=2.2, generating=0.01, tokens=200),  # proxy flushed it in one burst
        ]
    )
    assert stats.ttft == 0.8
    assert stats.tokens_per_s == 150


@dataclass
class _FakeStream(StreamedResponse):
    parts_to_emit: list[ModelResponsePart] = field(default_factory=list)
    reported_usage: RequestUsage = field(default_factory=RequestUsage)
    _clock: list[float] = field(default_factory=list)

    @property
    def model_name(self) -> str:
        return "fake-model"

    @property
    def provider_name(self) -> str:
        return "fake"

    @property
    def provider_url(self) -> str:
        return "https://fake.example"

    @property
    def timestamp(self) -> datetime:
        return datetime.now(UTC)

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        self._usage = self.reported_usage
        for i, part in enumerate(self.parts_to_emit):
            if isinstance(part, ThinkingPart):
                for ev in self._parts_manager.handle_thinking_delta(
                    vendor_part_id=f"t{i}", content=part.content, signature=part.signature
                ):
                    yield ev
            elif isinstance(part, TextPart):
                for ev in self._parts_manager.handle_text_delta(vendor_part_id=f"x{i}", content=part.content):
                    yield ev


class _FakeModel(Model):
    def __init__(self, parts: list[ModelResponsePart], usage: RequestUsage) -> None:
        super().__init__()
        self._parts = parts
        self._usage = usage

    @property
    def model_name(self) -> str:
        return "fake-model"

    @property
    def system(self) -> str:
        return "fake"

    async def request(self, messages, model_settings, model_request_parameters):  # type: ignore[override]
        raise NotImplementedError

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context=None,
    ) -> AsyncGenerator[StreamedResponse]:
        yield _FakeStream(
            model_request_parameters=model_request_parameters,
            parts_to_emit=self._parts,
            reported_usage=self._usage,
        )


@pytest.mark.parametrize(
    ("parts", "expected_tokens"),
    [
        # Hidden reasoning (OpenAI Chat Completions / Gemini OpenAI-compat): thinking time was in ttft.
        ([TextPart(content="hello")], 100),
        # Signature-only encrypted reasoning (OpenAI Responses without summary): no thinking text streamed.
        ([ThinkingPart(content="", signature="enc"), TextPart(content="hello")], 100),
        # Streamed thinking (Anthropic / DeepSeek / OpenAI Responses with summary): generating includes thinking.
        ([ThinkingPart(content="let me think"), TextPart(content="hello")], 1600),
    ],
)
async def test_metered_model_excludes_unstreamed_reasoning_tokens_from_speed(
    monkeypatch: pytest.MonkeyPatch, parts: list[ModelResponsePart], expected_tokens: int
) -> None:
    # started=0.0, first_chunk=10.0 (ttft=10.0), finished=11.0 (generating=1.0).
    ticks = iter([0.0, 10.0, 11.0])
    monkeypatch.setattr("time.perf_counter", lambda: next(ticks))

    usage = RequestUsage(input_tokens=50, output_tokens=1600, output_reasoning_tokens=1500)
    metered = MeteredModel(_FakeModel(parts, usage), task="chat", label="gw/m", display="m")
    stats = RunStats()
    token = RUN_STATS.set(stats)
    try:
        async with metered.request_stream([], None, ModelRequestParameters()) as stream:
            async for _ in stream:
                pass
    finally:
        RUN_STATS.reset(token)

    assert len(stats.requests) == 1
    assert stats.requests[0].tokens == expected_tokens
    assert stats.tokens_per_s == pytest.approx(expected_tokens)
