import json
from typing import Any

import httpx2
import pytest
from openai import AsyncOpenAI
from pydantic_ai import Agent
from pydantic_ai.settings import ModelSettings

from yggdrasil.core.runtime import ProviderInfo
from yggdrasil.llm import registry
from yggdrasil.llm.catalog import ModelCaps


def _provider(
    base_url: str = "https://gw.example.com/v1",
    caps: dict[str, ModelCaps] | None = None,
    api_format: str = "openai",
) -> ProviderInfo:
    return ProviderInfo(1, "gw", base_url, "sk-test", {}, True, (), api_format=api_format, caps=caps or {})


@pytest.mark.parametrize(
    ("model", "base_url", "always_enabled"),
    [
        ("kimi-k2.5", "https://api.moonshot.cn/v1", False),
        ("moonshotai/kimi-k2-thinking", "https://openrouter.ai/api/v1", True),
        ("cvp/kimi-k2.5", "https://gw.example.com/v1", False),
    ],
)
def test_kimi_reasoning_profile_enables_reasoning_content_send_back(
    model: str, base_url: str, always_enabled: bool
) -> None:
    profile = registry._openai_profile(model, _provider(base_url), forced_tool_choice=False)  # pyright: ignore[reportPrivateUsage]
    assert profile.get("supports_thinking") is True
    assert profile.get("thinking_always_enabled") is always_enabled
    assert profile.get("openai_chat_thinking_field") == "reasoning_content"
    assert profile.get("openai_chat_send_back_thinking_parts") == "field"
    assert profile.get("supports_forced_tool_choice") is False


def test_kimi_alias_resolved_via_catalog_caps() -> None:
    caps = {
        "my-fast-kimi": ModelCaps(catalog_id="moonshotai/kimi-k2.5", vision=True, pdf=False, tools=True, reasoning=True)
    }
    profile = registry._openai_profile("my-fast-kimi", _provider(caps=caps), forced_tool_choice=False)  # pyright: ignore[reportPrivateUsage]
    assert profile.get("supports_thinking") is True
    assert profile.get("openai_chat_thinking_field") == "reasoning_content"
    assert profile.get("openai_chat_send_back_thinking_parts") == "field"


@pytest.mark.parametrize(
    ("model", "expect_thinking"),
    [
        ("deepseek-reasoner", True),
        ("deepseek/deepseek-r1", True),
        ("glm-5", True),
        ("z-ai/glm-4.7", True),
        ("qwen3-235b-a22b", True),
        ("qwq-32b", True),
        ("deepseek-chat", False),
    ],
)
def test_chinese_vendor_profiles_keep_reasoning_content_field(model: str, expect_thinking: bool) -> None:
    profile = registry._openai_profile(model, _provider(), forced_tool_choice=False)  # pyright: ignore[reportPrivateUsage]
    assert bool(profile.get("supports_thinking")) is expect_thinking
    assert profile.get("openai_chat_thinking_field") == "reasoning_content"
    assert profile.get("openai_chat_send_back_thinking_parts") == "field"
    assert profile.get("supports_forced_tool_choice") is False


def test_unknown_model_with_catalog_reasoning_cap_supports_thinking() -> None:
    caps = {
        "custom/my-reasoner": ModelCaps(
            catalog_id="upstream:custom/my-reasoner", vision=False, pdf=False, tools=True, reasoning=True
        )
    }
    profile = registry._openai_profile("custom/my-reasoner", _provider(caps=caps), forced_tool_choice=False)  # pyright: ignore[reportPrivateUsage]
    assert profile.get("supports_thinking") is True
    assert profile.get("openai_chat_thinking_field") == "reasoning_content"


def test_openai_native_reasoning_model_preserves_profile_without_forced_tool_choice() -> None:
    profile = registry._openai_profile("o3", _provider("https://api.openai.com/v1"), forced_tool_choice=False)  # pyright: ignore[reportPrivateUsage]
    assert profile.get("supports_thinking") is True
    assert profile.get("supports_forced_tool_choice") is False


async def test_kimi_multi_turn_tool_call_sends_back_reasoning_content(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kimi K2.5 / DeepSeek thinking models reject follow-up tool turns if reasoning_content is omitted."""
    seen: list[dict[str, Any]] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        seen.append(body)
        if len(seen) == 1:
            return httpx2.Response(
                200,
                json={
                    "id": "cmpl_1",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "kimi-k2.5",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "reasoning_content": "let me call ping first",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "ping", "arguments": "{}"},
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
            )
        return httpx2.Response(
            200,
            json={
                "id": "cmpl_2",
                "object": "chat.completion",
                "created": 2,
                "model": "kimi-k2.5",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "pong done"},
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24},
            },
        )

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    client = AsyncOpenAI(api_key="k", base_url="https://api.moonshot.cn/v1", http_client=http)
    monkeypatch.setattr(registry, "openai_client", lambda _p: client)
    provider = _provider("https://api.moonshot.cn/v1")
    agent = Agent(registry._build_model("chat", "kimi-k2.5", provider, False))  # pyright: ignore[reportPrivateUsage]

    @agent.tool_plain
    def ping() -> str:
        return "pong"

    result = await agent.run("say ping")
    assert result.output == "pong done"
    assert len(seen) == 2
    assistant_msgs = [m for m in seen[1]["messages"] if m["role"] == "assistant"]
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0]["reasoning_content"] == "let me call ping first"


@pytest.mark.parametrize("model", ["gpt-6.2-sol", "cvp/gpt-6.2-sol"])
def test_gpt_6_2_sol_profile_supports_responses_reasoning(model: str) -> None:
    profile = registry._openai_profile(  # pyright: ignore[reportPrivateUsage]
        model, _provider("https://api.openai.com/v1", api_format="openai_responses"), forced_tool_choice=False
    )
    assert profile.get("supports_thinking") is True
    assert profile.get("openai_supports_reasoning") is True
    assert profile.get("openai_supports_encrypted_reasoning_content") is True
    assert profile.get("openai_responses_supports_reasoning_context") is True
    assert profile.get("supports_forced_tool_choice") is False


async def test_openai_responses_provider_hits_responses_endpoint_with_tools_and_thinking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Models like gpt-6.2-sol require /v1/responses when combining reasoning with function tools."""
    paths: list[str] = []
    bodies: list[dict[str, Any]] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        paths.append(request.url.path)
        body = json.loads(request.content)
        bodies.append(body)
        if len(bodies) == 1:
            return httpx2.Response(
                200,
                json={
                    "id": "resp_1",
                    "object": "response",
                    "created_at": 1,
                    "status": "completed",
                    "model": "gpt-6.2-sol",
                    "output": [
                        {
                            "id": "fc_1",
                            "type": "function_call",
                            "call_id": "call_1",
                            "name": "ping",
                            "arguments": "{}",
                            "status": "completed",
                        }
                    ],
                    "usage": {
                        "input_tokens": 10,
                        "input_tokens_details": {"cached_tokens": 0},
                        "output_tokens": 5,
                        "output_tokens_details": {"reasoning_tokens": 2},
                        "total_tokens": 15,
                    },
                },
            )
        return httpx2.Response(
            200,
            json={
                "id": "resp_2",
                "object": "response",
                "created_at": 2,
                "status": "completed",
                "model": "gpt-6.2-sol",
                "output": [
                    {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "pong done", "annotations": []}],
                    }
                ],
                "usage": {
                    "input_tokens": 20,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens": 4,
                    "output_tokens_details": {"reasoning_tokens": 1},
                    "total_tokens": 24,
                },
            },
        )

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    client = AsyncOpenAI(api_key="k", base_url="https://api.openai.com/v1", http_client=http)
    monkeypatch.setattr(registry, "openai_client", lambda _p: client)
    provider = _provider("https://api.openai.com/v1", api_format="openai_responses")
    agent = Agent(registry._build_model("chat", "gpt-6.2-sol", provider, False))  # pyright: ignore[reportPrivateUsage]

    @agent.tool_plain
    def ping() -> str:
        return "pong"

    result = await agent.run("say ping", model_settings=ModelSettings(thinking="medium"))
    assert result.output == "pong done"
    assert paths == ["/v1/responses", "/v1/responses"]
    assert bodies[0]["reasoning"]["effort"] == "medium"
    assert any(t.get("name") == "ping" for t in bodies[0]["tools"])


def test_gemini_openai_profile_enables_cumulative_usage_and_omitted_reasoning() -> None:
    profile = registry._openai_profile(  # pyright: ignore[reportPrivateUsage]
        "google/gemini-2.5-pro", _provider("https://generativelanguage.googleapis.com/v1beta/openai"), False
    )
    assert profile.get("openai_chat_streaming_repeats_usage_totals") is True
    assert profile.get("openai_chat_completion_tokens_omit_reasoning") is True


async def test_gemini_stream_does_not_double_count_usage_and_counts_omitted_thinking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gemini OpenAI-compat repeats cumulative usage on chunks and omits thinking tokens from completion_tokens."""
    chunks = [
        {
            "id": "cmpl_g",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gemini-2.5-pro",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "你好"}, "finish_reason": None}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 420},
        },
        {
            "id": "cmpl_g",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gemini-2.5-pro",
            "choices": [{"index": 0, "delta": {"content": "世界"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 450},
        },
    ]
    sse = "".join(f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks) + "data: [DONE]\n\n"

    def handle(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode())

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    client = AsyncOpenAI(
        api_key="k", base_url="https://generativelanguage.googleapis.com/v1beta/openai", http_client=http
    )
    monkeypatch.setattr(registry, "openai_client", lambda _p: client)
    provider = _provider("https://generativelanguage.googleapis.com/v1beta/openai")
    agent = Agent(registry._build_model("chat", "gemini-2.5-pro", provider, False))  # pyright: ignore[reportPrivateUsage]

    from yggdrasil.llm.streaming import drain_events

    result = await agent.run("hi", event_stream_handler=drain_events)
    assert result.output == "你好世界"
    usage = result.usage
    assert usage.input_tokens == 100
    assert usage.output_tokens == 350  # 50 completion + 300 thinking (450 - 100 - 50)
    assert usage.output_reasoning_tokens == 300
