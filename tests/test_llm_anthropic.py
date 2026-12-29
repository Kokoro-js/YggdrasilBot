import dataclasses
import json
from collections.abc import Callable
from typing import Any

import httpx2
import pytest
from anthropic import AsyncAnthropic
from pydantic_ai import Agent
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelRequest, SystemPromptPart
from pydantic_ai.settings import ModelSettings, ThinkingLevel

from yggdrasil.core import runtime
from yggdrasil.core.runtime import ProviderInfo
from yggdrasil.core.schema import BotReply
from yggdrasil.llm import registry

_MESSAGE = {"id": "m", "type": "message", "role": "assistant", "model": "m", "stop_reason": "end_turn"}
_REPLY = '{"mode": "silent"}'


def _answer(request: httpx2.Request, call: tuple[str, dict[str, Any]] | None = None) -> httpx2.Response:
    """The reply as text, or with ``call`` (name, arguments) a call of that tool."""
    block: dict[str, Any] = {"type": "text", "text": _REPLY}
    delta: dict[str, Any] = {"type": "text_delta", "text": _REPLY}
    stop = "end_turn"
    if call is not None:
        block = {"type": "tool_use", "id": "call-1", "name": call[0], "input": call[1]}
        delta = {"type": "input_json_delta", "partial_json": json.dumps(call[1])}
        stop = "tool_use"
    if not json.loads(request.content).get("stream"):
        usage = {"input_tokens": 1, "output_tokens": 1}
        return httpx2.Response(200, json={**_MESSAGE, "stop_reason": stop, "content": [block], "usage": usage})
    start = {**block, "text": ""} if call is None else {**block, "input": {}}
    events = [
        ("message_start", {"message": {**_MESSAGE, "content": [], "usage": {"input_tokens": 1, "output_tokens": 0}}}),
        ("content_block_start", {"index": 0, "content_block": start}),
        ("content_block_delta", {"index": 0, "delta": delta}),
        ("content_block_stop", {"index": 0}),
        ("message_delta", {"delta": {"stop_reason": stop}, "usage": {"output_tokens": 1}}),
        ("message_stop", {}),
    ]
    sse = "".join(f"event: {name}\ndata: {json.dumps({'type': name, **data})}\n\n" for name, data in events)
    return httpx2.Response(200, text=sse, headers={"content-type": "text/event-stream"})


GATEWAY = ProviderInfo(1, "gw", "https://gw.example.com/v1", None, {}, True, (), api_format="anthropic")


def _serve(monkeypatch: pytest.MonkeyPatch, handle: Callable[[httpx2.Request], httpx2.Response]) -> None:
    """``GATEWAY`` answers every request with ``handle``."""
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    client = AsyncAnthropic(api_key="k", base_url="https://gw.example.com", http_client=http)
    monkeypatch.setattr(registry, "anthropic_client", lambda _p: client)


async def _sent(monkeypatch: pytest.MonkeyPatch, model: str, thinking: ThinkingLevel | None) -> dict[str, Any]:
    """The body of the first request a structured-output agent on ``model`` sends through an Anthropic provider."""
    seen: list[dict[str, Any]] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(request.content))
        return _answer(request)

    _serve(monkeypatch, handle)
    agent = Agent(registry._build_model("chat", model, GATEWAY, False), output_type=BotReply)  # pyright: ignore[reportPrivateUsage]
    await agent.run("hi", model_settings=ModelSettings(thinking=thinking) if thinking else ModelSettings())
    return seen[0]


SUMMARY = {"type": "adaptive", "display": "summarized"}


@pytest.mark.parametrize(
    ("model", "level", "thinking"),
    [
        # Not recognized behind its prefix, a Claude 5 got {"type": "enabled", "budget_tokens": 2048} and no effort.
        ("cvp/claude-opus-5-5", "low", SUMMARY),
        ("claude-haiku-5-5", "low", SUMMARY),
        ("claude-opus-4-7", "low", SUMMARY),
        ("claude-opus-4-6", "low", SUMMARY),
        ("cvp/claude-sonnet-4-6", "low", SUMMARY),
        ("cvp/claude-opus-5-5", None, SUMMARY),  # thinks by default
        ("claude-opus-4-7", None, None),  # does not
    ],
)
async def test_what_a_claude_is_asked_to_think(
    monkeypatch: pytest.MonkeyPatch, model: str, level: ThinkingLevel | None, thinking: dict[str, str] | None
):
    body = await _sent(monkeypatch, model, level)
    assert body.get("thinking") == thinking
    assert body.get("output_config", {}).get("effort") == level


async def test_structured_output_stays_prompted_for_a_recognized_claude(monkeypatch: pytest.MonkeyPatch):
    body = await _sent(monkeypatch, "cvp/claude-opus-5-5", None)
    assert "format" not in body.get("output_config", {})
    assert "final_result" not in {t["name"] for t in body.get("tools", [])}
    assert "json" in body["system"][-1]["text"].lower()


def read_page(url: str) -> str:
    """Read a page."""
    return url


def roll_dice(sides: int) -> int:
    """Roll a dice."""
    return sides


MARK = "【变更】"
PINNED = registry.Pinned(frozenset({"read_page"}), MARK)


async def test_a_pinned_run_sends_the_tools_array_as_it_was_and_defines_the_rest_in_its_system_message(
    monkeypatch: pytest.MonkeyPatch,
):
    seen: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return _answer(request, ("roll_dice", {"sides": 6}) if len(seen) == 2 else None)

    _serve(monkeypatch, handle)

    def agent(pinned: registry.Pinned | None, tools: list[Callable[..., Any]]) -> Agent[None, BotReply]:
        model = registry._build_model("tldr", "cvp/claude-mythos-5-2", GATEWAY, False, pinned)  # pyright: ignore[reportPrivateUsage]
        return Agent(model, output_type=BotReply, instructions="总结", tools=tools)

    first = await agent(None, [read_page]).run("总结一下")
    note = ModelRequest(parts=[SystemPromptPart(MARK + "改为答疑")])
    await agent(PINNED, [read_page, roll_dice]).run("掷个骰子", message_history=[*first.all_messages(), note])

    before, after, later = (json.loads(request.content) for request in seen)
    assert after["tools"] == before["tools"]
    assert after["system"] == before["system"]
    assert after["messages"][0] == before["messages"][0]
    *_, asked, told = after["messages"]
    assert (asked["role"], asked["content"][0]["text"]) == ("user", "掷个骰子")
    assert told["role"] == "system"
    text, added = told["content"]
    assert text == {"type": "text", "text": MARK + "改为答疑"}
    assert added["type"] == "tool_addition"
    assert added["tool"]["type"] == "tool_definition"
    assert added["tool"]["definition"]["name"] == "roll_dice"
    assert "sides" in added["tool"]["definition"]["input_schema"]["properties"]
    assert registry.INLINE_TOOLS_BETA in seen[1].headers["anthropic-beta"]
    assert "anthropic-beta" not in seen[0].headers
    # The tool it defined gets called and answered, and the next request still says all of that in the same place.
    assert later["tools"] == before["tools"]
    assert later["messages"][: len(after["messages"])] == after["messages"]
    called, result = later["messages"][len(after["messages"]) :]
    assert (called["role"], called["content"][0]["name"]) == ("assistant", "roll_dice")
    assert (result["role"], result["content"][0]["type"]) == ("user", "tool_result")


async def test_a_pinned_run_without_its_system_message_fails_instead_of_losing_tools(monkeypatch: pytest.MonkeyPatch):
    _serve(monkeypatch, _answer)
    model = registry._build_model("tldr", "cvp/claude-mythos-5-2", GATEWAY, False, PINNED)  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(UserError, match="pinned tools"):
        await Agent(model, output_type=BotReply, tools=[read_page, roll_dice]).run("掷个骰子")


@pytest.mark.parametrize(
    ("models", "api_format", "expected"),
    [
        (("cvp/claude-mythos-5-2", "cvp/claude-sonnet-5-5"), "anthropic", True),
        (("cvp/claude-opus-5-5", None), "anthropic", True),
        (("claude-opus-4-8", None), "anthropic", True),
        (("cvp/claude-mythos-5-2", "cvp/claude-sonnet-5"), "anthropic", False),  # the fallback could not take it
        (("claude-opus-4-7", None), "anthropic", False),
        (("claude-haiku-4-5", None), "anthropic", False),
        (("cvp/claude-mythos-5-2", None), "openai", False),
        (("gpt-6", None), "anthropic", False),
    ],
)
def test_which_routes_can_run_pinned(
    snapshot: Callable[..., runtime.Snapshot], models: tuple[str, str | None], api_format: str, expected: bool
):
    provider = dataclasses.replace(GATEWAY, api_format=api_format)
    model, fallback = models
    route = runtime.Route("tldr", 1, model, {}, 1 if fallback else None, fallback, {})
    snapshot(providers={1: provider}, routes={"tldr": route})
    assert registry.pins("tldr") is expected
    assert registry.pins("chat") is False  # no route
    snapshot(providers={1: dataclasses.replace(provider, enabled=False)})
    assert registry.pins("tldr") is False  # no model to serve it
