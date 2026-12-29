"""registry.decide: the same questions go to OpenRouter's Decisions API or to Google's own, each in its shape."""

import json
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import pytest

from tests.support.routes import Routes
from yggdrasil.core import runtime
from yggdrasil.llm import registry
from yggdrasil.llm.decisions import ChoiceAnswer, ChoiceQuestion, PredicateAnswer, PredicateQuestion, Question

GOOGLE = "https://generativelanguage.googleapis.com/v1beta"
STATE = {"群聊最近的消息": "甲: 笑死\n乙: 离谱", "发表情的人": "bot"}
QUESTIONS: dict[str, Question] = {
    "fit": PredicateQuestion(instructions="适合发表情吗？", true_description="玩梗", false_description="讲技术"),
    "pick": ChoiceQuestion(instructions="哪张？", choices={"s9": "大笑的猫", "s10": "严肃的狗"}),
}
WIRE_ANSWERS: dict[str, Any] = {
    "fit": {"type": "noul", "noul": 0.9},
    "pick": {"type": "choice", "choice": "s9", "confidence": 0.8},
}
EXPECTED_ANSWERS = {
    "fit": PredicateAnswer(probability=0.9),
    "pick": ChoiceAnswer(choice="s9", confidence=0.8),
}


type Decide = Callable[[str, str, httpx.Response], Awaitable[tuple[registry.Decisions, httpx.Request]]]


@pytest.fixture
def decide(snapshot: Callable[..., runtime.Snapshot], monkeypatch: pytest.MonkeyPatch) -> Decide:
    """Asks ``model`` at ``base_url``, which gives ``answer``; the decisions and the request that went out."""

    async def ask(base_url: str, model: str, answer: httpx.Response) -> tuple[registry.Decisions, httpx.Request]:
        route = runtime.Route("sticker_pick", 1, model, {}, None, None, {})
        provider = runtime.ProviderInfo(1, "up", base_url, "key-test", {}, True, ())
        snapshot(providers={1: provider}, routes={"sticker_pick": route})
        upstream = Routes({httpx.URL(base_url).host: answer})
        upstream.install(monkeypatch)
        return await registry.decide("sticker_pick", STATE, QUESTIONS), upstream.seen[-1]

    return ask


@pytest.mark.parametrize("base_url", [GOOGLE, f"{GOOGLE}/", f"{GOOGLE}/openai"])
async def test_google_gets_its_own_request_shape(decide: Decide, base_url: str):
    answer = httpx.Response(
        200, json={"answers": WIRE_ANSWERS, "usage": {"total_input_tokens": 211, "total_tokens": 211}}
    )
    result, request = await decide(base_url, "gemini-decision-1", answer)
    assert str(request.url) == f"{GOOGLE}/decisions"
    assert request.headers["x-goog-api-key"] == "key-test"
    assert "authorization" not in request.headers
    body = json.loads(request.content)
    assert json.loads(body["input"]) == STATE  # text, not an object
    assert "state" not in body
    assert body["questions"]["fit"]["criteria"] == {"true_description": "玩梗", "false_description": "讲技术"}
    assert body["questions"]["pick"] == {
        "type": "choice",
        "instructions": "哪张？",
        "criteria": {"s9": "大笑的猫", "s10": "严肃的狗"},
    }
    assert (result.answers, result.model, result.input_tokens, result.cost) == (
        EXPECTED_ANSWERS,
        "up/gemini-decision-1",
        211,
        None,
    )


async def test_openrouter_gets_the_questions_as_written(decide: Decide):
    answer = httpx.Response(200, json={"answers": WIRE_ANSWERS, "usage": {"input_tokens": 475, "cost": 0.00002}})
    result, request = await decide("https://openrouter.example.com/api/v1", "typesafe/jev-1.14", answer)
    assert str(request.url) == "https://openrouter.example.com/api/alpha/decisions"
    assert request.headers["authorization"] == "Bearer key-test"
    body = json.loads(request.content)
    assert body["state"] == STATE
    assert body["questions"] == {
        "fit": {"type": "noul", "instructions": "适合发表情吗？", "criteria": {"true": "玩梗", "false": "讲技术"}},
        "pick": {"type": "choice", "instructions": "哪张？", "criteria": {"s9": "大笑的猫", "s10": "严肃的狗"}},
    }
    assert (result.input_tokens, result.cost) == (475, 0.00002)


async def test_a_refusal_carries_the_providers_words(decide: Decide):
    answer = httpx.Response(400, json={"error": {"code": "safety", "message": "Request blocked due to safety"}})
    with pytest.raises(registry.UpstreamError, match="400 Request blocked due to safety"):
        await decide(GOOGLE, "gemini-decision-1", answer)
