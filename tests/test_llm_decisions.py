"""Decisions transports preserve sticker gating across OpenAI and OpenRouter."""

import json
import random
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from tests.support.routes import Routes
from yggdrasil.core import runtime
from yggdrasil.domain.stickers import drop
from yggdrasil.llm import decisions, registry
from yggdrasil.llm.decisions import ChoiceAnswer, ChoiceQuestion, PredicateAnswer, ScoreAnswer, ScoreQuestion

QUESTIONS = drop.questions([drop.Candidate(42, 1, "笑", "玩梗", [], "")])
STATE = {"聊天": "哈哈哈"}


def configure(snapshot: Callable[..., runtime.Snapshot], base: str, params: dict[str, Any]) -> None:
    snapshot(
        providers={1: runtime.ProviderInfo(1, "gw", base, "sk-test", {"X-Test": "yes"}, True, ())},
        routes={"sticker_pick": runtime.Route("sticker_pick", 1, "decision-model", params, None, None, {})},
    )


@pytest.mark.parametrize(
    ("base", "params", "url", "openai"),
    [
        ("https://gw.example/v1/", {}, "https://gw.example/v1/decisions", True),
        ("https://openrouter.ai/api/v1", {}, "https://openrouter.ai/api/alpha/decisions", False),
        ("https://gw.example/api/v1", {"api": "openrouter"}, "https://gw.example/api/alpha/decisions", False),
        (
            "https://openrouter-proxy.example/v1",
            {"api": "openai"},
            "https://openrouter-proxy.example/v1/decisions",
            True,
        ),
    ],
)
async def test_decisions_protocols_preserve_sticker_outcome(snapshot, base, params, url, openai):
    configure(snapshot, base, {**params, "prompt_cache_key": "test"})
    answers = (
        [
            {"name": "pick", "type": "choice", "choice": "s42", "confidence": 0.9},
            {"name": "fit", "type": "predicate", "probability": 0.95},
        ]
        if openai
        else {
            "fit": {"type": "noul", "noul": 0.95},
            "pick": {"type": "choice", "choice": "s42", "confidence": 0.9},
        }
    )
    upstream = Routes(
        {url: httpx.Response(200, json={"answers": answers, "usage": {"input_tokens": 12, "cost": 0.01}})}
    )
    async with upstream.client() as client:
        result = await registry.decide("sticker_pick", STATE, QUESTIONS, client=client)
    request = upstream.seen[0]
    body = json.loads(request.content)
    assert body["model"] == "decision-model"
    assert body["prompt_cache_key"] == "test"
    assert "api" not in body
    assert request.headers["Authorization"] == "Bearer sk-test"
    assert request.headers["X-Test"] == "yes"
    if openai:
        assert body["input"] == [{"role": "user", "content": [{"type": "input_json", "data": STATE}]}]
        assert "state" not in body
        fit, pick = body["questions"]
        assert fit["name"] == "fit"
        assert fit["type"] == "predicate"
        assert fit["instructions"] == QUESTIONS["fit"].instructions
        assert pick["choices"][0]["value"] == "s42"
        assert len(pick["choices"]) == 2
    else:
        assert body["state"] == STATE
        assert body["questions"]["fit"] == {"type": "noul", "instructions": QUESTIONS["fit"].instructions}
        assert isinstance(QUESTIONS["pick"], ChoiceQuestion)
        assert body["questions"]["pick"]["criteria"] == QUESTIONS["pick"].choices
    assert result.input_tokens == 12
    assert result.cost == 0.01
    assert result.model == "gw/decision-model"
    assert drop._judge(10001, result.answers, 42, 0.8, 1, 0.6, random.Random()).outcome == "sent"
    assert drop._judge(10001, result.answers, 42, 0.99, 1, 0.6, random.Random()).outcome == "unfit"


@pytest.mark.parametrize(
    "answers",
    [
        [],
        {},
        [{"name": "fit", "type": "predicate", "probability": 1.1}],
        [{"name": "unknown", "type": "refusal"}],
        ["broken"],
    ],
)
async def test_bad_answers_are_decision_errors(snapshot, answers):
    configure(snapshot, "https://gw.example/v1", {})
    upstream = Routes({"https://gw.example/v1/decisions": httpx.Response(200, json={"answers": answers})})
    async with upstream.client() as client:
        with pytest.raises(registry.DecisionError, match="invalid Decisions response"):
            await registry.decide("sticker_pick", STATE, QUESTIONS, client=client)


async def test_refusals_preserve_no_send(snapshot):
    configure(snapshot, "https://gw.example/v1", {})
    upstream = Routes(
        {
            "https://gw.example/v1/decisions": httpx.Response(
                200, json={"answers": [{"name": name, "type": "refusal"} for name in QUESTIONS]}
            )
        }
    )
    async with upstream.client() as client:
        result = await registry.decide("sticker_pick", STATE, QUESTIONS, client=client)
    assert drop._judge(10001, result.answers, None, 0.8, 1, 0.6, random.Random()).outcome == "refused"


@pytest.mark.parametrize(
    "response", [httpx.Response(404, json={"error": {"message": "unsupported"}}), httpx.Response(200, text="not JSON")]
)
async def test_provider_errors_do_not_fall_back_to_chat(snapshot, response):
    configure(snapshot, "https://gw.example/v1", {})
    upstream = Routes({"https://gw.example/v1/decisions": response})
    async with upstream.client() as client:
        with pytest.raises(registry.DecisionError):
            await registry.decide("sticker_pick", STATE, QUESTIONS, client=client)
    assert len(upstream.seen) == 1


async def test_score_questions_and_probabilities(snapshot):
    configure(snapshot, "https://gw.example/v1", {"api": "openai"})
    questions = {"urgency": ScoreQuestion(instructions="How urgent?", levels=["Low", "High"])}
    upstream = Routes(
        {
            "https://gw.example/v1/decisions": httpx.Response(
                200,
                json={
                    "answers": [
                        {
                            "name": "urgency",
                            "type": "score",
                            "score": 0.8,
                            "confidence": 0.9,
                            "probabilities": [
                                {"value": 0, "label": "0", "probability": 0.2},
                                {"value": 1, "label": "1", "probability": 0.8},
                            ],
                        }
                    ]
                },
            )
        }
    )
    async with upstream.client() as client:
        result = await registry.decide("sticker_pick", "urgent request", questions, client=client)
    body = json.loads(upstream.seen[0].content)
    assert body["input"] == "urgent request"
    assert body["questions"][0]["levels"] == [
        {"label": "0", "description": "Low"},
        {"label": "1", "description": "High"},
    ]
    assert isinstance(result.answers["urgency"], ScoreAnswer)
    assert result.answers["urgency"].score == 0.8
    assert result.answers["urgency"].probabilities == {"0": 0.2, "1": 0.8}


def test_sticker_skip_is_a_business_option():
    pick = QUESTIONS["pick"]
    assert isinstance(pick, ChoiceQuestion)
    assert pick.choices == {"s42": "笑；适合：玩梗", "skip": "没有适合当前聊天的表情包，不发送"}
    answers = {"fit": PredicateAnswer(probability=0.99), "pick": ChoiceAnswer(choice="skip")}
    assert drop._judge(10001, answers, None, 0.8, 1, 0.6, random.Random()).outcome == "unfit"


@pytest.mark.parametrize("api", ["openai", "openrouter"])
@pytest.mark.parametrize(
    "answer",
    [
        {"type": "choice", "choice": "invented"},
        {"type": "choice"},
        {"type": "score", "score": 0.5},
        {"type": "choice", "choice": "s42", "confidence": 1.1},
    ],
)
def test_both_protocols_reject_invalid_choices(api, answer):
    raw = [{"name": "pick", **answer}] if api == "openai" else {"pick": answer}
    with pytest.raises(decisions.DecisionError, match="invalid Decisions response"):
        decisions.decode(api, raw, {"pick": QUESTIONS["pick"]})


def test_transport_does_not_invent_options():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ChoiceQuestion(instructions="Pick one", choices={"only": "The only option"})
    original = {name: question.model_dump() for name, question in QUESTIONS.items()}
    for api in ("openai", "openrouter"):
        decisions.encode(api, STATE, QUESTIONS)
    assert {name: question.model_dump() for name, question in QUESTIONS.items()} == original


def test_maximum_sticker_candidates_reserve_a_skip_choice():
    picks = [drop.Candidate(i, 1, "笑", "玩梗", [], "") for i in range(drop.MAX_CANDIDATES)]
    question = drop.questions(picks)["pick"]
    assert isinstance(question, ChoiceQuestion)
    assert len(question.choices) == 255
    assert "skip" in question.choices
