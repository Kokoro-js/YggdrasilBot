"""Typed decision questions and answers, with explicit provider wire formats.

The transport only translates representation. Callers own the questions, options,
thresholds and actions; no provider adapter adds choices or invents answers.
"""

import json
from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from yggdrasil.llm.errors import UpstreamError


class DecisionError(UpstreamError):
    """A Decisions request failed or returned an invalid answer."""


class PredicateQuestion(BaseModel):
    type: Literal["predicate"] = "predicate"
    instructions: str
    true_description: str | None = None
    false_description: str | None = None


class ChoiceQuestion(BaseModel):
    type: Literal["choice"] = "choice"
    instructions: str
    choices: dict[str, str] = Field(min_length=2, max_length=255)


class ScoreQuestion(BaseModel):
    type: Literal["score"] = "score"
    instructions: str
    levels: list[str] = Field(min_length=2, max_length=10)


type Question = PredicateQuestion | ChoiceQuestion | ScoreQuestion
Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False, strict=True)]


class PredicateAnswer(BaseModel):
    type: Literal["predicate"] = "predicate"
    probability: Probability


class ChoiceAnswer(BaseModel):
    type: Literal["choice"] = "choice"
    choice: str
    confidence: Probability | None = None
    probabilities: dict[str, Probability] = Field(default_factory=dict)


class ScoreAnswer(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    type: Literal["score"] = "score"
    score: float
    confidence: Probability | None = None
    probabilities: dict[str, Probability] = Field(default_factory=dict)


class RefusalAnswer(BaseModel):
    type: Literal["refusal"] = "refusal"


type Answer = PredicateAnswer | ChoiceAnswer | ScoreAnswer | RefusalAnswer
_ANSWER = TypeAdapter(Annotated[Answer, Field(discriminator="type")])


def encode(
    api: Literal["openai", "openrouter", "google"], state: str | dict[str, Any], questions: Mapping[str, Question]
) -> dict[str, Any]:
    if api == "openai":
        named = []
        for name, q in questions.items():
            wire: dict[str, Any] = {"name": name, "type": q.type, "instructions": q.instructions}
            if isinstance(q, ChoiceQuestion):
                wire["choices"] = [{"value": value, "description": desc} for value, desc in q.choices.items()]
            elif isinstance(q, ScoreQuestion):
                wire["levels"] = [{"label": str(i), "description": desc} for i, desc in enumerate(q.levels)]
            named.append(wire)
        evidence = (
            state if isinstance(state, str) else [{"role": "user", "content": [{"type": "input_json", "data": state}]}]
        )
        return {"input": evidence, "questions": named}
    keyed = {}
    for name, q in questions.items():
        wire = {"type": "noul" if isinstance(q, PredicateQuestion) else q.type, "instructions": q.instructions}
        if isinstance(q, PredicateQuestion):
            criteria: dict[str, str] = {}
            if q.true_description is not None:
                criteria["true_description" if api == "google" else "true"] = q.true_description
            if q.false_description is not None:
                criteria["false_description" if api == "google" else "false"] = q.false_description
            if criteria:
                wire["criteria"] = criteria
        elif isinstance(q, ChoiceQuestion):
            wire["criteria"] = q.choices
        elif isinstance(q, ScoreQuestion):
            wire["criteria"] = q.levels
        keyed[name] = wire
    if api == "google":
        text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
        return {"input": text, "questions": keyed}
    return {"state": state, "questions": keyed}


def decode(
    api: Literal["openai", "openrouter", "google"], raw: Any, questions: Mapping[str, Question]
) -> dict[str, Answer]:
    """Validate both providers equally, including answer identity, type and allowed values."""
    try:
        if api == "openai":
            if not isinstance(raw, list) or not all(
                isinstance(a, dict) and isinstance(a.get("name"), str) for a in raw
            ):
                raise ValueError("expected named answers")
            keyed = {a["name"]: a for a in raw}
            if len(keyed) != len(raw):
                raise ValueError("duplicate answer name")
        else:
            if not isinstance(raw, dict):
                raise ValueError("expected answers object")
            keyed = raw
        if keyed.keys() != questions.keys():
            raise ValueError("missing or unknown answers")
        answers = {}
        for name, wire in keyed.items():
            if not isinstance(wire, dict):
                raise ValueError("expected typed answer")
            data = dict(wire)
            if api in ("openrouter", "google") and data.get("type") == "noul":
                data = {"type": "predicate", "probability": data.get("noul")}
            if api == "openai" and "probabilities" in data:
                values = data["probabilities"]
                if not isinstance(values, list) or not all(
                    isinstance(p, dict) and "value" in p and "probability" in p for p in values
                ):
                    raise ValueError("invalid probabilities")
                data["probabilities"] = {str(p["value"]): p["probability"] for p in values}
            answer = _ANSWER.validate_python(data)
            q = questions[name]
            if not isinstance(answer, RefusalAnswer) and answer.type != q.type:
                raise ValueError("answer type does not match question")
            if isinstance(answer, ChoiceAnswer) and isinstance(q, ChoiceQuestion) and answer.choice not in q.choices:
                raise ValueError("answer choice is not a supplied option")
            if (
                isinstance(answer, ScoreAnswer)
                and isinstance(q, ScoreQuestion)
                and not 0 <= answer.score <= len(q.levels) - 1
            ):
                raise ValueError("score is outside supplied levels")
            answers[name] = answer
        return answers
    except (ValidationError, ValueError) as e:
        raise DecisionError(f"invalid Decisions response: {e}") from e
