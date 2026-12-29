"""Whole runs (``Invocator``, ``run_ops``, ``run_reply``) with a scripted model, and what a run touches kept quiet."""

import asyncio
import json
from collections.abc import AsyncIterator, Mapping
from typing import Any
from uuid import UUID, uuid4

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ModelResponsePart, ToolCallPart, ToolReturnPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.tools import ToolDefinition

from tests.support.models import Respond, prompt_of, streaming_model
from yggdrasil.domain.chat import history
from yggdrasil.domain.chat.people import People
from yggdrasil.domain.memory import search
from yggdrasil.domain.moderation.guard import Verdict
from yggdrasil.domain.triggers.index import Resolved
from yggdrasil.llm.registry import ResolvedModel
from yggdrasil.runs.agent import context
from yggdrasil.runs.execution.runner import RunPorts
from yggdrasil.runs.pipeline import invoke

CHAT = Resolved("chat", 2, "", (), "quoted_or_self", 0, False)  # what a message to the bot resolves to


def answer(mode: str = "forward", text: str = "答案", images: list[str] | None = None) -> ToolCallPart:
    """The model's last turn: a reply of one section."""
    return ToolCallPart("final_result", {"mode": mode, "sections": [{"content": text, "images": images or []}]})


class Script:
    """A model that plays ``turns`` in order, each one part or several tool calls, and keeps what every request offered
    it, told it and gave back. Pass it as ``respond``."""

    def __init__(self, *turns: ModelResponsePart | list[ToolCallPart]) -> None:
        self.turns = list(turns)
        self.tools: list[dict[str, ToolDefinition]] = []
        self.instructions: list[str] = []
        self.seen: list[list[ModelMessage]] = []

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.tools.append({tool.name: tool for tool in info.function_tools})
        self.instructions.append(info.instructions or "")
        self.seen.append(messages)
        turn = self.turns.pop(0)
        return ModelResponse(parts=turn if isinstance(turn, list) else [turn])

    @property
    def prompts(self) -> list[str]:
        return [prompt_of(messages) for messages in self.seen]

    def returned(self, request: int, tool: str | None = None) -> list[Any]:
        """What ``tool`` (default: any) returned in the turn that request ``request`` (0-based) sent."""
        parts = [p for p in self.seen[request][-1].parts if isinstance(p, ToolReturnPart)]
        return [p.content for p in parts if tool is None or p.tool_name == tool]


class HeldModel:
    """A model that writes nothing until ``release`` is set, then gives ``output``."""

    def __init__(self, output: Mapping[str, Any]) -> None:
        self.streaming = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled = False

        async def stream(_messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
            self.streaming.set()
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancelled = True
                raise
            yield {0: DeltaToolCall(name=info.output_tools[0].name, json_args=json.dumps(output))}

        self.model = FunctionModel(stream_function=stream)


def resolved_model(
    model: Model | Respond, *, task: str = "chat", limits: Mapping[str, int] | None = None, prompted: bool = False
) -> ResolvedModel:
    """``model`` as a route hands it to a run."""
    served = model if isinstance(model, Model) else streaming_model(model)
    return ResolvedModel(task, served, {}, limits or {}, "test", prompted=prompted)


def quiet_ports(model: Model | Respond | None = None, /, *, rows: bool = False, **ports: Any) -> RunPorts:
    """Ports of a run that every route sends to ``model``: moderation passes everything, reactions and records go
    nowhere. ``rows``: what the run records goes to the database. ``ports`` replaces single ones; messages to the
    chat go to the run's ``FakeQQ`` as they are."""

    def chosen(task: str, **_: Any) -> ResolvedModel:
        assert model is not None, f"asked for the model of {task}"
        return resolved_model(model, task=task)

    async def moderate(stage: str, *_a: Any, **_k: Any) -> Verdict:
        return Verdict(stage, "Skipped", 0.0)

    async def start_row(**_: Any) -> UUID:
        return uuid4()

    async def nothing(*_a: Any, **_k: Any) -> None:
        return None

    quiet: dict[str, Any] = {"model": chosen, "moderate": moderate, "react": nothing, "add_tokens": nothing}
    if not rows:
        quiet |= {"start_row": start_row} | dict.fromkeys(
            ("progress_row", "finish_row", "save_verdict", "save_transcript", "keep_images"), nothing
        )
    return RunPorts(**(quiet | ports))


def without_database(monkeypatch: pytest.MonkeyPatch, names: Mapping[int, str] | None = None) -> None:
    """A run's context without a database: ``names`` are the members' names, there is no glossary, profile, topic or
    earlier message, nothing to flush, and the conversation is not kept."""
    known = names or {}

    async def resolve(group_id: int | None, user_ids: Any, *, bot_name: str, self_id: int | None, texts: Any) -> People:
        found = {u: known[u] for u in user_ids if u in known}
        return People(bot_name, found, frozenset({self_id} if self_id else ()))

    async def nothing(*_a: Any, **_k: Any) -> list[Any]:
        return []

    async def no_rows(*_a: Any) -> dict[int, Any]:
        return {}

    async def no_row(*_a: Any) -> None:
        return None

    monkeypatch.setattr(context, "resolve", resolve)
    monkeypatch.setattr(search, "glossary_in", nothing)
    monkeypatch.setattr(context.WRITER, "flush", nothing)
    monkeypatch.setattr(history, "recent_messages", nothing)
    monkeypatch.setattr(history, "find_by_qq_id", no_row)
    monkeypatch.setattr(history, "find_by_qq_ids", no_rows)
    monkeypatch.setattr(search, "profiles", no_rows)
    monkeypatch.setattr(search, "open_topics", nothing)
    monkeypatch.setattr(invoke, "find_by_qq_id", no_row)
    monkeypatch.setattr(invoke.sessions, "save", nothing)
