"""Scripted models for agents."""

from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.settings import ModelSettings

from yggdrasil.llm import registry

type Respond = Callable[[list[ModelMessage], AgentInfo], ModelResponse]


def streaming_model(respond: Respond) -> FunctionModel:
    """A model answering each request with ``respond``'s response; agents stream every request, so it comes back as
    one chunk per part."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        for i, part in enumerate(respond(messages, info).parts):
            if isinstance(part, ToolCallPart):
                yield {i: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str())}
            elif isinstance(part, TextPart):
                yield part.content

    return FunctionModel(respond, stream_function=stream)


@contextmanager
def override_models(**models: Model) -> Iterator[None]:
    """Serve the background pipelines' tasks (``memory_topic=...``) with these models; other tasks as configured."""
    configured = registry.chat_model

    def chat_model(task: str, **kwargs: Any) -> registry.ResolvedModel:
        if task not in models:
            return configured(task, **kwargs)
        return registry.ResolvedModel(task, models[task], ModelSettings(), {}, task)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(registry, "chat_model", chat_model)
        yield


def prompt_of(messages: list[ModelMessage]) -> str:
    """Everything the model was sent, as one string."""
    return "".join(str(getattr(p, "content", "")) for msg in messages for p in msg.parts)
