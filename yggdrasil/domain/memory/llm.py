"""Structured LLM calls for the background pipelines (tasks ``memory_*``, ``sticker``)."""

from collections.abc import Sequence

from pydantic_ai import Agent
from pydantic_ai.messages import UserContent

from yggdrasil.llm import registry
from yggdrasil.llm.streaming import drain_events

# Delimiter tags wrapping untrusted group content in the memory_* prompts.
DATA_TAGS = ("chat_log", "open_topics", "topics", "candidates", "terms", "profile", "facts")


def fence(text: str) -> str:
    """Neutralize closing delimiters inside untrusted text so it cannot end a data block early."""
    for tag in DATA_TAGS:
        text = text.replace(f"</{tag}", f"<\\/{tag}")
    return text


def available(task: str) -> bool:
    """Whether ``task`` can run (it has a route)."""
    try:
        registry.chat_model(task)
    except registry.TaskNotConfigured:
        return False
    return True


async def run_structured[T](
    task: str, output_type: type[T], prompt: str | Sequence[UserContent], *, instructions: str | None = None
) -> T:
    """One agent run with structured output; usage goes to ``ygg.llm.tokens``.

    Raises :class:`registry.TaskNotConfigured` when the task has no route.
    """
    chat = registry.chat_model(task)
    agent = Agent(chat.model, output_type=output_type, instructions=instructions, retries=2, name=task)
    result = await agent.run(
        prompt, model_settings=chat.settings, usage_limits=chat.usage_limits(4), event_stream_handler=drain_events
    )
    return result.output
