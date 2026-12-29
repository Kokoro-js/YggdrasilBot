"""A model call beside a run's own conversation: a picture described or moderated, a notice worded."""

from typing import Any

from pydantic_ai import Agent
from pydantic_ai.run import AgentRunResult

from yggdrasil.domain.transcript.capture import TranscriptRecorder
from yggdrasil.domain.transcript.notes import TraceNotes
from yggdrasil.llm.registry import ResolvedModel
from yggdrasil.llm.streaming import drain_events


async def side_call(
    resolved: ResolvedModel,
    name: str,
    content: str | list[Any],
    notes: TraceNotes,
    call_id: str | None,
    *,
    instructions: str | None = None,
) -> AgentRunResult[str]:
    """One question to a model, recorded in ``notes`` as ``name`` (``TraceNotes.sub``). What it cost is the caller's
    to count."""
    recorder = TranscriptRecorder()
    notes.sub(call_id, name, recorder)
    agent = Agent(resolved.model, instructions=instructions, name=name, capabilities=[recorder])
    return await agent.run(content, model_settings=resolved.settings, event_stream_handler=drain_events)
