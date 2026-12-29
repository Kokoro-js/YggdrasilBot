"""Continuing an answer's conversation when a group member replies to it.

Each delivered chat or tldr answer keeps its agent run (``InvocationSession``) for a while: the messages exactly as
they went to the model, the instructions, the route, the tool names and the skills it could load. A chat request that
replies to such an answer runs again on that route with those instructions, tools and skills and the messages as
history (a skill the answer loaded stays loaded), then adds only a user turn with what changed: the time, what the
group said since, and the request (``agent.context.build_followup_context``). Everything before that new turn is
byte for byte what the provider saw last time, so its prompt cache hits; this is why instructions never depend on
the request. The run's handles and block nonce carry over, so ``fwd#1`` or ``<请求-ab12cd>`` in the old messages
still mean what they meant.

A tldr answer was given with the tldr tools and instructions, and the reply to it is a chat request. Where the
route's models can take it (``llm.registry.pins``), that reply goes on as chat without losing the cache: one system
message after the request (``pipeline.prompt.switch_note``, starting with ``SWITCH_MARK``) carries the chat
instructions and defines the tools the tldr run did not have. The kept ``Setup`` still names the tldr route,
instructions and tools, since those are what stays in front; ``sandbox`` and ``skills`` are then the chat run's.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from uuid import UUID

from pydantic import ValidationError
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter, ModelRequest, SystemPromptPart
from sqlalchemy import delete, select, true

from yggdrasil.core.db.models import Invocation, InvocationSession
from yggdrasil.core.db.session import get_session
from yggdrasil.core.log import LOGGER
from yggdrasil.runs.agent.deps import Handles

# A bigger run (mostly inline images, kept as base64) is not kept: replies to it start over with the full context.
MAX_HISTORY_CHARS = 4_000_000
RETENTION = timedelta(days=1)  # rows older than this are deleted whenever a new one is saved
SWITCH_MARK = "【任务变更】"


@dataclass(slots=True)
class Setup:
    """How the answering agent was built; a continuation rebuilds exactly this."""

    handler: str  # the route (model and its settings) and the transcript's handler
    instructions: str
    tools: list[str]  # ALL_TOOLS names, in order
    sandbox: bool  # had the workspace suite
    skills: list[str] = field(default_factory=list)  # agent.skills names, in order


@dataclass(slots=True)
class Session:
    invocation_id: UUID
    setup: Setup
    messages: list[ModelMessage]
    handles: Handles
    nonce: str
    seen_message_id: int | None  # the newest chat message the conversation had seen (messages.id)
    created_at: datetime

    @property
    def switched(self) -> bool:
        """Whether the conversation went on as chat after a tldr answer: it holds the message that says so."""
        return any(
            isinstance(part, SystemPromptPart) and part.content.startswith(SWITCH_MARK)
            for message in self.messages
            if isinstance(message, ModelRequest)
            for part in message.parts
        )


async def save(
    invocation_id: UUID,
    setup: Setup,
    messages: Sequence[ModelMessage],
    handles: Handles,
    nonce: str,
    seen_message_id: int | None,
) -> None:
    """Keep the run of an answer about to be delivered. Never raises."""
    try:
        payload = ModelMessagesTypeAdapter.dump_python(list(messages), mode="json")
        size = len(json.dumps(payload, ensure_ascii=False))
        if size > MAX_HISTORY_CHARS:
            LOGGER.info("session of {} not kept: {} chars", invocation_id, size)
            return
        async with get_session() as s:
            expired = InvocationSession.created_at < datetime.now(UTC) - RETENTION
            await s.execute(delete(InvocationSession).where(expired))
            s.add(
                InvocationSession(
                    invocation_id=invocation_id,
                    handler=setup.handler,
                    instructions=setup.instructions,
                    tools=setup.tools,
                    sandbox=setup.sandbox,
                    skills=setup.skills,
                    messages=payload,
                    handles=handles.dump(),
                    nonce=nonce,
                    seen_message_id=seen_message_id,
                )
            )
    except Exception:
        LOGGER.exception("saving the session of {} failed", invocation_id)


async def load(group_id: int, answer_qq_id: int, max_age: timedelta, since: datetime | None = None) -> Session | None:
    """The kept run of the delivered answer ``answer_qq_id`` from the last ``max_age``, if any; none that began before
    ``since``: it was given the chat that has been cut off since."""
    async with get_session() as s:
        row = await s.scalar(
            select(InvocationSession)
            .join(Invocation, Invocation.id == InvocationSession.invocation_id)
            .where(
                Invocation.group_id == group_id,
                Invocation.reply_qq_message_id == answer_qq_id,
                Invocation.status == "ok",
                InvocationSession.created_at > datetime.now(UTC) - max_age,
                Invocation.created_at >= since if since is not None else true(),
            )
            .order_by(InvocationSession.created_at.desc())
            .limit(1)
        )
    if row is None:
        return None
    try:
        messages = ModelMessagesTypeAdapter.validate_python(row.messages)
    except ValidationError:
        LOGGER.warning("session of {} no longer loads; starting over", row.invocation_id)
        return None
    return Session(
        row.invocation_id,
        Setup(row.handler, row.instructions, list(row.tools), row.sandbox, list(row.skills)),
        messages,
        Handles.load(row.handles),
        row.nonce,
        row.seen_message_id,
        row.created_at,
    )
