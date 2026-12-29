"""Pure tests for :mod:`yggdrasil.runs.pipeline.plan` (run shape and session continuation checks)."""

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest
from pydantic_ai.messages import ModelMessage, ModelRequest, SystemPromptPart

from yggdrasil.core.settings import Settings
from yggdrasil.runs.agent.deps import Handles
from yggdrasil.runs.agent.tools import tool_names
from yggdrasil.runs.pipeline import plan
from yggdrasil.runs.pipeline.session import SWITCH_MARK, Session, Setup

GROUP = 910001


def _session(
    handler: str = "chat",
    *,
    tools: list[str] | None = None,
    sandbox: bool = False,
    skills: list[str] | None = None,
    switched: bool = False,
) -> Session:
    setup = Setup(
        handler=handler,
        instructions="sys",
        tools=tool_names(Settings().tools.enabled, handler) if tools is None else tools,
        sandbox=sandbox,
        skills=[] if skills is None else skills,
    )
    messages: list[ModelMessage] = [ModelRequest(parts=[SystemPromptPart(SWITCH_MARK)])] if switched else []
    return Session(
        invocation_id=uuid4(),
        setup=setup,
        messages=messages,
        handles=Handles(),
        nonce="abc123",
        seen_message_id=None,
        created_at=datetime.now(UTC),
    )


NO_SEARCH = Settings.model_validate({"tools": {"enabled": [t for t in Settings().tools.enabled if t != "web_search"]}})


@pytest.mark.parametrize(
    ("kept", "before", "after"),
    [
        (_session("chat"), {}, {"settings": NO_SEARCH}),
        (_session("chat", skills=["ops"]), {"superuser": True}, {}),
        (_session("chat", sandbox=True), {"suite": lambda _: True}, {}),
        (_session("tldr", switched=True), {}, {"pins": lambda _: False}),
    ],
    ids=["tool switched off", "not the superuser", "workspace switched off", "model changed"],
)
def test_a_conversation_ends_once_it_could_do_more_than_a_new_run(kept: Session, before: Any, after: Any) -> None:
    now = {"settings": Settings(), "superuser": False, "suite": lambda _: False, "pins": lambda _: True}
    assert plan.continuable(kept, "chat", group_id=GROUP, **now | before)
    assert not plan.continuable(kept, "chat", group_id=GROUP, **now | after)


def test_replying_to_tldr_switches_to_chat_when_route_pins() -> None:
    settings = Settings()
    tldr_tools = tool_names(settings.tools.enabled, "tldr")
    chat_tools = tool_names(settings.tools.enabled, "chat")
    kept = _session("tldr", tools=tldr_tools, sandbox=False, skills=[])

    switched = plan.shape(
        "chat",
        settings,
        GROUP,
        superuser=True,
        session=kept,
        suite=lambda h: h == "chat",
        pins=lambda h: h == "tldr",
    )
    assert switched.route == "tldr"
    assert switched.switch
    assert switched.turning
    assert switched.sandbox
    assert switched.tools == tldr_tools
    assert switched.added == [t for t in chat_tools if t not in tldr_tools]
    # A run turning from tldr to chat never gains ops at hand.
    assert "ops" not in switched.skills

    # When the route does not support pinned tool lists, switch stays False.
    unpinned = plan.shape(
        "chat",
        settings,
        GROUP,
        superuser=False,
        session=kept,
        suite=lambda _: False,
        pins=lambda _: False,
    )
    assert not unpinned.switch
    assert not unpinned.turning
    assert unpinned.added == []
