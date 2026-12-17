"""Pure tests for :mod:`yggdrasil.pipeline.plan` (run shape and session continuation checks)."""

from datetime import UTC, datetime
from uuid import uuid4

from pydantic_ai.messages import ModelMessage, ModelRequest, SystemPromptPart

from yggdrasil.agent.deps import Handles
from yggdrasil.agent.skills import draw
from yggdrasil.agent.tools import tool_names
from yggdrasil.pipeline import plan
from yggdrasil.pipeline.session import SWITCH_MARK, Session, Setup
from yggdrasil.settings import Settings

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


def test_fresh_chat_shape_splits_drawing_tools_and_adds_ops_for_superuser() -> None:
    settings = Settings()
    s = plan.shape(
        "chat",
        settings,
        GROUP,
        superuser=True,
        session=None,
        suite=lambda _: False,
        pins=lambda _: True,
    )
    assert s.route == "chat"
    assert s.session is None
    assert not s.switch
    assert not s.turning
    assert "ops" in s.skills
    assert set(s.drawing) == set(draw.skill_tools("chat", s.tools))
    assert set(s.upfront).isdisjoint(s.drawing)
    assert set(s.upfront) | set(s.drawing) == set(s.tools)


def test_disabling_a_tool_breaks_session_continuation_m2() -> None:
    """M2: a tool turned off in ``tools.enabled`` must not stay callable on follow-up replies."""
    settings = Settings()
    enabled = list(settings.tools.enabled)
    assert "web_search" in enabled
    kept = _session("chat", tools=tool_names(enabled, "chat"))

    assert plan.continuable(kept, "chat", settings, GROUP, superuser=False, suite=lambda _: False, pins=lambda _: True)

    settings.tools = settings.tools.model_copy(update={"enabled": [t for t in enabled if t != "web_search"]})
    assert not plan.continuable(
        kept, "chat", settings, GROUP, superuser=False, suite=lambda _: False, pins=lambda _: True
    )


def test_non_superuser_cannot_continue_session_with_ops_skill() -> None:
    settings = Settings()
    kept = _session("chat", skills=["ops"])
    assert plan.continuable(kept, "chat", settings, GROUP, superuser=True, suite=lambda _: False, pins=lambda _: True)
    assert not plan.continuable(
        kept, "chat", settings, GROUP, superuser=False, suite=lambda _: False, pins=lambda _: True
    )


def test_sandbox_turned_off_breaks_continuation() -> None:
    settings = Settings()
    kept = _session("chat", sandbox=True)
    assert plan.continuable(kept, "chat", settings, GROUP, superuser=False, suite=lambda _: True, pins=lambda _: True)
    assert not plan.continuable(
        kept, "chat", settings, GROUP, superuser=False, suite=lambda _: False, pins=lambda _: True
    )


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
