"""What a chat or tldr run is made of, decided before anything is built.

A run starts on its own route, or goes on from the kept run of the bot answer it replies to (``pipeline.session``):
then it has that answer's route, instructions and tools array, so what the provider cached of the conversation still
holds. A reply to a tldr answer goes on as chat where the route's models can take the change.

``shape`` and ``continuable`` read neither the database nor the deployment: what those say comes in as ``Gate``s.
"""

from collections.abc import Callable
from dataclasses import dataclass

from yggdrasil.core.runtime import snapshot
from yggdrasil.core.settings import Settings
from yggdrasil.runs.agent.skills import draw, skill_names
from yggdrasil.runs.agent.tools import suite_enabled, tool_names
from yggdrasil.runs.pipeline.session import Session
from yggdrasil.sandbox import manager

# ``suite``: whether a handler's runs get the workspace suite here. ``pins``: whether a route's models keep a tools
# array fixed while tools are added in the conversation.
type Gate = Callable[[str], bool]


def suite_gate(settings: Settings, group_id: int | None) -> Gate:
    """``suite`` as this deployment and the global settings have it now."""
    return lambda handler: suite_enabled(
        settings, handler, group_id, global_settings=snapshot().settings(), configured=manager().configured
    )


@dataclass(frozen=True, slots=True)
class Shape:
    route: str  # the model route: the handler's own, or the answer's when the run goes on from it
    session: Session | None  # the answer's kept run
    switch: bool  # a tldr answer's conversation that goes on as chat
    turning: bool  # ... and this request is the one where it starts to
    sandbox: bool
    skills: list[str]
    tools: list[str]  # the tools array: the handler's, or exactly the answer's
    added: list[str]  # chat tools the answer's run did not declare: defined in the conversation, not in the array

    @property
    def drawing(self) -> list[str]:
        """The tools chat offers as the draw skill instead of up front: few requests need them."""
        return draw.skill_tools(self.route, self.tools)

    @property
    def upfront(self) -> list[str]:
        drawing = self.drawing
        return [name for name in self.tools if name not in drawing] + self.added


def continuable(
    found: Session, handler: str, settings: Settings, group_id: int | None, *, superuser: bool, suite: Gate, pins: Gate
) -> bool:
    """Whether the agent of ``found`` can still be rebuilt as it was, for a ``handler`` request replying to it."""
    setup = found.setup
    switched = found.switched
    allowed_tools = set(tool_names(settings.tools.enabled, setup.handler))
    # M2: re-check tools against today's enabled list, not just ALL_TOOLS, so turning off a tool (e.g. generate_image)
    # stops it on follow-up replies too.
    return not (
        not set(setup.tools) <= allowed_tools
        or (setup.sandbox and not suite(handler if switched else setup.handler))
        or not set(setup.skills) <= set(skill_names(settings, handler, group_id, superuser=superuser))
        or (switched and not pins(setup.handler))
    )


def shape(
    handler: str,
    settings: Settings,
    group_id: int | None,
    *,
    superuser: bool,
    session: Session | None,
    suite: Gate,
    pins: Gate,
    allow_schedule: bool = True,
) -> Shape:
    """The run of a ``handler`` request; ``session`` is the kept run of the answer it replies to, if it goes on."""
    own = tool_names(settings.tools.enabled, handler)
    if session is None:
        skills = skill_names(settings, handler, group_id, superuser=superuser, allow_schedule=allow_schedule)
        return Shape(handler, None, False, False, suite(handler), skills, own, [])
    was = session.setup
    switched = session.switched
    switch = was.handler != handler and (switched or pins(was.handler))
    turning = switch and not switched
    return Shape(
        was.handler,
        session,
        switch,
        turning,
        suite(handler) if turning else was.sandbox,
        # A run that turns to chat has its skills at hand, which the management tools never are.
        skill_names(settings, handler, group_id, allow_schedule=allow_schedule) if turning else list(was.skills),
        was.tools,
        [name for name in own if name not in was.tools] if switch else [],
    )
