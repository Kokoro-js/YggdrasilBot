"""Skills: built-in tool bundles and user-defined instruction skills loaded by the chat agent.

A skill is a pydantic-ai capability with ``defer_loading``: until the model calls the framework's ``load_capability``
with its id, the instructions carry only its one-line description (the framework's catalog) and none of its tools or
instructions. Built-in skills (``qq``, ``memory``) are enabled in ``tools.skills`` for group chat runs;
dashboard-managed custom skills can target ``chat`` and/or ``tldr`` and optionally private chats.

One more bundle is loaded the same way and needs no entry in ``tools.skills``, because ``tools.enabled`` already turns
its tools on: ``draw``, the ``render_*`` / ``generate_image`` tools of a chat run. And one goes by who asks, not by the
group: ``ops``, the management tools, owned by ``yggdrasil.runs.ops.skill`` and injected via ``extra`` by the caller.

A run that cannot load anything has its skills at hand from the start instead (``at_hand``): a chat request that
goes on from a tldr answer, whose earlier requests offered no ``load_capability``. ``ops`` is never at hand.
"""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass

from pydantic_ai import Tool
from pydantic_ai.capabilities import AbstractCapability, Capability

from yggdrasil.core.runtime import CustomSkillInfo, snapshot
from yggdrasil.core.settings import Settings
from yggdrasil.runs.agent.deps import Deps
from yggdrasil.runs.agent.skills import draw, memory, qq, schedule
from yggdrasil.runs.agent.tools.base import ToolResult

OPS_SKILL_ID = "ops"
SCHEDULE_SKILL_ID = schedule.ID


@dataclass(frozen=True, slots=True)
class Skill:
    id: str
    description: str
    instructions: str
    fns: tuple[Callable[..., Awaitable[ToolResult]], ...]

    def tools(self) -> list[Tool[Deps]]:
        return [Tool(fn, takes_ctx=True) for fn in self.fns]

    def capability(self, *, extra_instructions: str = "") -> Capability[Deps]:
        """The skill for one run."""
        extra = extra_instructions.strip()
        instructions = f"{self.instructions}\n\n{extra}" if extra else self.instructions
        return Capability[Deps](
            id=self.id,
            description=self.description,
            instructions=instructions,
            tools=self.tools(),
            defer_loading=True,
        )


SKILLS = {m.ID: Skill(m.ID, m.DESCRIPTION, m.INSTRUCTIONS, m.TOOLS) for m in (qq, memory)}


def custom_capability(skill: CustomSkillInfo) -> Capability[Deps]:
    """Build a pydantic-ai :class:`Capability` from a dashboard-managed custom skill."""
    return Capability[Deps](
        id=skill.id,
        description=skill.description or skill.name,
        instructions=skill.instructions,
        tools=(),
        defer_loading=skill.defer_loading,
    )


def skill_names(
    settings: Settings,
    handler: str,
    group_id: int | None,
    *,
    superuser: bool = False,
    allow_schedule: bool = True,
) -> list[str]:
    """Resolve active built-in, schedule, ops (for superusers in chat), and custom skill IDs for a run."""
    configured = list(dict.fromkeys(settings.tools.skills))
    configured_set = set(configured)
    names: list[str] = []

    if handler == "chat":
        if group_id is not None:
            names.extend(name for name in configured if name in SKILLS)
        if allow_schedule and settings.tools.schedule:
            names.append(SCHEDULE_SKILL_ID)
        if superuser:
            names.append(OPS_SKILL_ID)

    seen = set(names)
    for skill in snapshot().custom_skills.values():
        if not skill.enabled or skill.id in seen:
            continue
        if handler not in skill.handlers:
            continue
        if group_id is None and not skill.allow_private:
            continue
        if not skill.default_active and skill.id not in configured_set:
            continue
        names.append(skill.id)
        seen.add(skill.id)
    return names


def skills_for(
    names: list[str],
    drawing: list[str] | None = None,
    *,
    extra: Mapping[str, Callable[[], AbstractCapability[Deps]]] | None = None,
) -> list[AbstractCapability[Deps]]:
    """Instantiate capabilities for resolved skill IDs (skipping deleted skills safely); ``drawing`` adds ``draw``.
    Higher-layer skills such as ``ops`` are passed in ``extra`` so ``agent.skills`` stays acyclic."""
    snap = snapshot()
    factories = extra or {}
    out: list[AbstractCapability[Deps]] = []
    for name in names:
        if name in factories:
            out.append(factories[name]())
        elif name == SCHEDULE_SKILL_ID:
            override = snap.builtin_skill_overrides.get(name)
            extra_inst = override.extra_instructions if override is not None else ""
            out.append(schedule.capability(extra_instructions=extra_inst))
        elif name in SKILLS:
            override = snap.builtin_skill_overrides.get(name)
            extra_inst = override.extra_instructions if override is not None else ""
            out.append(SKILLS[name].capability(extra_instructions=extra_inst))
        elif (custom := snap.custom_skills.get(name)) is not None and custom.enabled:
            out.append(custom_capability(custom))
    if drawing:
        out.append(draw.capability(drawing))
    return out


def at_hand(names: list[str]) -> tuple[list[Tool[Deps]], list[str]]:
    """The named skills for a run that has them from the start: their tools, and what each tells the model about
    them, for the caller to say."""
    snap = snapshot()
    all_tools: list[Tool[Deps]] = []
    texts: list[str] = []
    for name in names:
        if name == SCHEDULE_SKILL_ID:
            all_tools.extend(schedule.tools())
            override = snap.builtin_skill_overrides.get(name)
            extra = override.extra_instructions.strip() if override is not None else ""
            base = schedule.INSTRUCTIONS
            texts.append(f"{base}\n\n{extra}" if extra else base)
        elif name in SKILLS:
            all_tools.extend(SKILLS[name].tools())
            override = snap.builtin_skill_overrides.get(name)
            extra = override.extra_instructions.strip() if override is not None else ""
            base = SKILLS[name].instructions
            texts.append(f"{base}\n\n{extra}" if extra else base)
        elif (custom := snap.custom_skills.get(name)) is not None and custom.enabled:
            if custom.instructions.strip():
                texts.append(custom.instructions.strip())
    return all_tools, texts
