"""Skills: built-in tool bundles and user-defined instruction skills loaded by the chat agent.

A skill is a pydantic-ai capability with ``defer_loading``: until the model calls the framework's ``load_capability``
with its id, the instructions carry only its one-line description (the framework's catalog) and none of its tools or
instructions. Built-in skills (``qq``, ``memory``) are enabled in ``tools.skills`` for group chat runs; dashboard-managed
custom skills can target ``chat`` and/or ``tldr`` and optionally private chats.

One more bundle is loaded the same way and needs no entry in ``tools.skills``, because ``tools.enabled`` already turns
its tools on: ``draw``, the ``render_*`` / ``generate_image`` tools of a chat run.
"""

from collections.abc import Callable

from pydantic_ai.capabilities import AbstractCapability, Capability

from yggdrasil.agent.deps import Deps
from yggdrasil.agent.skills import draw, memory, qq
from yggdrasil.runtime import CustomSkillInfo, snapshot
from yggdrasil.settings import Settings

SKILLS: dict[str, Callable[..., AbstractCapability[Deps]]] = {
    qq.ID: qq.capability,
    memory.ID: memory.capability,
}


def custom_capability(skill: CustomSkillInfo) -> Capability[Deps]:
    """Build a pydantic-ai :class:`Capability` from a dashboard-managed custom skill."""
    return Capability[Deps](
        id=skill.id,
        description=skill.description or skill.name,
        instructions=skill.instructions,
        tools=(),
        defer_loading=skill.defer_loading,
    )


def skill_names(settings: Settings, handler: str, group_id: int | None) -> list[str]:
    """Resolve active built-in and custom skill IDs for a run."""
    configured = list(dict.fromkeys(settings.tools.skills))
    configured_set = set(configured)
    names: list[str] = []

    if handler == "chat" and group_id is not None:
        names.extend(name for name in configured if name in SKILLS)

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


def skills_for(names: list[str], drawing: list[str] | None = None) -> list[AbstractCapability[Deps]]:
    """Instantiate capabilities for resolved skill IDs (skipping deleted skills safely); ``drawing`` adds ``draw``."""
    snap = snapshot()
    out: list[AbstractCapability[Deps]] = []
    for name in names:
        if name in SKILLS:
            override = snap.builtin_skill_overrides.get(name)
            extra = override.extra_instructions if override is not None else ""
            out.append(SKILLS[name](extra_instructions=extra))
        elif (custom := snap.custom_skills.get(name)) is not None and custom.enabled:
            out.append(custom_capability(custom))
    if drawing:
        out.append(draw.capability(drawing))
    return out
