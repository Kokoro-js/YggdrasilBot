"""A tool's ``RunContext`` as an agent run hands it over."""

from typing import Any, cast

from pydantic_ai import RunContext
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage

from yggdrasil.core.settings import Settings
from yggdrasil.qq.client import QQ
from yggdrasil.runs.agent.deps import Deps, Handles


def run_ctx(
    *,
    qq: QQ | None = None,
    group_id: int | None = 1,
    user_id: int = 2,
    settings: Settings | None = None,
    task: str = "chat",
    tool_call_id: str | None = None,
    **deps: Any,
) -> RunContext[Deps]:
    """The context of a ``task`` run in ``group_id`` asked for by ``user_id``, for calling a tool directly. ``deps``
    sets any other ``Deps`` field (``self_id=``, ``trigger_message_id=``, ...); without ``qq`` nothing may call QQ."""
    run = Deps(cast(QQ, qq), group_id, user_id, settings or Settings(), Handles(), task, **deps)
    return RunContext(deps=run, model=TestModel(), usage=RunUsage(), tool_call_id=tool_call_id)
