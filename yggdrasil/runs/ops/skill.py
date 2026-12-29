"""The ``ops`` skill: the management tools of the ops agent (``ops.tools``), for a superuser who asks in a normal
chat request instead of typing ``ops``.

Owned by ``runs.ops`` so ``runs.agent`` never imports ``ops``. Only a superuser's chat run can load it
(``agent.skills.skill_names``), and every tool checks the caller again. In a group nobody typed ``ops``, so no call
that changes something runs on the model's word: it is held, the answer says what was asked for, and it runs when the
superuser confirms in a later request (``ops.tools.confirm_pending``); the calls held then are put in front of the
model by ``agent.context``. In the superuser's private chat every word is theirs and to the bot, so calls run as in
an ops run (``OpsState.ask_first`` is off).
"""

from pydantic_ai import RunContext
from pydantic_ai.capabilities import Capability

from yggdrasil.core.prompts import render
from yggdrasil.runs.agent.deps import Deps
from yggdrasil.runs.ops import panel
from yggdrasil.runs.ops.tools import chat_tools

ID = "ops"
DESCRIPTION = (
    "机器人自己的管理操作：改设置、启用或停用群、触发规则、模型路由、审核、加群和好友申请、封禁某人、禁言踢人撤回"
    "这类 QQ 群管理，以及控制台上的其他功能。只有请求者是超级管理员时才有。只在他非常明确地提出管理请求、或者回复"
    "「确认」放行之前挂起的管理操作时才加载；闲聊、提问、开玩笑都不要加载。"
)
CONFIRM_WORD = "确认"  # a request has to say it for the calls held before it to be within its reach


def _instructions(ctx: RunContext[Deps]) -> str:
    return render(
        "ops_rules",
        chat=True,
        in_group=ctx.deps.group_id is not None,
        protocol=ctx.deps.qq.protocol,
        api_areas=panel.areas(),
    )


def capability() -> Capability[Deps]:
    """The ``ops`` skill for one superuser chat run (``deps.ops`` must be populated)."""
    return Capability[Deps](
        id=ID, description=DESCRIPTION, instructions=_instructions, tools=chat_tools(), defer_loading=True
    )


async def held(names: list[str], user_id: int, request: str) -> str | None:
    """The calls waiting for this superuser's confirmation, when the run has the skill and the request confirms."""
    return await panel.held(user_id) if ID in names and CONFIRM_WORD in request else None
