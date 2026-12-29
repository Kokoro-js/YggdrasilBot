"""A superuser's private chat with the bot: what the two said there is kept, a run there reads it, and what the
superuser says there needs no command word.

Prod, 2026-12-13: the bot told the owner of feedback F19 in private, the owner answered 「ops 无效」 under it without
quoting, and the ops agent asked what was invalid: a run in a private chat saw nothing but its own request."""

from collections.abc import Callable
from types import ModuleType
from typing import Any

import pytest
from pydantic_ai import RunContext, Tool
from pydantic_ai.messages import ToolCallPart

from tests.support.plugin import load_plugin
from tests.support.qq import FakeQQ, incoming
from tests.support.run import CHAT, Script, answer, quiet_ports, resolved_model
from tests.support.triggers import rule
from yggdrasil.core import runtime
from yggdrasil.core.settings import Settings
from yggdrasil.domain.delivery import private
from yggdrasil.domain.delivery.notify import notify_admins
from yggdrasil.domain.moderation.guard import Verdict
from yggdrasil.llm.registry import ResolvedModel, TaskNotConfigured
from yggdrasil.qq.model import Incoming, Login
from yggdrasil.runs.agent.budget import SPENT
from yggdrasil.runs.agent.deps import Deps
from yggdrasil.runs.execution.runner import RunPorts
from yggdrasil.runs.ops import agent as ops_agent
from yggdrasil.runs.pipeline import invoke

OWNER, FRIEND, BOT = 48201, 48202, 10002
NOTICE = "收到反馈 F19（回答）\n群 1090641707，QQ 1506894594\n群友说例子举得不好。\n原话：ygg你真根号四啊"
LOAD = ToolCallPart("load_capability", {"id": "ops"})
ANSWER = answer("plain", "已把 F19 标为无效")
RULES = (
    rule(5, "chat", "mention"),
    rule(12, "admin.ops", "regex", (r"^(?i:ops)(?![A-Za-z0-9_])",), require_mention=True, priority=5),
)


@pytest.fixture(autouse=True)
def _owner(snapshot: Callable[..., runtime.Snapshot]) -> None:
    snapshot(superusers=frozenset({OWNER}), triggers=RULES)


def _qq() -> FakeQQ:
    return FakeQQ({"login": Login(BOT, "Yggdrasil")}, self_id=BOT)


def _says(words: str, *, user_id: int = OWNER, message_id: int = 501) -> Incoming:
    return incoming(words, group_id=None, user_id=user_id, self_id=BOT, message_id=message_id, to_me=True)


def _texts(qq: FakeQQ) -> list[str]:
    """Every text the bot sent, oldest first."""
    return [
        "".join(str(s["data"].get("text", "")) for s in call["segments"] if s["type"] == "text")
        for call in qq.called("send")
    ]


async def _chat(ports: RunPorts, qq: FakeQQ, words: str) -> str:
    """The superuser says ``words`` to the bot in private, with no command word."""
    settings = Settings.model_validate({"moderation": {"enabled": False}})
    return await invoke.Invocator(qq, _says(words), CHAT, "chat", words, settings, None, "superuser", ports=ports).run()


async def test_only_a_superusers_private_chat_is_kept_and_only_its_newest_messages() -> None:
    await private.keep(FRIEND, "在吗", is_self=False, message_id=1)
    assert await private.recent(FRIEND) == []

    for n in range(private.KEEP + 3):
        await private.keep(OWNER, f"第 {n} 句", is_self=n % 2 == 0, message_id=100 + n)
    kept = await private.recent(OWNER)
    assert [line.text for line in kept] == [f"第 {n} 句" for n in range(3, private.KEEP + 3)]  # oldest first
    assert [line.is_self for line in kept[:2]] == [False, True]
    # The message a run is answering is not part of what came before it.
    newest = 100 + private.KEEP + 2
    assert newest not in [line.message_id for line in await private.recent(OWNER, before=newest)]


async def test_what_a_superuser_says_in_private_starts_chat_without_a_command_word() -> None:
    plugin: ModuleType = load_plugin()
    resolved = await plugin.dispatch(_qq(), _says("无效"))
    assert resolved is not None
    assert resolved.handler == "chat"
    assert [line.text for line in await private.recent(OWNER)] == ["无效"]
    # 「ops」 still names the ops agent.
    resolved = await plugin.dispatch(_qq(), _says("ops 无效", message_id=502))
    assert resolved is not None
    assert (resolved.handler, resolved.args) == ("admin.ops", "无效")

    # Anyone else is not answered in private, and nothing of theirs is kept.
    assert await plugin.dispatch(_qq(), _says("无效", user_id=FRIEND)) is None
    assert await private.recent(FRIEND) == []


async def test_the_ops_agent_reads_the_notice_an_unquoted_instruction_is_about() -> None:
    qq = _qq()
    await notify_admins(qq, NOTICE)
    script = Script(ToolCallPart("final_result", {"mode": "reply", "text": "已把 F19 标为无效"}))
    assert await ops_agent.run_ops(qq, _says("ops 无效"), "无效", ports=quiet_ports(script)) == "reply"

    before, _, after = script.prompts[0].partition("<指令-")
    assert NOTICE in before.partition("<最近私聊-")[2]  # ahead of the instruction, in its own block
    assert NOTICE not in after
    assert "<最近私聊-" in script.instructions[0]  # and is told what that block is
    # Its answer is the next thing said in that chat.
    said = [(line.text, line.is_self) for line in await private.recent(OWNER)]
    assert said == [(NOTICE, True), ("已把 F19 标为无效", True)]


async def test_an_ops_run_out_of_tool_calls_still_answers() -> None:
    look = ToolCallPart("api_reference", {"area": "settings"})
    script = Script(look, look, ToolCallPart("final_result", {"mode": "reply", "text": "查完了"}))

    def model(task: str, **_: Any) -> ResolvedModel:
        return resolved_model(script, task=task, limits={"request_limit": 5, "tool_calls_limit": 1})

    assert await ops_agent.run_ops(_qq(), _says("查设置"), "查设置", ports=quiet_ports(model=model)) == "reply"
    assert script.returned(2) == [SPENT]


async def test_an_ops_run_that_fails_says_what_it_had_done(monkeypatch: pytest.MonkeyPatch) -> None:
    async def write(ctx: RunContext[Deps]) -> str:
        ctx.deps.actions.append("改了设置")
        return "ok"

    monkeypatch.setattr(ops_agent, "ops_tools", lambda _deps: [Tool(write)])
    qq, script = _qq(), Script(ToolCallPart("write", {}))  # the request after it fails: nothing is left to play
    assert await ops_agent.run_ops(qq, _says("改设置"), "改设置", ports=quiet_ports(script)) == "failed"
    assert "出错了：IndexError" in _texts(qq)[-1]
    assert "改了设置" in _texts(qq)[-1]


@pytest.mark.db
async def test_a_superuser_answers_a_notice_in_private_and_chat_acts_on_it_at_once() -> None:
    qq = FakeQQ({"login": Login(BOT, "Yggdrasil"), "call": {}}, self_id=BOT)
    await notify_admins(qq, NOTICE)
    card = {"group_id": 1090641707, "user_id": 1506894594, "card": "根号四"}
    script = Script(LOAD, ToolCallPart("qq_api", {"action": "set_group_member_card", "params": card}), ANSWER)
    assert await _chat(quiet_ports(script, rows=True), qq, "把他群名片改成根号四") == "ok"

    assert "## 私聊" in script.instructions[0]
    assert NOTICE in script.prompts[0].partition("<最近私聊-")[2]
    assert "这是和他本人的私聊" in script.prompts[1]  # what loading the management tools says here
    # Nobody else can speak in this chat: the call ran, it was not held for a 「确认」.
    assert not script.returned(2)[0].startswith("[待确认]")
    assert qq.called("call") == [{"action": "set_group_member_card", "params": card}]
    assert _texts(qq)[-1] == "已把 F19 标为无效"
    assert [line.text for line in await private.recent(OWNER)] == [NOTICE, "已把 F19 标为无效"]


@pytest.mark.parametrize(
    ("turn", "told"),
    [
        (ToolCallPart("final_result", {"mode": "silent", "silent_reason": "只是打招呼"}), "只是打招呼"),
        (ToolCallPart("no_such_tool", {}), "出错了"),
    ],
)
async def test_a_private_run_that_sends_no_answer_says_what_came_of_it(turn: ToolCallPart, told: str) -> None:
    # A group gets a reaction on the request; QQ has none in a private chat, where the run just ended in nothing.
    qq = _qq()
    await _chat(quiet_ports(Script(turn, turn, turn, turn)), qq, "在吗")
    assert told in _texts(qq)[-1]


async def test_a_private_request_stopped_by_moderation_is_told_so() -> None:
    async def moderate(stage: str, *_a: Any, **_k: Any) -> Verdict:
        return Verdict(stage, "Unsafe", 0.9, ["违法"], action="drop")

    qq = _qq()
    assert await _chat(quiet_ports(Script(ANSWER), moderate=moderate), qq, "在吗") == "blocked_input"
    assert "这条消息没有通过审核，没有处理。" in _texts(qq)


async def test_a_private_request_without_a_model_route_is_told_so() -> None:
    def no_route(task: str, **_: Any) -> Any:
        raise TaskNotConfigured(task)

    qq = _qq()
    assert await _chat(quiet_ports(model=no_route), qq, "在吗") == "failed"
    assert _texts(qq) == ["这个功能还没有配置模型，处理不了。"]
