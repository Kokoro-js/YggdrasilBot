"""A superuser's private chat with the bot: what the two said there is kept, a run there reads it, and what the
superuser says there needs no command word.

Prod, 2026-12-13: the bot told the owner of feedback F19 in private, the owner answered 「ops 无效」 under it without
quoting, and the ops agent asked what was invalid: a run in a private chat saw nothing but its own request."""

from collections.abc import Callable
from types import ModuleType
from typing import Any
from uuid import UUID, uuid4

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo
from pydantic_ai.usage import UsageLimits
from sqlalchemy import delete

from tests.support.models import prompt_of, streaming_model
from tests.support.plugin import load_plugin
from tests.support.qq import FakeQQ, incoming
from yggdrasil import runtime
from yggdrasil.db.models import ConfigAudit, Invocation
from yggdrasil.db.session import get_session
from yggdrasil.delivery import private
from yggdrasil.delivery.notify import notify_admins
from yggdrasil.execution.runner import RunPorts
from yggdrasil.llm.registry import ResolvedModel
from yggdrasil.moderation.guard import Verdict
from yggdrasil.ops import agent as ops_agent
from yggdrasil.pipeline import invoke
from yggdrasil.qq.model import Incoming, Login
from yggdrasil.runtime import TriggerRule
from yggdrasil.settings import Settings
from yggdrasil.triggers.index import Resolved

OWNER, FRIEND, BOT = 48201, 48202, 10002
NOTICE = "收到反馈 F19（回答）\n群 1090641707，QQ 1506894594\n群友说例子举得不好。\n原话：ygg你真根号四啊"
CHAT = Resolved("chat", 5, "", (), "quoted_or_self", 0, False)
LOAD = ToolCallPart("load_capability", {"id": "ops"})
ANSWER = ToolCallPart("final_result", {"mode": "plain", "sections": [{"content": "已把 F19 标为无效"}]})


def _rule(id: int, handler: str, match_type: str, patterns: tuple[str, ...] = (), **kw: Any) -> TriggerRule:
    base: dict[str, Any] = {
        "scope": "global",
        "group_id": None,
        "arg_template": None,
        "require_mention": False,
        "target": "quoted_or_self",
        "priority": 100,
        "cooldown_s": 0,
        "allowed_roles": (),
    }
    return TriggerRule(id=id, handler=handler, match_type=match_type, patterns=patterns, **{**base, **kw})


RULES = (
    _rule(5, "chat", "mention"),
    _rule(12, "admin.ops", "regex", (r"^(?i:ops)(?![A-Za-z0-9_])",), require_mention=True, priority=5),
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


class Script:
    """A model that plays ``turns`` in order and keeps what each request was told, sent and given back."""

    def __init__(self, *turns: ToolCallPart) -> None:
        self.turns = list(turns)
        self.instructions: list[str] = []
        self.prompts: list[str] = []
        self.returned: list[str] = []

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.instructions.append(info.instructions or "")
        self.prompts.append(prompt_of(messages))
        self.returned += [str(p.content) for p in messages[-1].parts if isinstance(p, ToolReturnPart)]
        return ModelResponse(parts=[self.turns.pop(0)])


def _ports() -> RunPorts:
    """A run that writes no row: only what the model sees and what QQ gets is looked at."""

    async def start_row(**_k: Any) -> UUID:
        return uuid4()

    async def noop(*_a: Any, **_k: Any) -> None:
        return None

    async def moderate(stage: str, *_a: Any, **_k: Any) -> Verdict:
        return Verdict(stage, "Skipped", 0.0)

    return RunPorts(
        moderate=moderate,
        react=noop,
        start_row=start_row,
        progress_row=noop,
        finish_row=noop,
        save_transcript=noop,
        keep_images=noop,
    )


async def _chat(monkeypatch: pytest.MonkeyPatch, script: Script, qq: FakeQQ, words: str, **ports: Any) -> str:
    """The superuser says ``words`` to the bot in private, with no command word."""

    def chat_model(task: str, **_: Any) -> ResolvedModel:
        return ResolvedModel(task, streaming_model(script), {}, UsageLimits(), "test")

    async def moderate(stage: str, *_a: Any, **_k: Any) -> Verdict:
        return Verdict(stage, "Skipped", 0.0)

    monkeypatch.setattr(invoke, "moderate", moderate)
    monkeypatch.setattr(invoke, "chat_model", chat_model)
    settings = Settings.model_validate({"moderation": {"enabled": False}})
    run = invoke.Invocator(qq, _says(words), CHAT, "chat", words, settings, None, "superuser", **ports)
    return await run.run()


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


async def test_a_notice_to_the_superusers_is_part_of_their_private_chat() -> None:
    qq = _qq()
    await notify_admins(qq, NOTICE)
    [line] = await private.recent(OWNER)
    assert (line.text, line.is_self) == (NOTICE, True)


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


async def test_the_ops_agent_reads_the_notice_an_unquoted_instruction_is_about(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qq = _qq()
    await notify_admins(qq, NOTICE)
    script = Script(ToolCallPart("final_result", {"mode": "reply", "text": "已把 F19 标为无效"}))
    monkeypatch.setattr(
        ops_agent,
        "chat_model",
        lambda task, **_: ResolvedModel(task, streaming_model(script), {}, UsageLimits(), "test"),
    )
    assert await ops_agent.run_ops(qq, _says("ops 无效"), "无效", ports=_ports()) == "reply"

    before, _, after = script.prompts[0].partition("<指令-")
    assert NOTICE in before.partition("<最近私聊-")[2]  # ahead of the instruction, in its own block
    assert NOTICE not in after
    assert "<最近私聊-" in script.instructions[0]  # and is told what that block is
    # Its answer is the next thing said in that chat.
    assert [line.text for line in await private.recent(OWNER)] == [NOTICE, "已把 F19 标为无效"]


@pytest.mark.db
async def test_a_superuser_answers_a_notice_in_private_and_chat_acts_on_it_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qq = FakeQQ({"login": Login(BOT, "Yggdrasil"), "call": {}}, self_id=BOT)
    await notify_admins(qq, NOTICE)
    card = {"group_id": 1090641707, "user_id": 1506894594, "card": "根号四"}
    script = Script(LOAD, ToolCallPart("qq_api", {"action": "set_group_member_card", "params": card}), ANSWER)
    try:
        assert await _chat(monkeypatch, script, qq, "把他群名片改成根号四") == "ok"
    finally:
        async with get_session() as s:
            await s.execute(delete(ConfigAudit).where(ConfigAudit.actor == f"qq:{OWNER}"))
            await s.execute(delete(Invocation).where(Invocation.user_id == OWNER))

    assert "## 私聊" in script.instructions[0]
    assert NOTICE in script.prompts[0].partition("<最近私聊-")[2]
    assert "这是和他本人的私聊" in script.returned[0]  # what loading the management tools says here
    # Nobody else can speak in this chat: the call ran, it was not held for a 「确认」.
    assert not script.returned[1].startswith("[待确认]")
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
async def test_a_private_run_that_sends_no_answer_says_what_came_of_it(
    monkeypatch: pytest.MonkeyPatch, turn: ToolCallPart, told: str
) -> None:
    # A group gets a reaction on the request; QQ has none in a private chat, where the run just ended in nothing.
    qq = _qq()
    await _chat(monkeypatch, Script(turn, turn, turn, turn), qq, "在吗", ports=_ports())
    assert told in _texts(qq)[-1]
