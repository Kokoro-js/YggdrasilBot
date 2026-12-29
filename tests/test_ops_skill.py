"""The ``ops`` skill (``agent.skills.ops``): a superuser's chat run can load the management tools, and there every call
that changes something waits until he confirms it in a later request."""

import json
from collections.abc import Callable
from typing import Any

import pytest
from pydantic_ai import RunContext
from pydantic_ai.messages import ToolCallPart
from sqlalchemy import select

from tests.support.agent import run_ctx
from tests.support.groups import fresh_group
from tests.support.qq import FakeQQ, incoming
from tests.support.run import CHAT, Script, answer, quiet_ports
from yggdrasil.core import runtime
from yggdrasil.core.db.models import Ban, CommandTrigger
from yggdrasil.core.db.session import get_session
from yggdrasil.core.kv import redis_client
from yggdrasil.core.settings import Settings
from yggdrasil.qq import segments as seg
from yggdrasil.qq.model import Login, Message, Sender
from yggdrasil.runs.agent.deps import Deps, OpsState, QuotedMessage
from yggdrasil.runs.agent.skills import SKILLS, skill_names
from yggdrasil.runs.agent.tools import ALL_TOOLS, action_tools
from yggdrasil.runs.agent.tools import sandbox as sandbox_tools
from yggdrasil.runs.ops import panel
from yggdrasil.runs.ops import skill as ops_skill
from yggdrasil.runs.ops import tools as ops_tools
from yggdrasil.runs.ops.tools import (
    TriggerSpec,
    api_call,
    ban_user,
    chat_tools,
    confirm_pending,
    decide_review,
    delete_trigger,
    qq_api,
    save_trigger,
    unban_user,
    undo_last_change,
)
from yggdrasil.runs.pipeline import invoke

GROUP, OWNER, MEMBER, BOT = fresh_group(), 39101, 39102, 10002


@pytest.fixture(autouse=True)
def _owner(snapshot: Callable[..., runtime.Snapshot]) -> None:
    snapshot(groups={GROUP: runtime.GroupInfo(GROUP, "g", True, {})}, superusers=frozenset({OWNER}))


def _ctx(qq: FakeQQ | None = None, *, user_id: int = OWNER, held: str | None = None) -> RunContext[Deps]:
    """A management tool's context in a chat run of ``user_id``; ``held`` is what that run found waiting."""
    ops = OpsState(ask_first=True, held=held)
    return run_ctx(qq=qq or FakeQQ(self_id=BOT), group_id=GROUP, user_id=user_id, ops=ops)


async def _banned() -> list[int]:
    """How long each ban of the member runs, in minutes."""
    async with get_session() as s:
        rows = await s.scalars(select(Ban).where(Ban.user_id == MEMBER))
        return [round((ban.until - ban.created_at).total_seconds() / 60) for ban in rows]


def test_only_a_superusers_chat_run_can_load_it() -> None:
    assert "ops" in skill_names(Settings(), "chat", GROUP, superuser=True)
    assert "ops" not in skill_names(Settings(), "chat", GROUP)
    assert "ops" in skill_names(Settings(), "chat", None, superuser=True)  # his private chat
    assert "ops" not in skill_names(Settings(), "chat", None)
    assert skill_names(Settings(), "tldr", GROUP, superuser=True) == []


def test_its_tools_share_no_name_with_what_a_chat_run_already_has() -> None:
    from yggdrasil.runs.agent.skills import schedule as schedule_skill

    # Two tools of one name fail the whole run when the agent is built.
    ours = {tool.name for tool in chat_tools()}
    actions = {tool.name for tool in action_tools(Settings())}
    theirs = {*ALL_TOOLS, *actions, *sandbox_tools.suite().names, "load_capability"}
    theirs |= {tool.name for skill in SKILLS.values() for tool in skill.tools()}
    theirs |= {tool.name for tool in schedule_skill.tools()}
    assert not ours & theirs


@pytest.mark.db
async def test_in_chat_what_changes_something_waits_for_the_superusers_word() -> None:
    qq = FakeQQ({"call": {}}, self_id=BOT)
    asking = _ctx(qq)

    assert (await ban_user(asking, MEMBER, 4)).startswith("[待确认] ban_user")
    hour = {"user_id": MEMBER, "minutes": 60}
    assert (await api_call(asking, "POST", "/bans", body=hour)).startswith("[待确认] POST /bans")  # not a marked route
    mute = {"group_id": GROUP, "user_id": MEMBER, "duration": 60}
    assert (await qq_api(asking, "set_group_member_mute", mute)).startswith("[待确认] set_group_member_mute")
    assert json.loads(await api_call(asking, "GET", "/bans")) == []  # looking is not held, and nothing was done
    assert qq.called("call") == []
    assert asking.deps.actions == []  # nothing it could report as done
    assert (await confirm_pending(asking)).startswith("[失败]")  # the run that asked cannot confirm for him

    confirming = _ctx(qq, held=await panel.held(OWNER))
    done = await confirm_pending(confirming)

    assert "[失败]" not in done
    assert await _banned() == [60]  # all of them ran, in the order asked: the second ban replaced the first
    assert qq.called("call") == [{"action": "set_group_member_mute", "params": mute}]
    assert await panel.held(OWNER) is None
    # What the model asks for beside or after the confirmation was not confirmed.
    assert (await unban_user(confirming, MEMBER)).startswith("[待确认]")
    assert await _banned() == [60]


@pytest.mark.db
async def test_a_held_call_runs_with_the_arguments_it_was_asked_with() -> None:
    spec = TriggerSpec(
        handler="chat", match_type="keyword_prefix", patterns=["问问"], scope="group", group_id=GROUP, cooldown_s=0
    )
    assert (await save_trigger(_ctx(), spec)).startswith("[待确认]")
    saved = await confirm_pending(_ctx(held=await panel.held(OWNER)))

    assert "已保存" in saved
    async with get_session() as s:
        [row] = await s.scalars(select(CommandTrigger))
    assert (row.handler, row.patterns) == ("chat", ["问问"])


async def test_a_held_review_decision_names_the_review_it_was_asked_about() -> None:
    ctx = _ctx()
    assert ctx.deps.ops is not None
    ctx.deps.ops.quoted = QuotedMessage(10, True, "审核通知 R42 请确认")
    asked = await decide_review(ctx, "approve")
    assert asked.startswith("[待确认]")
    assert "R42" in asked
    [held] = json.loads(await panel.held(OWNER) or "[]")
    assert (held["tool"], held["args"]["review_id"]) == ("decide_review", 42)


async def test_an_undo_that_failed_can_be_tried_again(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fail_put(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("db write failed")

    monkeypatch.setattr(ops_tools.settings_store, "put_global_settings", fail_put)
    key = f"ygg:ops:undo:{OWNER}"
    entry = json.dumps({"label": "测试修改", "kind": "settings", "group_id": None, "doc": {}})
    await redis_client().lpush(key, entry)  # pyright: ignore[reportGeneralTypeIssues]
    ctx = run_ctx(group_id=None, user_id=OWNER, task="ops", ops=OpsState())
    assert "db write failed" in await undo_last_change(ctx)
    assert await redis_client().lrange(key, 0, -1) == [entry]  # pyright: ignore[reportGeneralTypeIssues]


@pytest.mark.db
async def test_changes_before_a_rules_deletion_can_still_be_undone() -> None:
    ctx = run_ctx(group_id=None, user_id=OWNER, task="ops", ops=OpsState())
    rule = {"handler": "chat", "scope": "group", "group_id": GROUP, "match_type": "keyword_prefix"}

    async def patterns() -> list[list[str]]:
        async with get_session() as s:
            return [t.patterns for t in await s.scalars(select(CommandTrigger).where(CommandTrigger.group_id == GROUP))]

    assert "已保存" in await save_trigger(ctx, TriggerSpec.model_validate(rule | {"patterns": ["before"]}))
    async with get_session() as s:
        rule_id = await s.scalar(select(CommandTrigger.id).where(CommandTrigger.group_id == GROUP))
    assert rule_id is not None
    assert "已保存" in await save_trigger(ctx, TriggerSpec.model_validate(rule | {"patterns": ["after"]}), rule_id)
    assert "已删除" in await delete_trigger(ctx, rule_id)

    for left in ([["after"]], [["before"]], []):
        assert "已撤销" in await undo_last_change(ctx)
        assert await patterns() == left


async def test_nobody_else_can_run_them() -> None:
    # A member who replies to a superuser's answer gets a new conversation; should one ever reach a tool anyway:
    member = _ctx(user_id=MEMBER)
    assert (await ban_user(member, OWNER, 60)).startswith("[失败] 只有超级管理员")
    assert (await api_call(member, "GET", "/bans")).startswith("[失败] 只有超级管理员")
    assert await panel.held(MEMBER) is None


LOAD = ToolCallPart("load_capability", {"id": "ops"})
ANSWER = answer("plain", "好")


@pytest.mark.db
@pytest.mark.usefixtures("recorded")
async def test_a_superuser_asks_in_chat_and_confirms_in_a_later_request() -> None:
    settings = Settings.model_validate({"moderation": {"enabled": False}})

    async def ask(script: Script, words: str, user_id: int, sent: int, reply_to: int | None = None) -> str:
        """``user_id`` says ``words`` to the bot (in reply to its message ``reply_to``); it answers as ``sent``."""
        qq = FakeQQ({"login": Login(BOT, "Yggdrasil"), "send": sent}, self_id=BOT)
        quoted = reply_to and Message(reply_to, GROUP, Sender(BOT, "Yggdrasil"), 1760000000, [seg.text("好")])
        m = incoming(words, group_id=GROUP, user_id=user_id, self_id=BOT, to_me=True, reply=quoted or None)
        role = "superuser" if user_id == OWNER else "member"
        ports = quiet_ports(script, rows=True)
        return await invoke.Invocator(qq, m, CHAT, "chat", words, settings, GROUP, role, ports=ports).run()

    asking = Script(LOAD, ToolCallPart("ban_user", {"user_id": MEMBER, "minutes": 4}), ANSWER)
    assert await ask(asking, f"把 {MEMBER} 封禁 4 分钟", OWNER, sent=7001) == "ok"

    assert ops_skill.DESCRIPTION in asking.instructions[0]  # the catalog line: when to load it, and when not
    assert "ban_user" not in asking.tools[0]  # nothing of it until the model loads it
    assert "ban_user" in asking.tools[1]
    assert "非常明确" in asking.prompts[1]  # what loading it tells the model
    assert asking.returned(2)[0].startswith("[待确认] ban_user")
    assert await _banned() == []

    # Someone else's 确认 is nothing: his reply to that answer is a conversation of his own, without the tools.
    other = Script(ANSWER)
    assert await ask(other, "确认", MEMBER, sent=7002, reply_to=7001) == "ok"
    assert ops_skill.DESCRIPTION not in other.instructions[0]
    assert not other.tools[0].keys() & {"ban_user", "confirm_pending"}
    assert "待确认的操作" not in other.prompts[0]

    # The superuser replies to the answer: the same conversation, the skill still loaded.
    confirming = Script(ToolCallPart("confirm_pending", {}), ANSWER)
    assert await ask(confirming, "确认", OWNER, sent=7003, reply_to=7001) == "ok"
    assert "待确认的操作" in confirming.prompts[0]  # the model is shown what it would be confirming
    assert f'"user_id": {MEMBER}' in confirming.prompts[0]
    assert await _banned() == [4]

    # Or says so in a request of its own.
    lifting = Script(LOAD, ToolCallPart("unban_user", {"user_id": MEMBER}), ANSWER)
    assert await ask(lifting, f"把 {MEMBER} 解封", OWNER, sent=7004) == "ok"
    assert await _banned() == [4]
    fresh = Script(LOAD, ToolCallPart("confirm_pending", {}), ANSWER)
    assert await ask(fresh, "确认", OWNER, sent=7005) == "ok"
    assert "待确认的操作" in fresh.prompts[0]
    assert await _banned() == []
