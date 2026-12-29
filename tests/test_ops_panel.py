"""The dashboard's API as ops tools (``ops.panel``): a superuser's instruction reaches every operation of the console,
and a marked one runs only once he has confirmed it in a later instruction."""

import json
from collections.abc import Callable

import pytest
from pydantic_ai import RunContext
from pydantic_ai.messages import ToolCallPart
from sqlalchemy import select

from tests.support.agent import run_ctx
from tests.support.groups import fresh_group
from tests.support.qq import FakeQQ, incoming
from tests.support.run import Script, quiet_ports
from yggdrasil.core import runtime
from yggdrasil.core.db.models import ConfigAudit, Provider, UserAlias
from yggdrasil.core.db.session import get_session
from yggdrasil.domain.chat.writer import IncomingMessage
from yggdrasil.qq import segments as seg
from yggdrasil.qq.model import Login, Message, Sender
from yggdrasil.runs.agent.deps import Deps, OpsState
from yggdrasil.runs.ops import agent as ops_agent
from yggdrasil.runs.ops import panel
from yggdrasil.runs.ops.tools import api_call, api_reference, confirm_pending, ops_tools

OWNER, BOT = 39001, 10002
SAID = ToolCallPart("final_result", {"mode": "reply", "text": "好"})


@pytest.fixture(autouse=True)
def _owner(snapshot: Callable[..., runtime.Snapshot]) -> None:
    snapshot(superusers=frozenset({OWNER}))


def _ctx(held: str | None = None) -> RunContext[Deps]:
    """A tool's context in the run of one instruction from the owner; ``held`` is what that run found waiting."""
    return run_ctx(group_id=None, user_id=OWNER, task="ops", ops=OpsState(held=held))


def _offered(ctx: RunContext[Deps]) -> set[str]:
    return {tool.name for tool in ops_tools(ctx.deps)}


@pytest.fixture
async def provider() -> int:
    """A provider the owner created through the dashboard's API."""
    made = await api_call(_ctx(), "POST", "/providers", body={"name": "x", "base_url": "https://x.invalid"})
    return json.loads(made)["id"]


async def _audited() -> list[tuple[str, str]]:
    async with get_session() as s:
        rows = await s.scalars(select(ConfigAudit).where(ConfigAudit.actor == f"qq:{OWNER}").order_by(ConfigAudit.id))
        return [(row.entity, row.action) for row in rows]


async def _exists(provider_id: int) -> bool:
    async with get_session() as s:
        return await s.get(Provider, provider_id) is not None


@pytest.mark.db
async def test_an_unmarked_write_runs_at_once_and_is_audited_as_the_superuser(provider: int) -> None:
    ctx = _ctx()

    renamed = await api_call(ctx, "put", f"/api/providers/{provider}", body={"name": "y", "base_url": "http://y"})

    assert json.loads(renamed)["base_url"] == "http://y"
    assert await _audited() == [("provider", "create"), ("provider", "update")]
    assert ctx.deps.actions == [f"已调用 PUT /providers/{provider}"]  # what a private chat is told was done


@pytest.mark.db
async def test_a_marked_call_runs_only_in_the_run_of_a_later_instruction(provider: int) -> None:
    asking = _ctx()

    answer = await api_call(asking, "DELETE", f"/providers/{provider}")

    assert answer.startswith("[待确认]")
    assert await _exists(provider)
    assert "confirm_pending" not in _offered(asking)  # the run that asked cannot confirm for the owner
    assert asking.deps.actions == []  # and has done nothing it could report as done

    waiting = await panel.held(OWNER)
    assert waiting is not None
    confirming = _ctx(held=waiting)
    assert "confirm_pending" in _offered(confirming)
    assert "[失败]" not in await confirm_pending(confirming)
    assert confirming.deps.actions == [f"已调用 DELETE /providers/{provider}"]
    assert not await _exists(provider)
    assert (await _audited())[-1] == ("provider", "delete")

    again = await confirm_pending(_ctx(held=waiting))  # a second 确认 finds nothing left to run
    assert again.startswith("[失败]")


async def test_a_call_put_on_hold_after_the_instruction_began_is_not_what_it_confirms() -> None:
    await api_call(_ctx(), "DELETE", "/providers/1")  # an earlier instruction: held, since the route is marked
    confirming = _ctx(held=await panel.held(OWNER))

    swapped = await api_call(confirming, "POST", "/sandbox/workspaces/destroy-all")  # the model asks for another one
    confirmed = await confirm_pending(confirming)

    assert swapped.startswith("[待确认]")
    assert confirmed.startswith("[失败]")  # neither ran: no test database was reached
    waiting = [item["args"]["path"] for item in json.loads(await panel.held(OWNER) or "[]")]
    assert waiting == ["/sandbox/workspaces/destroy-all"]  # still waiting


async def test_what_the_api_refuses_comes_back_as_a_failure_with_its_reason() -> None:
    ctx = _ctx()

    assert (await api_call(ctx, "DELETE", "/nothing/1")).startswith("[失败] 没有 DELETE /nothing/1 这个接口")
    invalid = await api_call(ctx, "POST", "/providers", body={"name": "x"})
    assert invalid.startswith("[失败]")
    assert "base_url" in invalid  # the field the dashboard would have complained about
    assert ctx.deps.actions == []


def test_a_call_is_read_as_the_routes_know_it() -> None:
    call = panel.parse(" get ", "/api/invocations?limit=1", {"handler": "ops"}, None)

    assert (call.method, call.path, call.query) == ("GET", "/invocations", {"limit": "1", "handler": "ops"})
    assert not panel.needs_confirm(call)
    assert panel.needs_confirm(panel.parse("delete", "routes/chat", None, None))


async def test_the_reference_of_an_area_shows_how_to_call_it_and_what_waits_for_confirmation() -> None:
    by_call = {entry["call"]: entry for entry in json.loads(await api_reference(_ctx(), "providers"))}

    create = by_call["POST /providers"]
    assert create["body"]["name"] == "string"  # required: no ? on the name
    assert "api_key?" in create["body"]
    assert "confirm" not in create
    assert by_call["DELETE /providers/{provider_id}"]["confirm"] is True
    unknown = await api_reference(_ctx(), "nope")
    assert unknown.startswith("[失败]")
    assert "providers" in unknown  # names the areas there are


async def test_only_an_instruction_that_says_so_may_confirm_the_held_call() -> None:
    script = Script(SAID, SAID)
    qq = FakeQQ({"login": Login(BOT, "Yggdrasil")}, self_id=BOT)
    await api_call(_ctx(), "DELETE", "/providers/1")
    for words in ("供应商有哪些", "确认"):
        m = incoming(words, group_id=None, user_id=OWNER, self_id=BOT)
        await ops_agent.run_ops(qq, m, words, ports=quiet_ports(script))

    other, confirming = script.tools
    assert "confirm_pending" not in other
    assert "/providers/1" not in script.prompts[0]
    assert "confirm_pending" in confirming
    assert "/providers/1" in script.prompts[1]  # the model is shown what it would be confirming


@pytest.mark.db
async def test_the_instruction_is_read_like_a_chat_request(
    snapshot: Callable[..., runtime.Snapshot], recorded: list[IncomingMessage]
) -> None:
    """Prod, 2026-12-10: "ops 封禁 @someone 240s" reached the model as "封禁 240s", and a screenshot not at all."""
    group, member = fresh_group(), 21001
    snapshot(groups={group: runtime.GroupInfo(group, "g", True, {})}, superusers=frozenset({OWNER}))
    script = Script(SAID)
    qq = FakeQQ({"login": Login(BOT, "Yggdrasil")}, self_id=BOT)
    quoted = Message(
        41, group, Sender(member, "阿明"), 1760000000, [seg.text("看这个"), seg.image("https://x.invalid/a.png")]
    )
    said = [
        seg.mention(BOT),
        seg.text(" ops 封禁"),
        seg.mention(member),
        seg.text(" 240s"),
        seg.image("https://x.invalid/b.png"),
    ]
    async with get_session() as s:
        s.add(UserAlias(group_id=group, user_id=member, name="阿明"))
    m = incoming(said, group_id=group, user_id=OWNER, self_id=BOT, message_id=42, to_me=True, reply=quoted)
    instruction = f"封禁 @{member} 240s"  # as the trigger cuts the arguments
    await ops_agent.run_ops(qq, m, instruction, ports=quiet_ports(script))

    [tools], [prompt] = script.tools, script.prompts
    assert f"封禁 @阿明({member}) 240s (img#2)" in prompt  # who, by name and number, and the picture sent along
    assert "看这个[图片] (img#1)" in prompt  # the quoted message with its picture
    assert f'发送者="阿明({member})"' in prompt  # and who wrote it: "ops 封禁他" means them
    assert tools.keys() >= {"view_image", "expand_forward", "read_file", "read_url"}
    assert "recall_message" not in tools  # the quoted message is not one of the bot's own


@pytest.mark.db
@pytest.mark.usefixtures("recorded")
async def test_replying_to_one_of_the_bots_messages_lets_ops_recall_it(
    snapshot: Callable[..., runtime.Snapshot],
) -> None:
    # v0.10.32 built the tool list before it had read the quoted message: the prompt said to recall, the tool was gone.
    group = fresh_group()
    snapshot(groups={group: runtime.GroupInfo(group, "g", True, {})}, superusers=frozenset({OWNER}))
    script = Script(SAID)
    qq = FakeQQ({"login": Login(BOT, "Yggdrasil")}, self_id=BOT)
    mine = Message(41, group, Sender(BOT, "Yggdrasil"), 1760000000, [seg.text("发错了的一条")])
    m = incoming("ops 撤回", group_id=group, user_id=OWNER, self_id=BOT, message_id=42, to_me=True, reply=mine)
    await ops_agent.run_ops(qq, m, "撤回", ports=quiet_ports(script))

    assert "recall_message" in script.tools[0]
