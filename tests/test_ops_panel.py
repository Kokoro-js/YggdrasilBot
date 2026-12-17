"""The dashboard's API as ops tools (``ops.panel``): a superuser's instruction reaches every operation of the console,
and a marked one runs only once he has confirmed it in a later instruction."""

import json
import uuid
from collections.abc import AsyncIterator, Callable
from typing import cast

import pytest
from pydantic_ai import RunContext
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage, UsageLimits
from sqlalchemy import delete, select

from tests.support.groups import fresh_group
from tests.support.models import prompt_of, streaming_model
from tests.support.qq import FakeQQ, incoming
from yggdrasil import runtime
from yggdrasil.agent.deps import Handles
from yggdrasil.db.models import ConfigAudit, Invocation, Provider, UserAlias
from yggdrasil.db.session import get_session
from yggdrasil.ingest.writer import IncomingMessage
from yggdrasil.llm.registry import ResolvedModel
from yggdrasil.ops import agent as ops_agent
from yggdrasil.ops import panel
from yggdrasil.ops.tools import OpsDeps, api_call, api_reference, confirm_pending, ops_tools
from yggdrasil.qq import segments as seg
from yggdrasil.qq.client import QQ
from yggdrasil.qq.model import Login, Message, Sender
from yggdrasil.settings import Settings

OWNER, BOT = 39001, 10002


@pytest.fixture(autouse=True)
def _owner(snapshot: Callable[..., runtime.Snapshot]) -> None:
    snapshot(superusers=frozenset({OWNER}))


def _ctx(held: str | None = None) -> RunContext[OpsDeps]:
    """A tool's context in the run of one instruction from the owner; ``held`` is what that run found waiting."""
    deps = OpsDeps(cast(QQ, None), None, OWNER, Settings(), Handles(), "ops", held=held)
    return RunContext(deps=deps, model=TestModel(), usage=RunUsage())


def _offered(ctx: RunContext[OpsDeps]) -> set[str]:
    return {tool.name for tool in ops_tools(ctx.deps)}


@pytest.fixture
async def provider() -> AsyncIterator[int]:
    """A provider the owner created through the dashboard's API; whatever is left of it is removed afterwards."""
    made = await api_call(
        _ctx(), "POST", "/providers", body={"name": f"pytest-{uuid.uuid4().hex[:8]}", "base_url": "https://x.invalid"}
    )
    provider_id = json.loads(made)["id"]
    yield provider_id
    async with get_session() as s:
        await s.execute(delete(Provider).where(Provider.id == provider_id))
        await s.execute(delete(ConfigAudit).where(ConfigAudit.actor == f"qq:{OWNER}"))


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

    renamed = await api_call(
        ctx,
        "put",
        f"/api/providers/{provider}",
        body={"name": f"pytest-{uuid.uuid4().hex[:8]}", "base_url": "http://y"},
    )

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


@pytest.mark.db
async def test_only_an_instruction_that_says_so_may_confirm_the_held_call(
    snapshot: Callable[..., runtime.Snapshot], monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot(superusers=frozenset({OWNER}))
    seen: list[tuple[set[str], str]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(({tool.name for tool in info.function_tools}, prompt_of(messages)))
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"mode": "reply", "text": "好"})])

    def model(task: str, **_: object) -> ResolvedModel:
        return ResolvedModel(task, streaming_model(respond), {}, UsageLimits(), "test")

    monkeypatch.setattr(ops_agent, "chat_model", model)
    qq = FakeQQ({"login": Login(BOT, "Yggdrasil")}, self_id=BOT)
    await api_call(_ctx(), "DELETE", "/providers/1")
    try:
        for words in ("供应商有哪些", "确认"):
            await ops_agent.run_ops(qq, incoming(words, group_id=None, user_id=OWNER, self_id=BOT), words)
    finally:
        async with get_session() as s:
            await s.execute(delete(Invocation).where(Invocation.user_id == OWNER))

    (other_tools, other_prompt), (confirm_tools, confirm_prompt) = seen
    assert "confirm_pending" not in other_tools
    assert "/providers/1" not in other_prompt
    assert "confirm_pending" in confirm_tools
    assert "/providers/1" in confirm_prompt  # the model is shown what it would be confirming


@pytest.mark.db
async def test_the_instruction_is_read_like_a_chat_request(
    snapshot: Callable[..., runtime.Snapshot], monkeypatch: pytest.MonkeyPatch, recorded: list[IncomingMessage]
) -> None:
    """Prod, 2026-12-10: "ops 封禁 @someone 240s" reached the model as "封禁 240s", and a screenshot not at all."""
    group, member = fresh_group(), 21001
    snapshot(groups={group: runtime.GroupInfo(group, "g", True, {})}, superusers=frozenset({OWNER}))
    seen: list[tuple[set[str], str]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(({tool.name for tool in info.function_tools}, prompt_of(messages)))
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"mode": "reply", "text": "好"})])

    def model(task: str, **_: object) -> ResolvedModel:
        return ResolvedModel(task, streaming_model(respond), {}, UsageLimits(), "test")

    monkeypatch.setattr(ops_agent, "chat_model", model)
    qq = FakeQQ({"login": Login(BOT, "Yggdrasil"), "react": None}, self_id=BOT)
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
    try:
        m = incoming(said, group_id=group, user_id=OWNER, self_id=BOT, message_id=42, to_me=True, reply=quoted)
        await ops_agent.run_ops(qq, m, f"封禁 @{member} 240s")  # the arguments as the trigger cuts them
    finally:
        async with get_session() as s:
            await s.execute(delete(Invocation).where(Invocation.group_id == group))
            await s.execute(delete(UserAlias).where(UserAlias.group_id == group))

    [(tools, prompt)] = seen
    assert f"封禁 @阿明({member}) 240s (img#2)" in prompt  # who, by name and number, and the picture sent along
    assert "看这个[图片] (img#1)" in prompt  # the quoted message with its picture
    assert tools >= {"view_image", "expand_forward", "read_file", "read_url"}
    assert "recall_message" not in tools  # the quoted message is not one of the bot's own


@pytest.mark.db
@pytest.mark.usefixtures("recorded")
async def test_replying_to_one_of_the_bots_messages_lets_ops_recall_it(
    snapshot: Callable[..., runtime.Snapshot], monkeypatch: pytest.MonkeyPatch
) -> None:
    # v0.10.32 built the tool list before it had read the quoted message: the prompt said to recall, the tool was gone.
    group = fresh_group()
    snapshot(groups={group: runtime.GroupInfo(group, "g", True, {})}, superusers=frozenset({OWNER}))
    offered: list[set[str]] = []

    def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        offered.append({tool.name for tool in info.function_tools})
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"mode": "reply", "text": "好"})])

    def model(task: str, **_: object) -> ResolvedModel:
        return ResolvedModel(task, streaming_model(respond), {}, UsageLimits(), "test")

    monkeypatch.setattr(ops_agent, "chat_model", model)
    qq = FakeQQ({"login": Login(BOT, "Yggdrasil"), "react": None}, self_id=BOT)
    mine = Message(41, group, Sender(BOT, "Yggdrasil"), 1760000000, [seg.text("发错了的一条")])
    try:
        m = incoming("ops 撤回", group_id=group, user_id=OWNER, self_id=BOT, message_id=42, to_me=True, reply=mine)
        await ops_agent.run_ops(qq, m, "撤回")
    finally:
        async with get_session() as s:
            await s.execute(delete(Invocation).where(Invocation.group_id == group))

    assert "recall_message" in offered[0]
