"""Phase 3 tests: :class:`RunExecutor` + :class:`RunPorts`, M3 crash recovery, and ops M8/M9/M10 + recall."""

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from pydantic_ai import RunContext
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage, UsageLimits
from sqlalchemy import delete

from tests.support.groups import fresh_group
from tests.support.models import streaming_model
from tests.support.qq import FakeQQ, incoming
from yggdrasil import runtime
from yggdrasil.agent.budget import SPENT
from yggdrasil.agent.deps import Deps, Handles, OpsState, QuotedMessage
from yggdrasil.db.models import Invocation
from yggdrasil.db.session import get_session
from yggdrasil.execution import recalls
from yggdrasil.execution.record import Meta, fail_stale_running
from yggdrasil.execution.runner import RunExecutor, RunPorts
from yggdrasil.kv import redis_client
from yggdrasil.llm.registry import ResolvedModel
from yggdrasil.moderation.guard import Verdict
from yggdrasil.ops import agent as ops_agent
from yggdrasil.ops import panel
from yggdrasil.ops import tools as ops_tools_mod
from yggdrasil.qq.model import Login
from yggdrasil.settings import Settings

OWNER, BOT = 48101, 10002


async def test_run_executor_finishes_db_row_even_when_redis_token_billing_fails_m3() -> None:
    """M3: ``finish_row`` executes before ``add_tokens`` and Redis failure does not prevent DB completion."""
    events: list[str] = []
    row_id = uuid4()

    async def start_row(**_k: object) -> UUID:
        events.append("start")
        return row_id

    async def finish_row(inv_id: UUID, status: str, *_a: object, **_k: object) -> None:
        assert inv_id == row_id
        events.append(f"finish:{status}")

    async def add_tokens(_group_id: int | None, tokens: int) -> None:
        events.append(f"tokens:{tokens}")
        raise RuntimeError("redis down")

    async def noop(*_a: object, **_k: object) -> None:
        return None

    async def skip_mod(stage: str, *_a: object, **_k: object) -> Verdict:
        return Verdict(stage, "Skipped", 0.0)

    ports = RunPorts(
        moderate=skip_mod,
        react=noop,
        start_row=start_row,
        finish_row=finish_row,
        save_transcript=noop,
        keep_images=noop,
        add_tokens=add_tokens,
    )
    qq = FakeQQ(self_id=BOT)
    ex = RunExecutor(qq, "chat", Settings(), fresh_group(), user_id=OWNER, trigger_message_id=10, ports=ports)
    ex.meta.tokens_in = 120
    ex.meta.tokens_out = 30

    async def body() -> str:
        await ex.start_row("hi")
        await ex.finish("ok", None)
        return "ok"

    status = await ex.run(body, on_error=noop, react_received=False, slow_timer=False)
    assert status == "ok"
    assert events == ["start", "finish:ok", "tokens:150"]


@pytest.mark.db
async def test_fail_stale_running_marks_only_old_running_rows_m3() -> None:
    group = fresh_group()
    old_id, fresh_id = uuid4(), uuid4()
    now = datetime.now(UTC)
    async with get_session() as s:
        s.add(
            Invocation(
                id=old_id,
                group_id=group,
                user_id=OWNER,
                handler="chat",
                trigger_qq_message_id=1,
                request_text="stale",
                status="running",
                created_at=now - timedelta(hours=2),
            )
        )
        s.add(
            Invocation(
                id=fresh_id,
                group_id=group,
                user_id=OWNER,
                handler="chat",
                trigger_qq_message_id=2,
                request_text="fresh",
                status="running",
                created_at=now - timedelta(minutes=1),
            )
        )
    try:
        updated = await fail_stale_running(older_than=timedelta(minutes=30))
        assert updated >= 1
        async with get_session() as s:
            old = await s.get(Invocation, old_id)
            fresh = await s.get(Invocation, fresh_id)
        assert old is not None
        assert old.status == "failed"
        assert old.error
        assert fresh is not None
        assert fresh.status == "running"
    finally:
        async with get_session() as s:
            await s.execute(delete(Invocation).where(Invocation.id.in_([old_id, fresh_id])))


async def test_ops_recalling_trigger_stops_run_and_records_cancelled(
    snapshot: Callable[..., runtime.Snapshot], monkeypatch: pytest.MonkeyPatch
) -> None:
    group = fresh_group()
    snapshot(groups={group: runtime.GroupInfo(group, "g", True, {})}, superusers=frozenset({OWNER}))
    streaming, release = asyncio.Event(), asyncio.Event()
    finished: list[tuple[str, str | None]] = []

    async def stream(_messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        streaming.set()
        await release.wait()
        yield {0: DeltaToolCall(name=info.output_tools[0].name, json_args='{"mode":"done"}')}

    def never(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
        raise AssertionError("streamed")

    def fake_model(task: str, **_: object) -> ResolvedModel:
        return ResolvedModel(task, FunctionModel(never, stream_function=stream), {}, UsageLimits(), "test")

    async def start_row(**_k: object) -> UUID:
        return uuid4()

    async def finish_row(_id: UUID, status: str, error: str | None, _meta: Meta, *_a: object, **_k: object) -> None:
        finished.append((status, error))

    async def noop(*_a: object, **_k: object) -> None:
        return None

    ports = RunPorts(
        react=noop,
        start_row=start_row,
        progress_row=noop,
        finish_row=finish_row,
        save_transcript=noop,
        keep_images=noop,
    )
    monkeypatch.setattr(ops_agent, "chat_model", fake_model)
    qq = FakeQQ({"login": Login(BOT, "Yggdrasil"), "react": None}, self_id=BOT)
    msg = incoming("ops 查一下", group_id=group, user_id=OWNER, self_id=BOT, message_id=99, to_me=True)

    task = asyncio.create_task(ops_agent.run_ops(qq, msg, "查一下", ports=ports))
    async with asyncio.timeout(5):
        await streaming.wait()
        assert recalls.recall(group, 99)
        outcome = await task
    assert outcome == "cancelled"
    assert finished == [("cancelled", "原消息已撤回")]


async def test_ops_soft_tool_budget_and_partial_action_error_reporting_m8(
    snapshot: Callable[..., runtime.Snapshot], monkeypatch: pytest.MonkeyPatch
) -> None:
    """M8: ops uses soft ``ToolBudget`` instead of crashing on ``tool_calls_limit``, and reports partial actions."""
    snapshot(superusers=frozenset({OWNER}))
    tool_returns: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [p.content for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]
        tool_returns[:] = [str(r) for r in returns]
        if len(returns) < 2:
            return ModelResponse(parts=[ToolCallPart("api_reference", {"area": "settings"})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"mode": "reply", "text": "查完了"})])

    def fake_model(task: str, **_: object) -> ResolvedModel:
        return ResolvedModel(
            task, streaming_model(respond), {}, UsageLimits(request_limit=5, tool_calls_limit=1), "test"
        )

    async def start_row(**_k: object) -> UUID:
        return uuid4()

    async def noop(*_a: object, **_k: object) -> None:
        return None

    ports = RunPorts(
        react=noop,
        start_row=start_row,
        progress_row=noop,
        finish_row=noop,
        save_transcript=noop,
        keep_images=noop,
    )
    monkeypatch.setattr(ops_agent, "chat_model", fake_model)
    qq = FakeQQ({"login": Login(BOT, "Yggdrasil")}, self_id=BOT)
    msg = incoming("查设置", group_id=None, user_id=OWNER, self_id=BOT, message_id=101)
    outcome = await ops_agent.run_ops(qq, msg, "查设置", ports=ports)
    assert outcome == "reply"
    assert len(tool_returns) == 2
    assert tool_returns[1] == SPENT

    # Partial actions before an exception are surfaced in the error reply.
    def explode(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if any(isinstance(p, ToolReturnPart) for m in messages for p in m.parts):
            raise RuntimeError("boom after write")
        return ModelResponse(parts=[ToolCallPart("dummy_write", {})])

    async def dummy_write(ctx: RunContext[Deps]) -> str:
        ctx.deps.actions.append("改了设置")
        return "ok"

    from pydantic_ai import Tool

    monkeypatch.setattr(
        ops_agent,
        "chat_model",
        lambda task, **_: ResolvedModel(task, streaming_model(explode), {}, UsageLimits(request_limit=5), "test"),
    )
    monkeypatch.setattr(ops_agent, "ops_tools", lambda _deps: [Tool(dummy_write, name="dummy_write")])
    qq2 = FakeQQ({"login": Login(BOT, "Yggdrasil")}, self_id=BOT)
    outcome2 = await ops_agent.run_ops(qq2, msg, "改设置", ports=ports)
    assert outcome2 == "failed"
    sent = [
        "".join(str(s["data"].get("text", "")) for s in c["segments"] if s["type"] == "text")
        for c in qq2.called("send")
    ]
    assert sent
    assert "改了设置" in sent[-1]
    assert "boom after write" in sent[-1]


async def test_ops_hold_self_pins_targets_m9_and_failed_undo_keeps_stack_m10(
    snapshot: Callable[..., runtime.Snapshot], monkeypatch: pytest.MonkeyPatch
) -> None:
    """M9: hold_self tools resolve target before holding; M10: failed undo keeps the Redis undo entry; A6: timing."""
    group = fresh_group()
    snapshot(groups={group: runtime.GroupInfo(group, "g", True, {})}, superusers=frozenset({OWNER}))

    # M9: decide_review with ask_first=True resolves R42 from quoted message BEFORE holding.
    deps = Deps(
        FakeQQ(self_id=BOT),
        group,
        OWNER,
        Settings(),
        Handles(),
        "chat",
        ops=OpsState(quoted=QuotedMessage(10, True, "审核通知 R42 请确认"), ask_first=True),
    )
    ctx: RunContext[Deps] = RunContext(deps=deps, model=TestModel(), usage=RunUsage())
    res = await ops_tools_mod.decide_review(ctx, "approve")
    assert res.startswith("[待确认]")
    assert "R42" in res
    held = await panel.held(OWNER)
    assert held is not None
    items = json.loads(held)
    assert items[-1]["tool"] == "decide_review"
    assert items[-1]["args"]["review_id"] == 42
    await panel.release(OWNER, held)
    # A6: tool execution duration recorded in deps.tool_seconds.
    assert "decide_review" in deps.tool_seconds
    assert deps.tool_seconds["decide_review"] >= 0.0

    # M10: undo_last_change peeks first; if the inverse write raises, the undo entry stays in Redis.
    key = f"ygg:ops:undo:{OWNER}"
    await redis_client().delete(key)
    entry = json.dumps({"label": "测试修改", "kind": "settings", "group_id": None, "doc": {}})
    await redis_client().lpush(key, entry)  # pyright: ignore[reportGeneralTypeIssues]

    async def fail_put(*_a: object, **_k: object) -> None:
        raise RuntimeError("db write failed")

    monkeypatch.setattr(ops_tools_mod.settings_store, "put_global_settings", fail_put)
    ops_deps = Deps(FakeQQ(self_id=BOT), None, OWNER, Settings(), Handles(), "ops", ops=OpsState())
    ops_ctx: RunContext[Deps] = RunContext(deps=ops_deps, model=TestModel(), usage=RunUsage())
    try:
        err = await ops_tools_mod.undo_last_change(ops_ctx)
        assert "db write failed" in err
        # Entry was NOT popped from the undo stack because the inverse failed!
        remaining = await redis_client().lindex(key, 0)  # pyright: ignore[reportGeneralTypeIssues]
        assert remaining == entry
    finally:
        await redis_client().delete(key)
