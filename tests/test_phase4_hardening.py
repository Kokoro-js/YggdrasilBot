"""Phase 4 regression tests: M11, M12, M20, M21, M24, M25, M29, and M34."""

import asyncio
from datetime import UTC, datetime
from typing import Any, Self

import fakeredis.aioredis
import pytest
from pydantic_ai import Agent, RunContext
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage, UsageLimits

from tests.support.groups import fresh_group
from tests.support.models import streaming_model
from tests.support.qq import FakeQQ
from yggdrasil import runtime
from yggdrasil.agent import bridge as agent_bridge
from yggdrasil.agent.deps import Deps, Handles
from yggdrasil.agent.tools import feedback as feedback_mod
from yggdrasil.llm import registry
from yggdrasil.llm.errors import note_fallback
from yggdrasil.llm.streaming import RUN_STATS, MeteredModel, RunStats, drain_events
from yggdrasil.pipeline import reply as reply_flow
from yggdrasil.relay.grants import Grant, ToolScope
from yggdrasil.sandbox.job_model import Job
from yggdrasil.sandbox.job_ops import clean_output
from yggdrasil.sandbox.records import LEASE_TTL_S, Records
from yggdrasil.sandbox.state import Mapping
from yggdrasil.schema import ModelCaps
from yggdrasil.settings import Settings, effective_settings


def test_clean_output_strips_nul_bytes_m21() -> None:
    assert clean_output(b"hello\x00world\x1b[31m!\x1b[0m\nfoo\rbar\x00") == "helloworld!\nbar"


def test_effective_settings_replaces_map_fields_without_resurrecting_defaults_m34() -> None:
    defaults = Settings()
    assert defaults.moderation.category_rules  # default category rules exist

    # Deleting all default moderation category rules persists instead of being merged back from defaults.
    cleared = effective_settings({"moderation": {"category_rules": {}}}, None)
    assert cleared.moderation.category_rules == {}
    # Sibling BaseModel fields in moderation still inherit defaults.
    assert cleared.moderation.enabled == defaults.moderation.enabled

    # Partial nested BaseModel overrides still merge field-by-field.
    toggled = effective_settings({"moderation": {"enabled": False}}, None)
    assert toggled.moderation.enabled is False
    assert toggled.moderation.category_rules == defaults.moderation.category_rules


def test_route_limits_override_settings_budget_and_total_tokens_m24() -> None:
    settings = Settings()
    default_budget = reply_flow.budget_for(settings, has_sandbox=False, route_limits={})
    assert default_budget.requests == settings.tools.request_limit
    assert default_budget.tool_calls == settings.tools.tool_calls_limit
    assert reply_flow.usage_limits_for(default_budget, {}).total_tokens_limit is None

    overridden = reply_flow.budget_for(
        settings,
        has_sandbox=False,
        route_limits={"request_limit": 25, "tool_calls_limit": 30, "total_tokens_limit": 90000},
    )
    assert overridden.requests == 25
    assert overridden.tool_calls == 30
    limits = reply_flow.usage_limits_for(
        overridden, {"request_limit": 25, "tool_calls_limit": 30, "total_tokens_limit": 90000}
    )
    assert limits == UsageLimits(request_limit=25, total_tokens_limit=90000)


def test_served_skips_disabled_primary_provider_m25() -> None:
    disabled = runtime.ProviderInfo(
        id=1,
        name="p",
        base_url="https://api.example.com/v1",
        api_key=None,
        headers={},
        models=("claude-opus-5-5",),
        enabled=False,
        api_format="anthropic",
        caps={
            "claude-opus-5-5": ModelCaps(
                catalog_id="anthropic/claude-opus-5-5", vision=True, pdf=True, tools=True, reasoning=True
            )
        },
    )
    snap = runtime.Snapshot(
        providers={1: disabled},
        routes={"chat": runtime.Route("chat", 1, "claude-opus-5-5", {}, None, None, {})},
    )
    assert not registry.pins("chat", snap)
    assert not registry.sees_images("chat", snap)


async def test_metered_model_records_actual_fallback_label_in_run_stats_m25() -> None:
    def fail(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise ModelAPIError("primary", "upstream 503")

    def ok(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart("hello from backup")])

    primary = MeteredModel(streaming_model(fail), task="chat", label="p1/primary", display="Primary")
    backup = MeteredModel(streaming_model(ok), task="chat", label="p2/backup", display="Backup")
    fb = FallbackModel(primary, backup, fallback_on=note_fallback)

    stats = RunStats()
    token = RUN_STATS.set(stats)
    try:
        agent: Agent[None, str] = Agent(fb)
        res = await agent.run("hi", event_stream_handler=drain_events)
    finally:
        RUN_STATS.reset(token)

    assert res.output == "hello from backup"
    assert stats.labels == ["p2/backup"]
    assert stats.models == ["Backup"]


async def test_parallel_record_feedback_respects_max_per_run_m11(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = asyncio.Event()
    inserts = 0

    async def slow_earlier(_deps: Deps) -> list[str]:
        await gate.wait()
        return []

    class _FakeSession:
        def add(self, row: Any) -> None:
            nonlocal inserts
            inserts += 1
            row.id = inserts

        async def flush(self) -> None:
            return None

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *_a: object) -> None:
            return None

    async def noop_notify(*_a: object, **_k: object) -> None:
        return None

    monkeypatch.setattr(feedback_mod, "_earlier", slow_earlier)
    monkeypatch.setattr(feedback_mod, "get_session", lambda: _FakeSession())
    monkeypatch.setattr(feedback_mod, "notify_admins", noop_notify)

    deps = Deps(FakeQQ(self_id=10001), fresh_group(), 20001, Settings(), Handles(), "chat", request_text="太慢了")
    ctx: RunContext[Deps] = RunContext(deps=deps, model=TestModel(), usage=RunUsage())

    async def _call(i: int) -> Any:
        return await feedback_mod.record_feedback(ctx, "bug", f"问题 {i}", "太慢了")

    tasks = [asyncio.create_task(_call(i)) for i in range(feedback_mod.MAX_PER_RUN + 2)]
    await asyncio.sleep(0)
    gate.set()
    results = await asyncio.gather(*tasks, return_exceptions=True)

    succeeded = [r for r in results if isinstance(r, str) and r.startswith("已记录")]
    rejected = [r for r in results if isinstance(r, str) and "已经记了" in r]
    assert len(succeeded) == feedback_mod.MAX_PER_RUN
    assert len(rejected) == 2
    assert inserts == feedback_mod.MAX_PER_RUN


async def test_detached_bridge_initializes_single_handles_under_concurrency_m12(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = asyncio.Event()
    loads = 0

    class _FakeRunner:
        async def get(self, job_id: str) -> Job:
            nonlocal loads
            loads += 1
            await gate.wait()
            return Job(
                id=job_id,
                group_id=fresh_group(),
                user_id=20001,
                trigger_message_id=None,
                invocation_id=None,
                request_text="",
                kind="command",
                title="t",
                spec="echo",
                workspace="w",
                claim="c",
                created_at=0.0,
                deadline=100.0,
                status="running",
            )

    monkeypatch.setattr(agent_bridge, "runner", lambda: _FakeRunner())
    monkeypatch.setattr(agent_bridge.qq_client, "connected", lambda: FakeQQ(self_id=10001))
    agent_bridge._DETACHED.clear()  # pyright: ignore[reportPrivateUsage]
    agent_bridge._DETACHED_LOCKS.clear()  # pyright: ignore[reportPrivateUsage]

    scope = ToolScope(tools=("web_search",), user_id=20001, invocation_id=None, limit=10)
    grant = Grant(
        group_id=fresh_group(),
        job_id="job-race-m12",
        models=(),
        max_input_tokens=0,
        max_output_tokens=0,
        expires_at=datetime.now(UTC).timestamp() + 300,
        scope=scope,
    )
    t1 = asyncio.create_task(agent_bridge._target(grant, scope))  # pyright: ignore[reportPrivateUsage]
    t2 = asyncio.create_task(agent_bridge._target(grant, scope))  # pyright: ignore[reportPrivateUsage]
    await asyncio.sleep(0)
    gate.set()
    a, b = await asyncio.gather(t1, t2)
    assert loads == 1
    assert a.deps.handles is b.deps.handles


async def test_expired_sandbox_lease_allows_reclaim_after_crash_m20() -> None:
    now = [1000.0]
    fake_redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    records = Records(lambda: fake_redis, clock=lambda: now[0])
    group = fresh_group()
    pending = Mapping(
        group_id=group,
        name="work",
        description="desc",
        claim="",
        sandbox=None,
        pod_ip="",
        created_at=now[0],
        last_used=now[0],
        expires_at=0.0,
        max_until=0.0,
    )
    await records.add_pending(pending)
    live = Mapping(
        group_id=group,
        name="work",
        description="desc",
        claim="claim-1",
        sandbox="sbx-1",
        pod_ip="10.0.0.1",
        created_at=now[0],
        last_used=now[0],
        expires_at=now[0] + 3600,
        max_until=now[0] + 7200,
        active=1,
    )
    assert await records.set_claim(live, lease_id="crashed-pod-1", ttl_s=60.0)
    # While the lease is live, the workspace is busy and cannot be destroyed as idle.
    loaded = await records.load(group, "work")
    assert loaded is not None
    assert loaded.active == 1
    assert await records.take_if_idle(loaded, max_active=0, mark_recreate=False, check_jobs=True, keep_record=True) == 0

    # Simulate a bot crash (no release_lease ever called): advancing past TTL makes active=0 and reclaimable!
    now[0] += LEASE_TTL_S + 1.0
    loaded_after = await records.load(group, "work")
    assert loaded_after is not None
    assert loaded_after.active == 0
    assert (
        await records.take_if_idle(loaded_after, max_active=0, mark_recreate=False, check_jobs=True, keep_record=True)
        == 1
    )
