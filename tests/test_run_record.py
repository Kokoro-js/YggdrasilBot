"""What a run leaves in the database (``execution.record``), whatever becomes of the run."""

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from tests.support.groups import fresh_group
from tests.support.qq import FakeQQ
from tests.support.run import quiet_ports
from yggdrasil.core.db.models import Invocation
from yggdrasil.core.db.session import get_session
from yggdrasil.core.settings import Settings
from yggdrasil.runs.execution.record import fail_stale_running
from yggdrasil.runs.execution.runner import RunExecutor

GROUP, ALICE = fresh_group(), 20001


async def test_a_run_is_recorded_even_when_billing_it_fails() -> None:
    finished: list[str] = []

    async def finish_row(_id: Any, status: str, *_a: Any, **_k: Any) -> None:
        finished.append(status)

    async def add_tokens(*_a: Any) -> None:
        raise RuntimeError("redis down")

    ports = quiet_ports(finish_row=finish_row, add_tokens=add_tokens)
    ex = RunExecutor(FakeQQ(), "chat", Settings(), GROUP, user_id=ALICE, trigger_message_id=10, ports=ports)
    ex.meta.tokens_in = 120

    async def body() -> str:
        await ex.start_row("hi")
        return await ex.finish("ok", None)

    async def on_error(exc: Exception) -> None:
        raise exc

    assert await ex.run(body, on_error=on_error, react_received=False, slow_timer=False) == "ok"
    assert finished == ["ok"]


@pytest.mark.db
async def test_a_row_left_running_by_a_killed_process_is_failed() -> None:
    now = datetime.now(UTC)
    old, fresh = (
        Invocation(group_id=GROUP, user_id=ALICE, handler="chat", status="running", created_at=now - ago)
        for ago in (timedelta(hours=2), timedelta(minutes=1))
    )
    async with get_session() as s:
        s.add_all([old, fresh])

    assert await fail_stale_running(older_than=timedelta(minutes=30)) == 1

    async with get_session() as s:
        rows = [await s.get_one(Invocation, row.id) for row in (old, fresh)]
    assert [(row.status, bool(row.error)) for row in rows] == [("failed", True), ("running", False)]
