"""``SandboxdWorkspace.exec(once=True)``: commands that must not run twice (``sh`` / ``py`` runs, job starts, writes
into omp's stdin) are retried only while the connection is not established, never after they were sent."""

from collections.abc import Callable
from typing import Any, cast

import grpc
import pytest

from tests.sandbox.helpers import Executed, FakeChannel
from tests.sandbox.helpers import direct_workspace as workspace
from tests.support.agent import run_ctx
from yggdrasil.agent.tools.sandbox import sh
from yggdrasil.sandbox import SandboxToolError
from yggdrasil.sandbox import backend as backend_mod
from yggdrasil.sandbox.backend import UNKNOWN_OUTCOME
from yggdrasil.settings import Settings


def unavailable() -> grpc.aio.AioRpcError:
    return grpc.aio.AioRpcError(grpc.StatusCode.UNAVAILABLE, grpc.aio.Metadata(), grpc.aio.Metadata(), "reset")


class FakeStub:
    """Execute: ``fail(argv)`` decides per command whether the connection drops (UNAVAILABLE)."""

    def __init__(self, fail: Callable[[list[str]], bool]) -> None:
        self.fail = fail
        self.calls: list[list[str]] = []

    async def Execute(self, request: Any, **_: Any) -> Executed:
        argv = list(request.config.command)
        self.calls.append(argv)
        if self.fail(argv):
            raise unavailable()
        return Executed(0)


@pytest.fixture(autouse=True)
def fast_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend_mod, "_RETRY_DELAYS", (0.0, 0.0))
    monkeypatch.setattr(backend_mod, "_READY_WAIT", 0.01)


async def test_once_is_not_resent_after_the_connection_drops() -> None:
    stub = FakeStub(lambda argv: True)
    ws = workspace(stub, FakeChannel())
    with pytest.raises(SandboxToolError, match="结果未知"):
        await ws.exec(["/opt/ygg/ygg", "sh", "start", "/workspace/.ygg/jobs/x"], once=True)
    assert len(stub.calls) == 1


async def test_idempotent_helpers_are_still_retried() -> None:
    stub = FakeStub(lambda argv: True)
    ws = workspace(stub, FakeChannel())
    with pytest.raises(SandboxToolError, match="连不上"):
        await ws.exec(["cat", "/workspace/a"])
    assert len(stub.calls) == 3  # two retries


async def test_once_waits_for_the_connection_and_never_sends_while_down() -> None:
    stub = FakeStub(lambda argv: False)
    channel = FakeChannel(ready=False)
    ws = workspace(stub, channel)
    with pytest.raises(SandboxToolError, match="连不上"):
        await ws.exec(["/opt/ygg/ygg", "rpc", "send", "/d", "--json", "{}"], once=True)
    assert stub.calls == []
    assert channel.waits == 3  # retried while not even connected


async def test_sh_reports_an_unknown_outcome_instead_of_running_twice() -> None:
    stub = FakeStub(lambda argv: argv[:3] == ["/opt/ygg/ygg", "sh", "run"])
    ws = workspace(stub, FakeChannel())
    settings = Settings.model_validate({"moderation": {"enabled": False}})
    session = cast(Any, type("S", (), {"backend": ws})())
    text = str(await sh(run_ctx(group_id=10001, settings=settings, sandbox=session), "touch /workspace/once"))
    assert UNKNOWN_OUTCOME in text
    assert sum(1 for argv in stub.calls if argv[:3] == ["/opt/ygg/ygg", "sh", "run"]) == 1
