"""Recalling the message that asked the bot stops the run before it answers; so does an admin from the console,
who also has the asker told."""

import asyncio
from collections.abc import Callable
from typing import Any
from uuid import uuid4

import pytest

from tests.support.groups import fresh_group
from tests.support.qq import FakeQQ, incoming
from tests.support.run import CHAT, HeldModel, answer, quiet_ports, without_database
from yggdrasil.core import runtime
from yggdrasil.core.settings import Settings
from yggdrasil.qq.model import Login
from yggdrasil.runs.agent import bridge
from yggdrasil.runs.execution import recalls, runner
from yggdrasil.runs.ops import agent as ops_agent
from yggdrasil.runs.pipeline import invoke

GROUP, SELF, ALICE = fresh_group(), 10001, 20001
TRIGGER = 7


class Run:
    """A chat run in a group, whose model writes until it is released."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, watch: recalls.Watch | None = None, **ports: Any) -> None:
        without_database(monkeypatch)
        self.model = HeldModel(answer().args_as_dict())
        self.reactions: list[str] = []
        self.qq = FakeQQ({"login": Login(SELF, "Yggdrasil")}, self_id=SELF)

        async def react(_qq: Any, _group_id: int | None, _message_id: int, emoji: str) -> None:
            self.reactions.append(emoji)

        m = incoming("问个问题", group_id=GROUP, user_id=ALICE, self_id=SELF, message_id=TRIGGER, to_me=True)
        ports = {"react": react, **ports}
        self.inv = invoke.Invocator(
            self.qq, m, CHAT, "chat", "", Settings(), GROUP, watch=watch, ports=quiet_ports(self.model.model, **ports)
        )

    async def start(self) -> "asyncio.Task[str]":
        task = asyncio.create_task(self.inv.run())
        async with asyncio.timeout(5):
            await self.model.streaming.wait()
        return task


async def test_recalling_the_trigger_stops_the_streaming_run(monkeypatch: pytest.MonkeyPatch) -> None:
    with recalls.watch(GROUP, TRIGGER) as watch:
        run = Run(monkeypatch, watch)
        task = await run.start()
        assert recalls.recall(GROUP, TRIGGER)
        async with asyncio.timeout(5):
            status = await task
    assert status == "cancelled"
    assert run.model.cancelled
    assert run.qq.called("send_forward") == []
    assert run.reactions == [Settings().interaction.received_emoji]  # the message is gone: nothing more is added to it


async def test_another_recall_leaves_the_run_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    with recalls.watch(GROUP, TRIGGER) as watch:
        run = Run(monkeypatch, watch)
        task = await run.start()
        assert not recalls.recall(GROUP, TRIGGER + 1)
        assert not recalls.recall(GROUP + 1, TRIGGER)
        run.model.release.set()
        async with asyncio.timeout(5):
            status = await task
    assert status == "ok"
    assert len(run.qq.called("send_forward")) == 1
    # Once the run is over, recalling its trigger finds nothing to stop.
    assert not recalls.recall(GROUP, TRIGGER)


async def test_an_admin_stopping_the_run_cancels_it_and_has_the_asker_told(monkeypatch: pytest.MonkeyPatch) -> None:
    invocation = uuid4()
    said: list[tuple[int | None, str]] = []
    finished: list[tuple[str, str | None]] = []
    closed: list[bool] = []

    async def close_run(_deps: Any) -> None:
        closed.append(not said)

    async def start_row(**_k: Any) -> Any:
        return invocation

    async def finish_row(_id: Any, status: str, error: str | None, *_a: Any, **_k: Any) -> None:
        finished.append((status, error))

    async def say(_qq: Any, *, group_id: int | None, text: str, **_k: Any) -> None:
        said.append((group_id, text))

    monkeypatch.setattr(bridge, "close_run", close_run)
    run = Run(monkeypatch, start_row=start_row, finish_row=finish_row, say=say)
    task = await run.start()
    assert runner.stop(invocation, "管理员在控制台终止", "这次回答被管理员终止了")
    async with asyncio.timeout(5):
        assert await task == "cancelled"
    assert closed == [True]  # its workspace code could call no more tools when the asker was told
    assert said == [(GROUP, "这次回答被管理员终止了")]
    assert finished == [("cancelled", "管理员在控制台终止")]
    assert not runner.stop(invocation, "再来一次")  # the run is over: nothing of it is left to stop


async def test_recalling_an_ops_instruction_stops_it(snapshot: Callable[..., runtime.Snapshot]) -> None:
    snapshot(superusers=frozenset({ALICE}))
    held = HeldModel({"mode": "done"})
    finished: list[tuple[str, str | None]] = []

    async def finish_row(_id: Any, status: str, error: str | None, *_a: Any, **_k: Any) -> None:
        finished.append((status, error))

    qq = FakeQQ({"login": Login(SELF, "Yggdrasil")}, self_id=SELF)
    m = incoming("ops 查一下", group_id=GROUP, user_id=ALICE, self_id=SELF, message_id=TRIGGER, to_me=True)
    ports = quiet_ports(held.model, finish_row=finish_row)
    task = asyncio.create_task(ops_agent.run_ops(qq, m, "查一下", ports=ports))
    async with asyncio.timeout(5):
        await held.streaming.wait()
        assert recalls.recall(GROUP, TRIGGER)
        assert await task == "cancelled"
    assert finished == [("cancelled", "原消息已撤回")]
