"""A running invocation in the console: its transcript and the row's numbers are written while the run goes."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest
from pydantic_ai import Agent, RunContext, Tool
from pydantic_ai.messages import ModelMessage, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from tests.support.groups import fresh_group
from tests.support.qq import FakeQQ
from tests.support.run import Script, answer, quiet_ports, resolved_model
from yggdrasil.core.settings import Settings
from yggdrasil.domain.transcript.capture import UNFINISHED, TranscriptRecorder, entries
from yggdrasil.domain.transcript.notes import TraceNotes
from yggdrasil.domain.transcript.schema import TextPart
from yggdrasil.domain.transcript.store import LiveWriter
from yggdrasil.llm.streaming import INVISIBLE_RUN, MeteredModel, drain_events
from yggdrasil.qq.model import Login
from yggdrasil.runs.agent.deps import Deps, Handles
from yggdrasil.runs.execution import record
from yggdrasil.runs.execution.runner import RunExecutor
from yggdrasil.runs.pipeline.reply import run_reply

GROUP, SELF, ALICE = fresh_group(), 10001, 20001
# The writer's intervals and the waits below pass on a simulated clock, in order: a slow machine changes nothing.
pytestmark = pytest.mark.looptime


async def test_the_console_follows_a_run_that_waits_on_a_tool() -> None:
    saves: list[tuple[bool, list[str]]] = []  # (live, what the transcript held)
    rows: list[tuple[str, int]] = []  # (status, input tokens) written to the invocation's row
    waiting, release = asyncio.Event(), asyncio.Event()

    async def save_invocation(
        _id: Any, recorder: TranscriptRecorder, notes: TraceNotes, _group: Any, *, live: bool = False
    ) -> None:
        kinds = [e.kind if e.kind != "tool" else f"tool:{e.name}" for e in entries(recorder, notes, live=live)]
        saves.append((live, kinds))

    async def progress_row(_id: Any, meta: record.Meta) -> None:
        rows.append(("running", meta.tokens_in))

    async def finish_row(_id: Any, status: str, _error: Any, meta: record.Meta, *_a: Any, **_k: Any) -> None:
        rows.append((status, meta.tokens_in))

    async def nothing(*_a: Any, **_k: Any) -> None:
        return None

    async def wait(_ctx: RunContext[Deps]) -> str:
        """Wait."""
        waiting.set()
        await release.wait()
        return "好了"

    settings = Settings()
    qq = FakeQQ({"login": Login(SELF, "Yggdrasil")}, self_id=SELF)
    ports = quiet_ports(
        progress_row=progress_row, finish_row=finish_row, save_transcript=save_invocation, live_interval_s=0.01
    )
    ex = RunExecutor(qq, "chat", settings, GROUP, user_id=ALICE, trigger_message_id=7, ports=ports)

    async def body() -> str:
        await ex.start_row("问个问题")
        return await run_reply(
            ex,
            model=resolved_model(Script(ToolCallPart("wait", {}), answer())),
            tools=[Tool(wait)],
            capabilities=[],
            instructions="",
            prompt="问个问题",
            deps=Deps(qq, GROUP, ALICE, settings, Handles(), "chat"),
            mod_text="问个问题",
        )

    async with asyncio.timeout(5):
        task = asyncio.create_task(ex.run(body, on_error=nothing))
        await waiting.wait()
        await asyncio.sleep(0.1)
        # The request and the model's tool call are there; the tool is still running, so it has no result yet.
        assert saves[-1] == (True, ["user", "request", "assistant"])
        assert rows[-1][0] == "running"
        assert rows[-1][1] > 0
        release.set()
        assert await task == "ok"
    assert saves[-1] == (False, ["user", "request", "assistant", "tool:wait", "assistant"])
    assert [live for live, _ in saves].count(False) == 1  # nothing is written after the final save
    assert rows[-1][0] == "ok"


async def test_live_writes_carry_the_latest_state_and_end_with_stop() -> None:
    state = {"step": 0}
    written: list[int] = []

    async def write() -> None:
        written.append(state["step"])

    live = LiveWriter(write, interval=0.05)
    state["step"] = 1
    live.poke()
    await asyncio.sleep(0.01)
    assert written == [1]
    for step in (2, 3, 4):  # a burst inside the interval is one write, of the last state
        state["step"] = step
        live.poke()
    await asyncio.sleep(0.15)
    assert written == [1, 4]
    state["step"] = 5
    live.poke()
    await live.stop()
    live.poke()
    await asyncio.sleep(0.1)
    assert written == [1, 4]


async def test_the_console_shows_an_answer_while_the_model_writes_it() -> None:
    # The prod case: one request wrote for 134 seconds and the console showed nothing but the request.
    writing, release = asyncio.Event(), asyncio.Event()
    changes: list[int] = []

    async def stream(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        yield "第一句，"
        writing.set()
        await release.wait()
        yield "第二句。"

    recorder, notes = TranscriptRecorder(on_change=lambda: changes.append(1)), TraceNotes()
    model = MeteredModel(FunctionModel(stream_function=stream), task="chat", label="test", display="test")
    async with asyncio.timeout(5):
        task = asyncio.create_task(Agent(model, capabilities=[recorder]).run("在吗", event_stream_handler=drain_events))
        await writing.wait()
        await asyncio.sleep(0.1)
        seen = len(changes)
        so_far = entries(recorder, notes, live=True)[-1]
        assert (so_far.kind, so_far.partial) == ("assistant", True)
        assert [p.text for p in so_far.parts if isinstance(p, TextPart)] == ["第一句，"]
        # What a save that is not live holds: no half answer.
        assert [e.kind for e in entries(recorder, notes)] == ["user", "request"]
        release.set()
        await task
    done = entries(recorder, notes)[-1]
    assert (done.kind, done.partial) == ("assistant", None)
    assert [p.text for p in done.parts if isinstance(p, TextPart)] == ["第一句，第二句。"]
    assert len(changes) > seen  # the rest of the answer was a change too


async def test_what_the_model_had_written_stays_when_its_request_is_cut_off() -> None:
    # A run stopped or failed while the model writes: the half answer the console was showing is what one wants
    # to read afterwards.
    writing = asyncio.Event()

    async def stream(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        yield "第一句，"
        writing.set()
        await asyncio.Event().wait()

    recorder, notes = TranscriptRecorder(), TraceNotes()
    model = MeteredModel(FunctionModel(stream_function=stream), task="chat", label="test", display="test")
    async with asyncio.timeout(5):
        task = asyncio.create_task(Agent(model, capabilities=[recorder]).run("在吗", event_stream_handler=drain_events))
        await writing.wait()
        await asyncio.sleep(0.1)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    left = entries(recorder, notes)[-1]
    assert (left.kind, left.partial, left.finish) == ("assistant", None, UNFINISHED)
    assert [p.text for p in left.parts if isinstance(p, TextPart)] == ["第一句，"]


async def test_an_answer_ended_for_invisible_characters_says_so_in_the_transcript() -> None:
    async def stream(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        yield "\u200b" * (INVISIBLE_RUN + 50)
        raise AssertionError("the answer was ended")

    recorder, notes = TranscriptRecorder(), TraceNotes()
    model = MeteredModel(FunctionModel(stream_function=stream), task="chat", label="test", display="test")
    await Agent(model, capabilities=[recorder]).run("在吗", event_stream_handler=drain_events)

    shown = entries(recorder, notes)
    assert [e.kind for e in shown] == ["user", "request", "assistant", "event"]
    assert "不可见字符" in (shown[-1].text or "")
