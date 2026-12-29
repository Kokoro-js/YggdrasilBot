"""Status reactions on the trigger message: QQ shows the requester a gray tip for each one, so a request gets
"received" right away, and a result reaction only when no message carries the outcome."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest
from pydantic_ai.exceptions import ContentFilterError
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter, ModelResponse, ThinkingPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from tests.support.groups import fresh_group
from tests.support.qq import FakeQQ, incoming
from tests.support.run import CHAT, answer, quiet_ports, without_database
from yggdrasil.core.settings import Settings
from yggdrasil.llm.errors import describe
from yggdrasil.qq.model import Login
from yggdrasil.runs.pipeline import invoke

GROUP, SELF, ALICE = fresh_group(), 10001, 20001
TRIGGER = 7
SILENT = ToolCallPart("final_result", {"mode": "silent", "silent_reason": "不是在问我"})
REASON = "This request triggered restrictions on violative cyber content."


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    without_database(monkeypatch)


def refused() -> ContentFilterError:
    """What pydantic-ai raises for Anthropic's stop_reason=refusal: the whole response dumped as the error's body,
    the thinking signature ahead of the reason."""
    response = ModelResponse(
        parts=[ThinkingPart("想到一半", signature="s" * 3000)],
        finish_reason="content_filter",
        provider_details={"finish_reason": "refusal", "refusal": REASON, "refusal_category": "cyber"},
    )
    body = ModelMessagesTypeAdapter.dump_json([response]).decode()
    return ContentFilterError("Content filter triggered. Finish reason: 'refusal'", body=body)


class Run:
    """A chat run in a group; its model takes ``think_s``, then gives ``outcome`` or raises it."""

    def __init__(self, outcome: ToolCallPart | Exception, *, think_s: float = 0) -> None:
        self.reactions: list[str] = []
        self.qq = FakeQQ({"login": Login(SELF, "Yggdrasil")}, self_id=SELF)

        async def stream(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
            await asyncio.sleep(think_s)
            if isinstance(outcome, Exception):
                raise outcome
            yield {0: DeltaToolCall(name=outcome.tool_name, json_args=outcome.args_as_json_str())}

        async def react(_qq: Any, _group_id: int | None, _message_id: int, emoji: str) -> None:
            self.reactions.append(emoji)

        self.ports = quiet_ports(FunctionModel(stream_function=stream), react=react)

    async def go(self, **interaction: Any) -> str:
        m = incoming("问个问题", group_id=GROUP, user_id=ALICE, self_id=SELF, message_id=TRIGGER, to_me=True)
        settings = Settings.model_validate({"interaction": interaction})
        async with asyncio.timeout(30):
            return await invoke.Invocator(self.qq, m, CHAT, "chat", "", settings, GROUP, ports=self.ports).run()


async def test_a_sent_answer_adds_only_received() -> None:
    run = Run(answer())
    assert await run.go() == "ok"
    assert len(run.qq.called("send_forward")) == 1
    assert run.reactions == [Settings().interaction.received_emoji]  # no "done" on top of the answer itself


async def test_an_outcome_without_a_message_gets_its_reaction() -> None:
    cfg = Settings().interaction
    silent = Run(SILENT)
    assert await silent.go() == "silent"
    assert silent.reactions == [cfg.received_emoji, cfg.silent_emoji]

    failed = Run(RuntimeError("boom"))
    assert await failed.go() == "failed"
    assert failed.reactions == [cfg.received_emoji, cfg.failure_emoji]


@pytest.mark.looptime  # the loop's clock is simulated: seconds below pass at once, in order
async def test_a_run_still_working_after_slow_after_s_says_so_once() -> None:
    cfg = Settings().interaction
    slow = Run(answer(), think_s=8)
    assert await slow.go(slow_after_s=5) == "ok"
    assert slow.reactions == [cfg.received_emoji, cfg.slow_emoji]

    quick = Run(answer())
    assert await quick.go(slow_after_s=5) == "ok"
    await asyncio.sleep(10)  # the timer is cancelled once the answer is in, not left to fire after it went out
    assert quick.reactions == [cfg.received_emoji]


async def test_a_refusal_tells_the_chat_why_instead_of_a_failure_reaction() -> None:
    cfg = Settings().interaction
    told = Run(refused())
    assert await told.go() == "failed"
    [sent] = told.qq.called("send")
    texts = [s["data"]["text"] for s in sent["segments"] if s["type"] == "text"]
    assert texts == [f"模型拒绝了这个请求（cyber）：{REASON}"]
    assert told.reactions == [cfg.received_emoji]  # the message is the outcome

    quiet = Run(refused())
    assert await quiet.go(refusal_notice=False) == "failed"
    assert quiet.qq.called("send") == []
    assert quiet.reactions == [cfg.received_emoji, cfg.failure_emoji]


def test_a_recorded_error_leads_with_the_reason() -> None:
    # The first 1000 characters are what an invocation keeps.
    assert describe(refused())[:1000] == (
        "ContentFilterError: Content filter triggered. Finish reason: 'refusal'\n"
        f"refusal_category: cyber\nrefusal: {REASON}"
    )
    every_model_failed = ExceptionGroup("All models failed", [TimeoutError("primary timed out"), refused()])
    assert describe(every_model_failed).splitlines()[:2] == [
        "ExceptionGroup: All models failed",
        "- TimeoutError: primary timed out",
    ]
    assert REASON in describe(every_model_failed)
    assert describe(ValueError("plain")) == "ValueError: plain"
