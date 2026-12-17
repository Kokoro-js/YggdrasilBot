"""record_feedback: what a member says about the bot becomes a row for its maintainers, and a private message to the
superusers (rows in the local database are removed afterwards)."""

from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo
from pydantic_ai.usage import UsageLimits
from sqlalchemy import delete, select

from tests.support.agent import run_ctx
from tests.support.db import insert_message
from tests.support.groups import fresh_group
from tests.support.models import streaming_model
from tests.support.qq import FakeQQ, incoming
from yggdrasil import runtime
from yggdrasil.agent.tools import feedback
from yggdrasil.db.models import Feedback, Invocation
from yggdrasil.db.models import Message as StoredMessage
from yggdrasil.db.session import get_session
from yggdrasil.llm.registry import ResolvedModel
from yggdrasil.moderation.guard import Verdict
from yggdrasil.pipeline import invoke
from yggdrasil.qq.model import Login, Message, Sender
from yggdrasil.qq.segments import text as text_seg
from yggdrasil.settings import Settings
from yggdrasil.triggers.index import Resolved

pytestmark = pytest.mark.db

GROUP, BOT, ALICE, BOB, OWNER = fresh_group(), 10002, 20001, 20002, 30001


@pytest.fixture(autouse=True)
async def _rows(snapshot: Callable[..., runtime.Snapshot]) -> AsyncIterator[None]:
    snapshot(superusers=frozenset({OWNER}))
    yield
    async with get_session() as s:
        await s.execute(delete(Feedback).where(Feedback.group_id == GROUP))
        await s.execute(delete(Invocation).where(Invocation.group_id == GROUP))
        await s.execute(delete(StoredMessage).where(StoredMessage.group_id == GROUP))


async def _stored() -> list[Feedback]:
    async with get_session() as s:
        return list(await s.scalars(select(Feedback).where(Feedback.group_id == GROUP).order_by(Feedback.id)))


def _told(qq: FakeQQ) -> list[tuple[int, str]]:
    """The private messages sent: (to whom, the text)."""
    sent = [call for call in qq.called("send") if call["group_id"] is None]
    return [(call["user_id"], "".join(s["data"]["text"] for s in call["segments"])) for call in sent]


SAID = "你这图画反了吧，快的那根明明是 3.14t"


async def test_a_remark_is_stored_and_the_superusers_are_told() -> None:
    run = Invocation(group_id=GROUP, user_id=ALICE, handler="chat", status="running")
    async with get_session() as s:
        s.add(run)
    qq = FakeQQ()
    ctx = run_ctx(
        qq=qq, group_id=GROUP, user_id=ALICE, invocation_id=str(run.id), answer_message_id=4242, request_text=SAID
    )

    # The quote is a stretch of the request, however the model spaced it.
    result = await feedback.record_feedback(ctx, "answer", " 上一条把两个版本的数据标反了 ", "你这图 画反了吧")

    [row] = await _stored()
    assert f"F{row.id}" in str(result)
    assert (row.user_id, row.invocation_id, row.about_qq_message_id) == (ALICE, run.id, 4242)
    assert (row.kind, row.summary, row.quote, row.status) == (
        "answer",
        "上一条把两个版本的数据标反了",
        "你这图 画反了吧",
        "open",
    )
    [(to, text)] = _told(qq)
    assert to == OWNER
    assert f"F{row.id}" in text
    assert "上一条把两个版本的数据标反了" in text
    assert str(GROUP) in text
    assert ctx.deps.actions == [f"feedback F{row.id}"]  # a remark with nothing to answer may end with mode=done


async def test_a_remark_made_a_few_messages_earlier_counts_as_said() -> None:
    """The one real remark of the first week: a wish in two messages, recorded when a third asked why it was not."""
    await insert_message(GROUP, "你能不能发音乐卡片", user_id=ALICE, qq_message_id=1)
    await insert_message(GROUP, "让你开发者做呢", user_id=ALICE, qq_message_id=2)
    qq = FakeQQ()
    ctx = run_ctx(qq=qq, group_id=GROUP, user_id=ALICE, request_text="不是读不到feedback tool吗")

    await feedback.record_feedback(ctx, "wish", "希望 bot 能发 QQ 音乐卡片", "你能不能发音乐卡片 / 让你开发者做呢")

    assert [row.status for row in await _stored()] == ["open"]
    assert len(_told(qq)) == 1


@pytest.mark.parametrize(
    ("summary", "quote"),
    [
        ("placeholder", ""),  # a call made to have a tool to call (prod, 2026-12-09)
        ("Bot 失误：误调了 sandbox_put", ""),  # the model reporting its own slip (same day)
        ("群友说 bot 很垃圾", "你好垃圾"),  # words of another member: the requester did not say them
        ("群友表示认可", "好"),  # one character is found in anything
        ("群友想要音乐卡片", "新名片怎么样 / 快做音乐卡片"),  # half said, half made up
    ],
)
async def test_a_call_whose_quote_the_requester_did_not_say_is_kept_without_telling_anyone(
    summary: str, quote: str
) -> None:
    await insert_message(GROUP, "你好垃圾", user_id=BOB)
    qq = FakeQQ()
    ctx = run_ctx(qq=qq, group_id=GROUP, user_id=ALICE, request_text="我的新名片怎么样，好不好")

    result = await feedback.record_feedback(ctx, "other", summary, quote)

    [row] = await _stored()  # kept: a real remark with a reworded quote must not be lost
    assert (row.summary, row.status) == (summary, "unverified")
    assert f"已记录（F{row.id}）" in str(result)  # nothing for the model to try again with
    assert _told(qq) == []


async def test_a_run_records_only_a_few_and_none_without_a_summary() -> None:
    qq = FakeQQ()
    ctx = run_ctx(qq=qq, group_id=GROUP, user_id=ALICE, request_text="想要功能 0，想要功能 1，还有功能 2")
    assert "summary 不能为空" in str(await feedback.record_feedback(ctx, "wish", "  ", "想要功能 0"))
    assert "已记录" in str(await feedback.record_feedback(ctx, "wish", "想要功能 0", "想要功能 0"))
    assert "已记录" in str(await feedback.record_feedback(ctx, "wish", "想要功能 1", "编的"))  # counts all the same
    refused = await feedback.record_feedback(ctx, "wish", "又一个", "还有功能 2")
    assert "不用再记" in str(refused)
    assert [(row.summary, row.status) for row in await _stored()] == [
        ("想要功能 0", "open"),
        ("想要功能 1", "unverified"),
    ]
    assert len(_told(qq)) == 1


async def _reply_to_an_answer(
    monkeypatch: pytest.MonkeyPatch,
    respond: Callable[[list[ModelMessage], AgentInfo], ModelResponse],
    words: str,
    answer: int,
    **tools: Any,
) -> tuple[invoke.Invocator, FakeQQ]:
    """ALICE replies ``words`` to the bot's message ``answer``; the chat run's model is ``respond`` and its
    ``tools`` settings are as given."""

    def chat_model(task: str, **_: Any) -> ResolvedModel:
        return ResolvedModel(task, streaming_model(respond), {}, UsageLimits(), "test")

    async def moderate(stage: str, *_a: Any, **_k: Any) -> Verdict:
        return Verdict(stage, "Skipped", 0.0)

    async def react(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(invoke, "chat_model", chat_model)
    monkeypatch.setattr(invoke, "moderate", moderate)
    monkeypatch.setattr(invoke, "react", react)
    qq = FakeQQ({"login": Login(BOT, "Yggdrasil")}, self_id=BOT)
    quoted = Message(answer, GROUP, Sender(BOT, "Yggdrasil"), 1760000000, [text_seg("总结")])
    m = incoming(words, group_id=GROUP, user_id=ALICE, self_id=BOT, message_id=answer + 1, to_me=True, reply=quoted)
    settings = Settings.model_validate({"moderation": {"enabled": False}, "tools": tools})
    resolved = Resolved("chat", 2, "", (), "quoted_or_self", 0, False)
    inv = invoke.Invocator(qq, m, resolved, "chat", words, settings, GROUP)
    assert await inv.run() == "ok"
    return inv, qq


async def test_a_remark_in_reply_to_an_answer_names_that_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Through the pipeline: the model hears a complaint in a reply to one of the bot's messages and records it."""
    answer = 5001

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert "record_feedback" in {tool.name for tool in info.function_tools}  # on unless switched off
        assert "record_feedback" in (info.instructions or "")
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            reply = {"mode": "plain", "sections": [{"content": "记下了，抱歉"}]}
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, reply)])
        args = {"kind": "answer", "summary": "说上一条总结漏了重点", "quote": "你这总结漏了最重要的一条"}
        return ModelResponse(parts=[ToolCallPart("record_feedback", args)])

    inv, qq = await _reply_to_an_answer(monkeypatch, respond, "你这总结漏了最重要的一条", answer)

    [row] = await _stored()
    assert (row.about_qq_message_id, row.invocation_id, row.user_id) == (answer, inv.invocation_id, ALICE)
    assert [to for to, _ in _told(qq)] == [OWNER]


async def test_switched_off_a_run_has_no_tool_for_it_and_is_not_told_to_record(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[AgentInfo] = []

    def respond(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(info)
        reply = {"mode": "plain", "sections": [{"content": "抱歉，我再看看"}]}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, reply)])

    _, qq = await _reply_to_an_answer(monkeypatch, respond, "你这总结漏了最重要的一条", 5101, feedback=False)

    [info] = seen
    offered = {tool.name for tool in info.function_tools}
    assert "recall_message" in offered  # the other action tool stays
    assert "record_feedback" not in offered
    assert "record_feedback" not in (info.instructions or "")
    assert await _stored() == []
    assert _told(qq) == []
