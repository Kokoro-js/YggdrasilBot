"""record_feedback: what a member says about the bot becomes a row for its maintainers, and a private message to the
superusers."""

import asyncio
from collections.abc import Callable
from typing import Any

import pytest
from pydantic_ai.messages import ToolCallPart
from sqlalchemy import select

from tests.support.agent import run_ctx
from tests.support.db import insert_message
from tests.support.groups import fresh_group
from tests.support.qq import FakeQQ, incoming
from tests.support.run import CHAT, Script, quiet_ports
from tests.support.run import answer as reply
from yggdrasil.core import runtime
from yggdrasil.core.db.models import Feedback, Invocation
from yggdrasil.core.db.session import get_session
from yggdrasil.core.settings import Settings
from yggdrasil.qq.model import Login, Message, Sender
from yggdrasil.qq.segments import text as text_seg
from yggdrasil.runs.agent.tools import feedback
from yggdrasil.runs.pipeline import invoke

pytestmark = pytest.mark.db

GROUP, BOT, ALICE, BOB, OWNER = fresh_group(), 10002, 20001, 20002, 30001


@pytest.fixture(autouse=True)
def _owner(snapshot: Callable[..., runtime.Snapshot]) -> None:
    snapshot(superusers=frozenset({OWNER}))


async def _stored() -> list[Feedback]:
    async with get_session() as s:
        return list(await s.scalars(select(Feedback).order_by(Feedback.id)))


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


async def test_remarks_recorded_side_by_side_share_the_cap() -> None:
    ctx = run_ctx(qq=FakeQQ(), group_id=GROUP, user_id=ALICE, request_text="太慢了")
    calls = [feedback.record_feedback(ctx, "bug", f"问题 {i}", "太慢了") for i in range(feedback.MAX_PER_RUN + 2)]
    results = [str(result) for result in await asyncio.gather(*calls)]
    assert sum("不用再记" in result for result in results) == 2
    assert len(await _stored()) == feedback.MAX_PER_RUN


async def _reply_to_an_answer(script: Script, words: str, answer: int, **tools: Any) -> tuple[invoke.Invocator, FakeQQ]:
    """ALICE replies ``words`` to the bot's message ``answer``; the chat run's ``tools`` settings are as given."""
    qq = FakeQQ({"login": Login(BOT, "Yggdrasil")}, self_id=BOT)
    quoted = Message(answer, GROUP, Sender(BOT, "Yggdrasil"), 1760000000, [text_seg("总结")])
    m = incoming(words, group_id=GROUP, user_id=ALICE, self_id=BOT, message_id=answer + 1, to_me=True, reply=quoted)
    settings = Settings.model_validate({"moderation": {"enabled": False}, "tools": tools})
    ports = quiet_ports(script, rows=True)
    inv = invoke.Invocator(qq, m, CHAT, "chat", words, settings, GROUP, ports=ports)
    assert await inv.run() == "ok"
    return inv, qq


async def test_a_remark_in_reply_to_an_answer_names_that_answer() -> None:
    """Through the pipeline: the model hears a complaint in a reply to one of the bot's messages and records it."""
    answer = 5001
    remark = {"kind": "answer", "summary": "说上一条总结漏了重点", "quote": "你这总结漏了最重要的一条"}
    script = Script(ToolCallPart("record_feedback", remark), reply("plain", "记下了，抱歉"))
    inv, qq = await _reply_to_an_answer(script, "你这总结漏了最重要的一条", answer)

    assert "record_feedback" in script.tools[0]  # on unless switched off
    assert "record_feedback" in script.instructions[0]
    [row] = await _stored()
    assert (row.about_qq_message_id, row.invocation_id, row.user_id) == (answer, inv.exec.invocation_id, ALICE)
    assert [to for to, _ in _told(qq)] == [OWNER]


async def test_switched_off_a_run_has_no_tool_for_it_and_is_not_told_to_record() -> None:
    script = Script(reply("plain", "抱歉，我再看看"))
    _, qq = await _reply_to_an_answer(script, "你这总结漏了最重要的一条", 5101, feedback=False)

    assert "recall_message" in script.tools[0]  # the other action tool stays
    assert "record_feedback" not in script.tools[0]
    assert "record_feedback" not in script.instructions[0]
    assert await _stored() == []
    assert _told(qq) == []
