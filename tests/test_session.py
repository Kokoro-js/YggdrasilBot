"""A reply to one of the bot's answers continues that answer's conversation (``pipeline.session``)."""

from datetime import UTC, datetime, timedelta

import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    UserPromptPart,
)
from pydantic_ai.models.function import FunctionModel
from sqlalchemy import update

from tests.support.groups import fresh_group
from tests.support.qq import FakeQQ, incoming
from tests.support.run import CHAT, Script, answer, quiet_ports, resolved_model
from yggdrasil.core.db.models import Invocation, InvocationSession
from yggdrasil.core.db.session import get_session
from yggdrasil.core.schema import BotReply
from yggdrasil.core.settings import Settings
from yggdrasil.domain.transcript import store as transcripts
from yggdrasil.domain.transcript.capture import TranscriptRecorder, entries
from yggdrasil.domain.transcript.notes import TraceNotes
from yggdrasil.domain.transcript.schema import QQContextDisplay, QQMessage
from yggdrasil.llm.registry import Pinned, ResolvedModel
from yggdrasil.qq.model import Login, Message, Sender, Sent
from yggdrasil.qq.segments import text as text_seg
from yggdrasil.runs.agent.deps import Handles
from yggdrasil.runs.agent.skills import qq as qq_skill
from yggdrasil.runs.pipeline import invoke
from yggdrasil.runs.pipeline import session as sessions


async def test_a_continued_run_shows_only_its_own_turns() -> None:
    # The console shows this run's turns; the earlier ones belong to the earlier invocation.
    kept = [ModelRequest(parts=[UserPromptPart("看看")]), ModelResponse(parts=[TextPart("原文")])]
    recorder, notes = TranscriptRecorder(prior=kept, continued_from="inv-1"), TraceNotes()
    notes.context = QQContextDisplay(trigger=QQMessage(user_id=10001))
    script = Script(answer(text="接着说"))
    agent = Agent(FunctionModel(script), output_type=BotReply, instructions="规则", capabilities=[recorder])
    await agent.run("为什么", message_history=kept)

    shown = entries(recorder, notes)
    assert [e.kind for e in shown] == ["event", "system", "user", "request", "assistant"]
    assert "inv-1" in (shown[0].text or "")
    assert shown[2].display == notes.context
    assert shown[2].parts[0].text == "为什么"  # pyright: ignore[reportAttributeAccessIssue]


def test_handles_carry_over_and_keep_counting() -> None:
    handles = Handles()
    handles.add("forward", {"forward_id": "res-1"})
    handles.add("image", {"ref": "a.png"})
    restored = Handles.load(handles.dump())
    fwd = restored.get("fwd#1")
    assert fwd is not None
    assert fwd.data == {"forward_id": "res-1"}
    assert restored.add("image", {"ref": "a.png"}) == "img#1"
    assert restored.add("image", {"ref": "b.png"}) == "img#2"


@pytest.mark.db
async def test_only_a_recent_delivered_answer_is_continued() -> None:
    group_id, replied = fresh_group(), 5001
    messages = [ModelRequest(parts=[UserPromptPart("问题")]), ModelResponse(parts=[answer()])]
    handles = Handles()
    handles.add("forward", {"forward_id": "res-1"})
    setup = sessions.Setup("chat", "chat 的规则", ["read_url", "view_image"], sandbox=False, skills=["qq"])

    def answered(reply_qq_message_id: int, status: str) -> Invocation:
        return Invocation(
            group_id=group_id, user_id=10001, handler="chat", reply_qq_message_id=reply_qq_message_id, status=status
        )

    ok, held, stale = answered(replied, "ok"), answered(replied + 1, "review"), answered(replied + 2, "ok")
    async with get_session() as s:
        s.add_all([ok, held, stale])
    for inv in (ok, held, stale):
        await sessions.save(inv.id, setup, messages, handles, "ab12cd", 4242)
    async with get_session() as s:
        await s.execute(
            update(InvocationSession)
            .where(InvocationSession.invocation_id == stale.id)
            .values(created_at=datetime.now(UTC) - timedelta(hours=2))
        )
    found = await sessions.load(group_id, replied, timedelta(hours=1))
    assert found is not None
    assert (found.invocation_id, found.nonce, found.seen_message_id) == (ok.id, "ab12cd", 4242)
    assert found.setup == setup
    assert [type(m) for m in found.messages] == [ModelRequest, ModelResponse]
    assert found.handles.get("fwd#1") is not None
    assert await sessions.load(group_id, replied + 1, timedelta(hours=1)) is None  # held for review
    assert await sessions.load(group_id, replied + 2, timedelta(hours=1)) is None  # too old
    assert await sessions.load(group_id + 1, replied, timedelta(hours=1)) is None  # another group


@pytest.mark.db
async def test_a_reply_to_a_tldr_answer_goes_on_as_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    group_id, bot, alice = fresh_group(), 10002, 20001
    summary, answered = 5001, 6001
    settings = Settings.model_validate(
        {"moderation": {"enabled": False}, "privacy": {"capture_llm_content": True}, "tools": {"skills": ["qq"]}}
    )
    asked: list[tuple[str, Pinned | None]] = []
    script = Script(answer(), answer())

    def model(task: str, *, pinned: Pinned | None = None) -> ResolvedModel:
        asked.append((task, pinned))
        return resolved_model(script, task=task)

    monkeypatch.setattr(invoke, "pins", lambda _task: True)
    ports = quiet_ports(rows=True, model=model)

    async def reply_to(replied: int, sent: int, words: str) -> str:
        """Alice replies ``words`` to the bot's message ``replied``; the answer goes out as message ``sent``."""
        qq = FakeQQ({"login": Login(bot, "Yggdrasil"), "send_forward": Sent(sent, "res")}, self_id=bot)
        quoted = Message(replied, group_id, Sender(bot, "Yggdrasil"), 1760000000, [text_seg("总结")])
        m = incoming(
            words, group_id=group_id, user_id=alice, self_id=bot, message_id=sent + 1, to_me=True, reply=quoted
        )
        return await invoke.Invocator(qq, m, CHAT, "chat", words, settings, group_id, ports=ports).run()

    tldr = Invocation(group_id=group_id, user_id=alice, handler="tldr", reply_qq_message_id=summary, status="ok")
    async with get_session() as s:
        s.add(tldr)

    thought = ThinkingPart("先读原文", signature="sig", provider_name="anthropic")
    kept: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart("总结一下")]),
        ModelResponse(parts=[thought, answer(text="总结")]),
    ]
    was = sessions.Setup("tldr", "tldr 的规则", ["read_url", "recent_chat"], sandbox=False)
    await sessions.save(tldr.id, was, kept, Handles(), "ab12cd", None)

    assert await reply_to(summary, answered, "你现在什么状态") == "ok"
    declared = {"read_url", "recent_chat", "recall_message", "record_feedback"}
    base = Pinned(frozenset(declared), sessions.SWITCH_MARK)
    assert asked == [("tldr", base)]  # the tldr route, told what the tldr run had declared
    offered = script.tools[0].keys()
    assert offered >= {"read_url", "recent_chat", "recall_message", "get_profile", "bot_status"}
    assert "load_capability" not in offered  # the qq skill is at hand: nothing to load
    assert script.instructions[0].startswith("tldr 的规则")  # what stays in front is unchanged
    # So is the summary's run, its signed thinking included: the provider finds it in its prompt cache.
    sent, before = (ModelMessagesTypeAdapter.dump_python(m, mode="json") for m in (script.seen[0][:2], kept))
    assert sent == before
    told = script.prompts[0]  # a model without system messages gets the note as tagged user text
    assert told.count(sessions.SWITCH_MARK) == 1
    assert "专业答疑助手" in told  # the chat instructions
    assert qq_skill.INSTRUCTIONS in told

    found = await sessions.load(group_id, answered, timedelta(hours=1))
    assert found is not None
    assert found.switched
    assert found.setup == sessions.Setup("tldr", "tldr 的规则", ["read_url", "recent_chat"], False, ["qq", "schedule"])
    shown = await transcripts.for_invocation(found.invocation_id)  # the console shows what it was told
    assert shown is not None
    system = [entry["parts"][0]["text"] for entry in shown.entries if entry["kind"] == "system"]
    assert sum(text.startswith(sessions.SWITCH_MARK) for text in system) == 1

    # A reply to that answer is the same conversation: the same tools, and the note is not said again.
    assert await reply_to(answered, answered + 10, "详细说说") == "ok"
    assert asked[1] == ("tldr", base)
    assert script.tools[1].keys() == offered
    assert script.prompts[1].count(sessions.SWITCH_MARK) == 1
